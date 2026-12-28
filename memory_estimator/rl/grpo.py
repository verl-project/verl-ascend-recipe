"""Two synchronous GRPO iterations. All sizes stay in bytes until reporting."""

from dataclasses import asdict

from ..adapters.vllm_ascend import vision_bytes
from ..core.validation import positive, require
from ..rollout.kv_cache import plan_cache
from ..training.fsdp_turbo import inventory, microbatch
from ..utils.report import Report, summarize
from .weight_sync import sync_peak, transfer


def estimate(
    job,
    hf,
    mesh,
    load,
    source,
    *,
    model,
    planner,
    buffer_bytes,
    use_framework,
    sources,
    hbm,
    reserve,
    rank,
    startup,
    profile,
    blocks,
    extras,
    vision,
    workspace,
):
    require(hbm > reserve and (startup is None or startup <= hbm), "invalid HBM, reserve or startup free")
    # With uniform expert tiles, equal token counts and symmetric transfers,
    # only public logical shards vary. Each dim-0 chunk is largest on rank 0.
    scope = "selected rank" if rank is not None else "maximum under uniform load"
    rank = 0 if rank is None else rank
    require(type(rank) is int and 0 <= rank < mesh.world, "rank outside world")
    root = job["actor_rollout_ref"]
    h, r = hf["text_config"], root["rollout"]
    plan = root["actor"]["fsdp_config"]["turbo_config"]["distributed"]["fsdp_plan"]
    vision_groups, text = model.groups(hf, mesh, rank, use_framework=use_framework)
    state = inventory(mesh, vision_groups, text, root["actor"]["optim"], use_framework=use_framework)
    if vision is None:
        vision = vision_bytes(hf, r, state["full_vision_parameter"])
    cache = plan_cache(h, r, load, hbm, profile, blocks, vision, use_framework=use_framework)
    sync = transfer(h, mesh, r["expert_parallel_size"], rank, planner, buffer_bytes)
    sizes = load["micro"]["actor"]["sequences_per_batch"]
    # Equal-length batches only differ by size and whether gradients are already live.
    batches = {"first": sizes[0]}
    if len(sizes) > 1:
        batches["accumulating"] = max(sizes[1:])

    def run_batch(role, batch, accumulating=False):
        config = root["ref" if role == "ref" else "actor"]["fsdp_config"]["turbo_config"]
        return microbatch(
            h,
            mesh,
            text,
            config["distributed"]["fsdp_plan"],
            batch,
            load["length"],
            accumulating,
            attention=load["ref_attention"] if role == "ref" else load["attention"],
            log_prob_chunk=load["log_prob_chunk_tokens"],
            chunk_tokens=load["chunk_tokens"],
            replay=load["replay"] and role != "ref",
            forward_only=role != "actor",
        )

    peaks = {phase: run_batch("actor", batch, phase == "accumulating") for phase, batch in batches.items()}
    log_probs = {
        role: run_batch(role, micro["max_sequences"])["forward"]
        for role, micro in load["micro"].items()
        if role in ("old", "ref")
    }
    report = Report(
        rank=rank,
        scope=scope,
        mesh=asdict(mesh),
        load=load,
        hf_config_source=source,
        model=dict(
            layers=h["num_hidden_layers"],
            experts=h["num_experts"],
            topk=h["num_experts_per_token"],
            hidden=h["hidden_size"],
        ),
        prefetch=dict(forward=plan.get("num_to_forward_prefetch", 0), backward=plan.get("num_to_backward_prefetch", 0)),
        state_bytes=state,
        cache=cache,
        sync=sync,
        transfer_source=(
            "verl._reshard_plan" if planner else "uniform layout" if mesh.ep != r["expert_parallel_size"] else "local"
        ),
        sources=dict(
            **sources,
            shards="DTensor.Shard" if use_framework else "snapshot",
            optimizer="verl.build_optimizer" if use_framework else "snapshot",
            cache=cache["planner_source"],
        ),
        rollout_parallel={
            k: r[k]
            for k in (
                "tensor_model_parallel_size",
                "data_parallel_size",
                "expert_parallel_size",
                "pipeline_model_parallel_size",
            )
        },
        forward_workspace_bytes=workspace,
        micro_peaks=peaks,
        hbm_bytes=hbm,
        reserve_bytes=reserve,
        startup_free_bytes=startup,
        profile_extra_bytes=profile,
        assumptions=[
            "Full-length text, balanced routing and equal rank loads",
            "BF16 parameters and gradients, AdamW state for active text parameters, no master copy",
            "Forward-only Ref offloads shards. Old policy and Ref use the unfused log-probability path",
            "Shared hybrid cache, IPC sync, stage extras include residuals and unlisted workspaces",
            "When R3 is enabled, its device buffer persists after KV setup. Generation includes one full-step snapshot",
        ],
    )
    missing, failures = [], []
    if startup is None:
        missing.append("startup_free_gib")
    elif startup < cache["target_bytes"]:
        failures.append("STARTUP_FREE")
    if profile is None:
        missing.append("profile_extra_gib")
    if cache["blocks"] is None:
        missing.append("cache allocation")
    else:
        if cache["blocks"] <= cache["longest_ids"]:
            failures.append("MAX_LENGTH")
        if cache["capacity"] < load["target_sequences"]:
            failures.append("CONCURRENCY_TARGET")
    if cache["basis"] == "profile_budget" and cache["blocks"] < cache["minimum_blocks"]:
        failures.append("AUTO_BUDGET")

    events = {}
    resident = dict(actor=state["parameter"] + state["weight_padding"])
    weights = cache["weights"]
    pool = cache["pool_bytes"]
    mapped = dict(rollout=weights, kv_cache=cache["minimum_bytes"] if pool is None else pool)

    def add(name, operation, **sizes):
        events[name] = (operation, resident | sizes)

    # In the colocated worker Ref initializes and offloads before Actor.
    # Both run EP before eFSDP. These are distinct points in time.
    if state["ep_parameter"] > resident["actor"]:
        events["init"] = ("experts before eFSDP", dict(ep_experts=state["ep_parameter"]))
    else:
        add("init", "actor shards")
    if state["ep_parameter"] > hbm:
        failures.append("INIT_EP_HBM")
    add("profile", "non-KV probe", rollout=weights, **({} if profile is None else {"profile": profile}))
    if cache["r3_buffer_bytes"]:
        resident["r3_buffer"] = cache["r3_buffer_bytes"]
    if not r["enforce_eager"]:
        add("capture", "graph capture", **mapped)
    bucket = r["checkpoint_engine"]["update_weights_bucket_megabytes"]
    positive(bucket_mib=bucket)
    largest, temporary = sync_peak(2 * text[0].logical, sync)
    for prefix in ("first_", "steady_"):
        add(prefix + "sync", largest, rollout=weights, bucket=bucket * 2**20, **temporary)
        add(prefix + "wake", "restore KV", **mapped)
        add(
            prefix + "generate",
            "prefill/decode",
            **mapped,
            **({"r3_snapshot": cache["r3_snapshot_bytes"]} if cache["r3_snapshot_bytes"] else {}),
            **({} if workspace is None else {"forward_workspace": workspace}),
        )
        add(prefix + "sleep", "sleep entry", **mapped)
        add(prefix + "park", "after release")
        for role, row in log_probs.items():
            add(prefix + role, row["module"] + "/" + row["operation"], **row["breakdown"])
        add(prefix + "adv", "advantages")
        # Later mini-batches in the first rollout already retain AdamW states.
        if load["updates"] > 1:
            resident["adam"] = state["adam"]
        for phase in ("forward", "backward"):
            row = max((run[phase] for run in peaks.values()), key=lambda x: x["bytes"])
            add(prefix + phase, row["module"] + "/" + row["operation"], **row["breakdown"])
        resident["adam"] = state["adam"]
        add(prefix + "optim", "AdamW", gradients=state["gradient"])
    return summarize(report, events, extras, hbm - reserve, missing, failures)
