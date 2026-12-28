"""Two synchronous GRPO iterations. All sizes stay in bytes until reporting."""

from dataclasses import asdict

from ..core.validation import positive, require
from ..rollout.kv_cache import plan_cache
from ..training.fsdp_turbo import inventory, microbatch
from ..utils.report import Report, summarize
from .weight_sync import transfer


def estimate(
    job,
    hf,
    mesh,
    load,
    source,
    *,
    model,
    planner,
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
    vision_groups, text = model.groups(hf, mesh, rank)
    state = inventory(mesh, vision_groups, text)
    engine = r.get("engine_kwargs", {}).get("vllm") or {}
    if vision is None:
        vision = state["full_vision_parameter"] if engine.get("mm_encoder_tp_mode") == "data" else 0
    cache = plan_cache(h, r, load, hbm, profile, blocks, vision)
    sync = transfer(h, mesh, r["expert_parallel_size"], rank, planner)
    sizes = load["micro"]["actor"]["sequences_per_batch"]
    # Equal-length batches only differ by size and whether gradients are already live.
    batches = {"first": sizes[0]}
    if len(sizes) > 1:
        batches["accumulating"] = max(sizes[1:])
    peaks = {}
    for phase, batch in batches.items():
        peaks[phase] = microbatch(
            h,
            mesh,
            text,
            plan,
            batch,
            load["length"],
            phase == "accumulating",
            attention=load["attention"],
            chunk_tokens=load["chunk_tokens"],
            replay=load["replay"],
        )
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
        prefetch=dict(forward=plan["num_to_forward_prefetch"], backward=plan["num_to_backward_prefetch"]),
        state_bytes=state,
        cache=cache,
        sync=sync,
        transfer_source="verl._reshard_plan" if planner else "uniform layout",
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
            "BF16 parameters, gradients and two resident AdamW moments, no master copy",
            "Forward-only Ref offloads shards; old/ref show embedding gather witnesses",
            "Shared hybrid cache, IPC sync, stage extras include residuals and unlisted workspaces",
            "R3 transfer is a sizing hint, not a second resident copy",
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

    add("init", "actor shards")
    add("profile", "non-KV probe", rollout=weights, **({} if profile is None else {"profile": profile}))
    if not r["enforce_eager"]:
        add("capture", "graph capture", **mapped)
    bucket = r["checkpoint_engine"]["update_weights_bucket_megabytes"]
    positive(bucket_mib=bucket)
    candidates = {"embedding": {"export": 2 * text[0].logical}}
    for name, transfer_plan in sync.items():
        buffers = max(transfer_plan["rounds"], key=lambda x: sum(x.values()), default={})
        candidates[name] = dict(export=transfer_plan["additional_bytes"], **buffers)
    largest = max(candidates, key=lambda key: sum(candidates[key].values()))
    for prefix in ("first_", "steady_"):
        add(prefix + "sync", largest, rollout=weights, bucket=bucket * 2**20, **candidates[largest])
        add(prefix + "wake", "restore KV", **mapped)
        add(
            prefix + "generate",
            "prefill/decode",
            **mapped,
            **({} if workspace is None else {"forward_workspace": workspace}),
        )
        add(prefix + "sleep", "sleep entry", **mapped)
        add(prefix + "park", "after release")
        for role in ("old", "ref"):
            if role in load["micro"]:
                tokens = load["micro"][role]["max_tokens"]
                replay = (
                    10 * tokens * h["num_hidden_layers"] * h["num_experts_per_token"]
                    if role == "old" and load["replay"]
                    else 0
                )
                add(
                    prefix + role,
                    "embedding copy",
                    root_out=2 * text[-1].padded,
                    ag_out=2 * text[0].padded,
                    ag_flat=2 * text[0].padded,
                    r3=replay,
                )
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
