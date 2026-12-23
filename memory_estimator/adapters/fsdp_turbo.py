"""Read the K3 Turbo mesh and check the wrap and recompute plans."""

from ..core.parallel.fsdp import Mesh
from ..core.validation import positive, require

LAYER = "language_model.model.layers.{*}"


def topology(job, hf, ref):
    root = job["actor_rollout_ref"]
    a, model = root["actor"], root["model"]
    fs = a["fsdp_config"]
    turbo = fs["turbo_config"]
    d = turbo["distributed"]
    plan = d["fsdp_plan"]
    h = hf["text_config"]
    nodes, devices = job["trainer"]["nnodes"], job["trainer"]["n_gpus_per_node"]
    positive(nodes=nodes, devices=devices)
    world = nodes * devices
    ep, ef = d["expert_parallel_size"], d["expert_fully_shard_parallel_size"]
    positive(ep=ep, efsdp=ef)
    require(
        a["strategy"] == "fsdp_turbo" and a["optim"]["optimizer"].lower() == "adamw", "requires fsdp_turbo and AdamW"
    )
    require(
        not any(
            fs.get(k)
            for k in (
                "offload_policy",
                "param_offload",
                "optimizer_offload",
                "forward_only",
                "use_no_sync_for_gradient_accumulation",
            )
        ),
        "requires resident actor shards and optimizer with per-microbatch reduction",
    )
    require(
        not any(
            model.get(k)
            for k in ("enable_gradient_checkpointing", "enable_activation_offload", "lora_rank", "use_remove_padding")
        ),
        "requires padded full-model training with Turbo recompute only",
    )
    require(not model.get("mtp", {}).get("enable"), "MTP is unsupported")
    require(not fs.get("qat", {}).get("enable"), "quantization is unsupported")
    require(
        all(x in ("bf16", "bfloat16") for x in (fs["model_dtype"], plan["param_dtype"], plan["reduce_dtype"])),
        "requires BF16 model and reduction",
    )
    require(
        d["fully_shard_parallel_size"] == ep * ef == world
        and h["num_experts"] % ep == 0
        and h["moe_intermediate_size"] % ef == 0,
        "requires world=FSDP=EP*eFSDP and divisible expert shards",
    )
    require(
        d["tensor_parallel_size"]
        == d["ulysses_parallel_size"]
        == a.get("ulysses_sequence_parallel_size", 1)
        == d.get("kvallgather_parallel_size", 1)
        == 1,
        "requires training TP1/CP1",
    )
    require(
        fs["reshard_after_forward"]
        and plan.get("fsdp_implementation", "native") == "native"
        and not plan.get("enable_lp_all_gather"),
        "requires native Turbo reshard_after_forward",
    )
    require(
        turbo["memory"]["recompute"] and LAYER in turbo["memory"]["recompute_plan"],
        "requires Turbo whole-layer recompute",
    )
    modules = plan["apply_modules"]
    expected = {LAYER + "." + x for x in ("self_attn", "mlp", "block_sparse_moe")}
    expected.update(("language_model.model.embed_tokens", "language_model.lm_head"))
    require(expected.issubset(modules) and not any(modules.values()), "unsupported FSDP wrap plan")
    packed = d["ep_plan"]
    for key in ("apply_modules", "apply_efsdp_modules"):
        require(LAYER + ".block_sparse_moe.experts" in packed[key], "requires packed experts")
    require(
        dict(packed["efsdp_shard_placements"]) == {"gate_up_proj": 2, "down_proj": 1},
        "unexpected eFSDP shard placements",
    )
    if ref:
        other = root["ref"]
        rd = other["fsdp_config"]["turbo_config"]["distributed"]
        require(
            other["strategy"] == "fsdp_turbo"
            and other["fsdp_config"]["model_dtype"] in ("bf16", "bfloat16")
            and all(
                rd[k] == d[k]
                for k in (
                    "fully_shard_parallel_size",
                    "expert_parallel_size",
                    "expert_fully_shard_parallel_size",
                    "ulysses_parallel_size",
                )
            ),
            "requires matching Ref mesh",
        )
    return Mesh(world, world, 1, ep, ef, 1)


def reshard_planner():
    # Minimal CPU installs may lack optional training dependencies such as peft.
    try:
        from verl.workers.engine.fsdp.kimi_packed_weights import _reshard_plan
    except ModuleNotFoundError as error:
        if (error.name or "").startswith("verl."):
            raise
        return None
    return _reshard_plan
