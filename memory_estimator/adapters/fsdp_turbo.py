"""Validate the patched K3 Turbo plan without building a distributed worker."""

from copy import deepcopy
from dataclasses import asdict

from ..core.parallel.fsdp import Mesh
from ..core.validation import positive, require

LAYER = "language_model.model.layers.{*}"
EXPERTS = LAYER + ".block_sparse_moe.experts"
VISION = "vision_tower.encoder.blocks.{*}"
WRAPS = {
    "language_model.model.embed_tokens",
    LAYER + ".self_attn",
    LAYER + ".mlp",
    LAYER + ".block_sparse_moe",
    "language_model.lm_head",
}
PLACEMENTS = {"gate_up_proj": 2, "down_proj": 1}
BF16 = ("bf16", "bfloat16")


def _module_plan(config, h):
    """Use Turbo's module selectors on the K3 wrap boundaries only.

    FSDPTurbo(model) would initialize process groups and allocate expert weights
    even for a meta model. Its selectors and placement callback do neither.
    """
    import torch
    from fsdp_turbo.distributed.expert_parallel.expert_fully_shard_parallel import (
        _make_efsdp_shard_placement,
        get_efsdp_modules,
    )
    from fsdp_turbo.distributed.fully_shard_parallel.fully_shard_parallel import (
        get_fsdp_modules,
        get_ignored_modules,
        get_mixprecision_policy,
    )

    from ..models.kimi_k3 import text_shapes

    d = config.distributed
    plan = d.fsdp_plan
    policy = get_mixprecision_policy(plan)
    require(policy.param_dtype == policy.reduce_dtype == torch.bfloat16, "requires BF16 Turbo policy")
    model = torch.nn.Module()
    expected, experts = [], []
    for group, _, routed in text_shapes(h):
        if group == "root":
            continue
        path = group if group in ("embed_tokens", "lm_head") else "layers." + group
        path = "language_model." + ("" if group == "lm_head" else "model.") + path
        node = model
        for part in path.split("."):
            if not hasattr(node, part):
                node.add_module(part, torch.nn.Module())
            node = getattr(node, part)
        expected.append(node)
        if routed:
            node.experts = torch.nn.Module()
            experts.append(node.experts)

    ignored, _ = get_ignored_modules(model, plan)
    require(list(get_fsdp_modules(model, plan, ignored)) == expected, "unexpected Turbo text wrap order")
    require(get_efsdp_modules(model, d.ep_plan) == experts, "unexpected Turbo expert groups")
    # One representative packed group suffices: all layers use the same layout.
    expert = experts[0]
    e = h["num_experts"]
    z, i = h["routed_expert_hidden_size"], h["moe_intermediate_size"]
    expert.gate_up_proj = torch.nn.Parameter(torch.empty(e, z, 2 * i, device="meta"))
    expert.down_proj = torch.nn.Parameter(torch.empty(e, i, z, device="meta"))
    placement = _make_efsdp_shard_placement(expert, d.ep_plan.efsdp_shard_placements, False)
    return {name: placement(param).dim for name, param in expert.named_parameters()}


def _normalize(fs, ref, world, use_framework):
    # Mirror FSDPTurboEngineWithLMHead._init_parallel_state. Its dataclass
    # mutates the ignored-module list, so never pass the caller's dict through.
    turbo = deepcopy(fs["turbo_config"])
    dist = turbo["distributed"]
    plan = dist["fsdp_plan"]
    plan["cpu_offload"] = bool(fs.get("offload_policy") or ref)
    if plan["cpu_offload"]:
        plan["pin_memory"] = False
    reshard = fs.get("reshard_after_forward")
    plan["reshard_after_forward"] = True if reshard is None else reshard
    if not use_framework:
        return turbo, None, "snapshot"
    try:
        from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig, _dict_to_dataclass
    except ModuleNotFoundError as error:
        if error.name != "fsdp_turbo":
            raise
        return turbo, None, "snapshot (FSDPTurbo unavailable)"

    # For the supported world = EP * eFSDP layout, the trainer's gradient
    # divisor is world. Avoid reading the local CLI's WORLD_SIZE as the job's.
    if dist["ep_plan"].get("gradient_divide_factor") is None:
        dist["ep_plan"]["gradient_divide_factor"] = world
    config = _dict_to_dataclass(FSDPTurboConfig, turbo)
    return asdict(config), config, "FSDPTurboConfig + module plan"


def _check_role(role, h, world, *, ref, use_framework):
    fs = role["fsdp_config"]
    require(role["strategy"] == "fsdp_turbo", "requires fsdp_turbo")
    require(fs.get("forward_only", ref) is ref, "requires a trainable Actor and forward-only Ref")
    turbo, config, source = _normalize(fs, ref, world, use_framework)
    d = turbo["distributed"]
    plan, packed = d["fsdp_plan"], d["ep_plan"]
    ep, ef = d["expert_parallel_size"], d["expert_fully_shard_parallel_size"]
    positive(ep=ep, efsdp=ef)
    require(
        ep > 1
        and d["fully_shard_parallel_size"] == ep * ef == world
        and h["num_experts"] % ep == 0
        and h["moe_intermediate_size"] % ef == 0,
        "requires EP > 1, world=FSDP=EP*eFSDP and divisible expert shards",
    )
    dims = (
        "tensor_parallel_size",
        "ulysses_parallel_size",
        "kv_allgather_parallel_size",
        "kcp_parallel_size",
        "vocab_parallel_size",
        "data_parallel_size",
        "expert_data_parallel_size",
    )
    require(
        all(d.get(key, 1) == 1 for key in dims)
        and role.get("ulysses_sequence_parallel_size", 1) == fs.get("ulysses_sequence_parallel_size", 1) == 1,
        "requires training TP1/CP1 without vocabulary parallelism",
    )
    quant = (turbo.get("quantization") or {}).get("quantization_plan") or {}
    require(
        not (fs.get("qat") or {}).get("enable")
        and not quant.get("converters")
        and not quant.get("quant_recipe")
        and not plan.get("enable_lp_all_gather"),
        "quantization is unsupported",
    )
    require(
        fs["model_dtype"] in BF16
        and plan["param_dtype"] in BF16
        and plan["reduce_dtype"] in BF16
        and plan.get("output_dtype") in (*BF16, None),
        "requires BF16 model and reduction",
    )
    require(
        plan["reshard_after_forward"] is True and plan.get("fsdp_implementation", "native") == "native",
        "requires native Turbo reshard_after_forward=True",
    )
    require(
        plan.get("prefetch_modules") is None
        and not plan.get("hook_modules")
        and set(plan.get("ignored_modules") or []) <= {EXPERTS},
        "unsupported Turbo prefetch, hook or ignored modules",
    )
    modules = plan["apply_modules"]
    require(
        WRAPS <= set(modules) <= WRAPS | {VISION, "mm_projector"} and not any(modules.values()),
        "unsupported FSDP wrap plan",
    )
    require(
        packed["apply_modules"] == [EXPERTS] and (packed.get("apply_efsdp_modules") or [EXPERTS]) == [EXPERTS],
        "requires packed experts",
    )
    require(
        packed.get("dispatcher", "all2all") in ("all2all", "custom_ep_forward_fused")
        and not packed.get("enable_ep_balance"),
        "unsupported expert dispatcher or EP balancing",
    )
    memory = turbo.get("memory") or {}
    require(
        not turbo.get("module_patches")
        and not any(memory.get(k) for k in ("swap_activation", "chunk_batch", "chunk_loss")),
        "unsupported Turbo memory or module patches",
    )
    if not ref:
        recompute = set(memory.get("recompute_plan") or [])
        require(
            memory.get("recompute") and LAYER in recompute and recompute <= {LAYER, VISION},
            "requires Turbo whole-layer recompute",
        )
    placements = packed.get("efsdp_shard_placements") or []
    require(
        len(placements) == len(PLACEMENTS)
        and all(isinstance(pair, (list, tuple)) and len(pair) == 2 and type(pair[1]) is int for pair in placements)
        and dict(placements) == PLACEMENTS,
        "unexpected eFSDP shard placements",
    )
    if config is not None:
        require(_module_plan(config, h) == PLACEMENTS, "unexpected Turbo placement callback")
    return Mesh(world, world, 1, ep, ef, 1), source


def topology(job, hf, ref, *, use_framework=False, provenance=None):
    root = job["actor_rollout_ref"]
    a, model = root["actor"], root["model"]
    fs, optim = a["fsdp_config"], a["optim"]
    nodes, devices = job["trainer"]["nnodes"], job["trainer"]["n_gpus_per_node"]
    positive(nodes=nodes, devices=devices)
    world = nodes * devices
    require(
        optim["optimizer"] == "AdamW" and optim.get("optimizer_impl", "torch.optim") == "torch.optim",
        "requires torch.optim.AdamW",
    )
    overrides = optim.get("override_optimizer_config") or {}
    require(type(overrides.get("amsgrad", False)) is bool, "amsgrad must be a boolean")
    require(
        not any(
            fs.get(k)
            for k in ("offload_policy", "param_offload", "optimizer_offload", "use_no_sync_for_gradient_accumulation")
        ),
        "requires resident actor shards and optimizer with per-microbatch reduction",
    )
    lora = model.get("lora") or {}
    require(
        not any(
            model.get(k)
            for k in (
                "enable_gradient_checkpointing",
                "enable_activation_offload",
                "lora_rank",
                "lora_adapter_path",
                "use_remove_padding",
            )
        )
        and not lora.get("rank")
        and not lora.get("adapter_path"),
        "requires padded full-model training with Turbo recompute only",
    )
    require(not (model.get("mtp") or {}).get("enable"), "MTP is unsupported")
    require(not (model.get("use_fused_kernels") or a.get("use_fused_kernels")), "requires unfused logits")
    mesh, source = _check_role(a, hf["text_config"], world, ref=False, use_framework=use_framework)
    if ref:
        ref_mesh, _ = _check_role(root["ref"], hf["text_config"], world, ref=True, use_framework=use_framework)
        require(ref_mesh == mesh, "requires matching Ref mesh")
    if provenance is not None:
        provenance["turbo"] = source
    return mesh


def reshard_planner():
    from .verl_modules import engine_module

    try:
        packed = engine_module("fsdp.kimi_packed_weights")
    except ModuleNotFoundError as error:
        if (error.name or "").startswith("verl."):
            raise
        return None, 64 * 2**20
    return packed._reshard_plan, packed._RESHARD_BUFFER_BYTES
