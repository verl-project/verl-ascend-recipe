"""vLLM-Ascend shared MLA/KDA cache planning."""

from dataclasses import replace
from importlib.util import find_spec
from math import ceil
from types import SimpleNamespace

from ..core.memory import aligned_bytes
from ..core.validation import positive, require
from .requests import page_count
from .vllm_ascend import weights


def _aligned_block(state, per_token, requested, kernel):
    # Platform._align_hybrid_block_size treats the user's block size as an
    # alignment, not a hard limit. The resulting page must fit one KDA state.
    if requested is not None:
        positive(block_size=requested)
    block = aligned_bytes(ceil(state / per_token), max(kernel, requested or kernel))
    require(block % kernel == 0, "MLA manager blocks must contain whole Ascend kernel blocks")
    return block


def _snapshot_layout(h, tp, load, requested, mla, kda, budget, blocks):
    """Equal-page, non-speculative K3 subset of vLLM for offline snapshots."""
    lin = h["linear_attn_config"]
    d = lin["head_dim"]
    state = (lin["num_heads"] // tp) * (4 * d * d + 6 * (lin["short_conv_kernel_size"] - 1) * d)
    per_token = 2 * (h["kv_lora_rank"] + h["qk_rope_head_dim"])
    block = _aligned_block(state, per_token, requested, 128)
    # _get_kv_cache_groups_uniform_page_size uses the wider bucket for
    # similar layer counts to avoid adding a nearly empty group.
    small, large = sorted((mla, kda))
    width = large if large < 1.5 * small else small
    mla_groups, kda_groups = ceil(mla / width), ceil(kda / width)
    stride = width * block * per_token

    def slots(length):
        return mla_groups * page_count(length, block) + kda_groups

    return dict(
        planner_source="snapshot",
        state_bytes=state,
        block_tokens=block,
        kda_groups=kda_groups,
        mla_groups=mla_groups,
        stride_bytes=stride,
        ids_per_sequence=slots(load["length"]),
        longest_ids=slots(load["model_len"]),
        blocks=budget // stride if blocks is None and budget is not None else blocks,
    )


def _framework_layout(h, tp, load, requested, mla, kda, budget, blocks):
    """Plan one uniform PP1 worker from metadata, without creating an engine."""
    import torch
    from vllm.config.cache import CacheConfig
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator, MambaStateShapeCalculator
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec

    kernel, source = 128, "vllm"
    if find_spec("vllm_ascend") is not None:
        from vllm_ascend.attention.mla_v1 import AscendMLABackend

        kernel = min(AscendMLABackend.get_supported_kernel_block_sizes())
        source = "vllm-ascend"

    lin = h["linear_attn_config"]
    state = MambaSpec(
        block_size=load["model_len"],
        shapes=MambaStateShapeCalculator.kda_state_shape(
            tp, lin["num_heads"], lin["head_dim"], conv_kernel_size=lin["short_conv_kernel_size"]
        ),
        dtypes=MambaStateDtypeCalculator.kda_state_dtype(torch.bfloat16, "auto"),
    )
    token = MLAAttentionSpec(
        block_size=1, num_kv_heads=1, head_size=h["kv_lora_rank"] + h["qk_rope_head_dim"], dtype=torch.bfloat16
    )
    block = _aligned_block(state.page_size_bytes, token.page_size_bytes, requested, kernel)
    attention = replace(token, block_size=block)
    padded = replace(state, page_size_padded=attention.page_size_bytes)
    specs = {f"mla.{i}": attention for i in range(mla)} | {f"kda.{i}": padded for i in range(kda)}

    # Only pass the fields used by the pinned planner. VllmConfig.__post_init__
    # would resolve the model registry, device and distributed environment.
    cache = CacheConfig(block_size=block, enable_prefix_caching=False, num_gpu_blocks_override=blocks)
    cache.kv_cache_layout = "LBHNC"
    config = SimpleNamespace(
        cache_config=cache,
        attention_config=SimpleNamespace(hisparse_config=None),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        speculative_config=None,
    )
    groups = kv_cache_utils.get_kv_cache_groups(config, specs)
    stride = kv_cache_utils._pool_bytes_per_block(groups)
    if blocks is None and budget is not None and budget < stride:
        blocks = 0
    elif blocks is not None or budget is not None:
        # Use the group planner separately so undersized pools still produce
        # a useful MAX_LENGTH report instead of raising at engine admission.
        plan = kv_cache_utils.get_kv_cache_config_from_groups(config, groups, budget or 0)
        blocks = plan.num_blocks
        require(all(t.size == blocks * stride for t in plan.kv_cache_tensors), "expected a single shared KV pool")

    def slots(length):
        return sum(g.kv_cache_spec.max_num_blocks_per_req(config, length) for g in groups)

    return dict(
        planner_source=source,
        state_bytes=state.page_size_bytes,
        block_tokens=block,
        kda_groups=sum(isinstance(g.kv_cache_spec, MambaSpec) for g in groups),
        mla_groups=sum(isinstance(g.kv_cache_spec, MLAAttentionSpec) for g in groups),
        stride_bytes=stride,
        ids_per_sequence=slots(load["length"]),
        longest_ids=slots(load["model_len"]),
        blocks=blocks,
    )


def plan_cache(h, r, load, hbm, profile, blocks, vision, *, use_framework=False):
    tp = r["tensor_model_parallel_size"]
    layers = h["num_hidden_layers"]
    mla = sum(1 <= j <= layers for j in set(h["linear_attn_config"]["full_attn_layers"]))
    kda = layers - mla
    parts = weights(h, tp, r["expert_parallel_size"], kda, mla)
    parts["vision"] = vision
    model = sum(parts.values())
    engine = r.get("engine_kwargs", {}).get("vllm") or {}
    util = r["gpu_memory_utilization"]
    require(0 < util <= 1, "invalid gpu_memory_utilization")
    target = int(hbm * util)
    fixed = engine.get("kv_cache_memory_bytes")
    if blocks is None:
        blocks = engine.get("num_gpu_blocks_override")
    budget = None
    if blocks is not None:
        positive(blocks=blocks)
        basis = "effective_blocks"
    elif fixed is not None:
        positive(kv_cache_memory_bytes=fixed)
        budget = fixed
        basis = "kv_cache_memory_bytes"
    elif profile is not None:
        budget = max(0, target - profile - model)
        basis = "profile_budget"
    else:
        basis = "minimum_only"

    planner = _framework_layout if use_framework and find_spec("vllm") is not None else _snapshot_layout
    layout = planner(h, tp, load, engine.get("block_size"), mla, kda, budget, blocks)
    ids, stride, blocks = layout["ids_per_sequence"], layout["stride_bytes"], layout["blocks"]
    minimum = 1 + max(load["target_sequences"] * ids, layout["longest_ids"])
    capacity = None if blocks is None else min(r["max_num_seqs"], max(0, blocks - 1) // ids)

    # RoutedExpertsCapturer retains an int32 device buffer. The per-step
    # snapshot clones the active rows plus one int64 slot ID per token.
    factor = 3
    if load["replay"] and layout["planner_source"] == "vllm-ascend":
        from vllm_ascend.patch.kimi_full_r3_schema import KIMI_FULL_R3_PACK_FACTOR

        factor = KIMI_FULL_R3_PACK_FACTOR
    tokens = r["max_num_batched_tokens"] if load["replay"] else 0
    capture = tokens * layers * h["num_experts_per_token"] * factor * 4
    return dict(
        **layout,
        weight_bytes=parts,
        weights=model,
        mla_layers=mla,
        minimum_blocks=minimum,
        minimum_bytes=minimum * stride,
        pool_bytes=None if blocks is None else blocks * stride,
        capacity=capacity,
        basis=basis,
        target_bytes=target,
        r3_buffer_bytes=capture,
        r3_snapshot_bytes=capture + 8 * tokens,
        r3_transit_bytes=capture,
    )
