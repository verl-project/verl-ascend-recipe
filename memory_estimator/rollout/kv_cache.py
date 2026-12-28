"""vLLM-Ascend shared MLA/KDA cache planning."""

from math import ceil

from ..core.memory import aligned_bytes
from ..core.validation import positive, require
from .requests import page_count
from .vllm_ascend import weights


def plan_cache(h, r, load, hbm, profile, blocks, vision):
    tp = r["tensor_model_parallel_size"]
    lin = h["linear_attn_config"]
    layers = h["num_hidden_layers"]
    mla = sum(1 <= j <= layers for j in set(lin["full_attn_layers"]))
    kda = layers - mla
    parts = weights(h, tp, r["expert_parallel_size"], kda, mla)
    parts["vision"] = vision
    model = sum(parts.values())
    engine = r.get("engine_kwargs", {}).get("vllm") or {}
    d = lin["head_dim"]
    state = (lin["num_heads"] // tp) * (4 * d * d + 6 * (lin["short_conv_kernel_size"] - 1) * d)
    per_token = 2 * (h["kv_lora_rank"] + h["qk_rope_head_dim"])
    block = engine.get("block_size")
    if block is None:
        block = aligned_bytes(ceil(state / per_token), 128)
    positive(block_size=block)
    require(block % 128 == 0 and block * per_token >= state, "MLA page must hold KDA state and align to 128 tokens")
    groups = ceil(kda / mla)
    # One physical backing per lane. KDA and MLA views share this allocation.
    stride = mla * block * per_token

    def slots(length):
        return page_count(length, block) + groups

    ids = slots(load["length"])
    longest = slots(load["model_len"])
    minimum = 1 + max(load["target_sequences"] * ids, longest)
    util = r["gpu_memory_utilization"]
    require(0 < util <= 1, "invalid gpu_memory_utilization")
    target = int(hbm * util)
    fixed = engine.get("kv_cache_memory_bytes")
    if blocks is None and engine.get("num_gpu_blocks_override") is not None:
        blocks = engine["num_gpu_blocks_override"]
    if blocks is not None:
        positive(blocks=blocks)
        basis = "effective_blocks"
    elif fixed is not None:
        positive(kv_cache_memory_bytes=fixed)
        blocks = fixed // stride
        basis = "kv_cache_memory_bytes"
    elif profile is not None:
        blocks = max(0, (target - profile - model) // stride)
        basis = "profile_budget"
    else:
        basis = "minimum_only"
    # No engine allocation can be inferred from a concurrency target alone.
    capacity = None if blocks is None else min(r["max_num_seqs"], max(0, blocks - 1) // ids)
    return dict(
        weight_bytes=parts,
        weights=model,
        state_bytes=state,
        block_tokens=block,
        kda_groups=groups,
        mla_layers=mla,
        stride_bytes=stride,
        ids_per_sequence=ids,
        minimum_blocks=minimum,
        minimum_bytes=minimum * stride,
        blocks=blocks,
        pool_bytes=None if blocks is None else blocks * stride,
        capacity=capacity,
        basis=basis,
        target_bytes=target,
        longest_ids=longest,
        r3_transit_bytes=12 * r["max_num_batched_tokens"] * layers * h["num_experts_per_token"]
        if load["replay"]
        else 0,
    )
