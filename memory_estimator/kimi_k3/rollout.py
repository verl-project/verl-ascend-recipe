"""vLLM-Ascend TP16: uniform hybrid pages and BF16 packed expert transfer."""

from math import ceil

from ..simulator.memory_pool import aligned_bytes
from ..verl_adapter.kimi import positive, require


def weights(h, tp, ep, kda, mla):
    hidden, z, inner = h["hidden_size"], h["routed_expert_hidden_size"], h["moe_intermediate_size"]
    layers, e = h["num_hidden_layers"], h["num_experts"]
    lin = h["linear_attn_config"]
    for size in (
        lin["num_heads"],
        h["num_attention_heads"],
        h["vocab_size"],
        h["intermediate_size"],
        inner * h["num_shared_experts"],
    ):
        require(size % tp == 0, "nonuniform TP sharding is unsupported")
    n, d = lin["num_heads"] // tp, lin["head_dim"]
    width = n * d
    # QKVG, f_a and beta share a padded projection. Conv has both FP32
    # weights and a BF16 kernel copy.
    packed = aligned_bytes(4 * width + d + n, 16)
    kda_bytes = (
        2 * (hidden * packed + d * width + hidden * width + d)
        + 4 * (n + width)
        + 6 * 3 * lin["short_conv_kernel_size"] * width
    )
    q, u, p = h["q_lora_rank"], h["kv_lora_rank"], h["qk_rope_head_dim"]
    nope, v = h["qk_nope_head_dim"], h["v_head_dim"]
    heads = h["num_attention_heads"] // tp
    mla_bytes = 2 * (hidden * (q + u + p) + q + u + heads * (q * (nope + p) + u * (nope + v) + 2 * hidden * v))
    return dict(
        embedding_head=4 * h["vocab_size"] * hidden // tp,
        dense=6 * hidden * h["intermediate_size"] // tp,
        kda=kda * kda_bytes,
        mla=mla * mla_bytes,
        shared=(layers - 1) * 6 * hidden * h["num_shared_experts"] * inner // tp,
        replicated_router=(layers - 1) * (2 * (2 * hidden * z + z + hidden * e) + 4 * e),
        norm_residual=2 * (6 * layers + 3) * hidden,
        experts=(layers - 1) * 6 * (e // ep) * z * inner,
    )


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
    require(
        engine.get("mamba_cache_mode", "none") == "none"
        and engine.get("kv_cache_dtype", "auto") in ("auto", "bfloat16"),
        "requires BF16 cache with mamba_cache_mode=none",
    )
    require(
        not any(
            engine.get(k)
            for k in (
                "kv_offloading_size",
                "cpu_offload_gb",
                "speculative_config",
                "disable_hybrid_kv_cache_manager",
                "quantization",
            )
        ),
        "unsupported vLLM engine option",
    )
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
        return ceil(length / block) + groups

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


def transfer(h, mesh, target, rank, planner=None):
    """Direct export, matrix reconstruction, or bounded expert All-to-All.

    For nested EP partitions all peers have equal tiles. Use the patched
    planner for a live verl config and the same closed form for CPU snapshots.
    """
    ep, ef = mesh.ep, mesh.efsdp
    require(max(ep, target) % min(ep, target) == 0, "requires nested EP partitions")
    mode = "exchange" if ep != target else "gather" if ef > 1 else "direct"
    e, z, i = h["num_experts"], h["routed_expert_hidden_size"], h["moe_intermediate_size"]
    result = {}
    for name, rows, cols, axis in (("gate_up_proj", z, 2 * i, 2), ("down_proj", i, z, 1)):
        size = 2 * (e // target) * rows * cols
        rounds = []
        if mode == "exchange":
            budget = 64 * 2**20
            degree = ef * max(1, ep // target)
            tile = size // degree
            chunk = 2 * max(1, budget // (2 * degree))
            if planner is not None:
                sends, receives, width, count = planner(
                    (e, rows, cols), (ef, ep), tuple(range(mesh.world)), (axis, 0), target, rank, 2, budget
                )
                require(
                    width * 2 == chunk
                    and len(sends) == len(receives) == degree
                    and count == ceil(tile / chunk)
                    and all(2 * x[-1] == tile for _, x in (*sends, *receives)),
                    "unexpected verl expert transfer plan",
                )
            for offset in range(0, tile, chunk):
                volume = degree * min(tile - offset, chunk)
                rounds.append(dict(send=volume, receive=volume))
        result[name] = dict(
            mode=mode, target_bytes=size, additional_bytes=0 if mode == "direct" else size, rounds=rounds
        )
    return result
