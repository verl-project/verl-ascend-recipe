"""Rollout TP/PP replica weight, paged KV/state cache, prefill/decode estimates."""

from math import ceil, prod

from ..core.config import DTYPE, GIB, Config, Parallel
from ..core.parallel.cp import LATENT_ATTENTION, RECURRENT_ATTENTION, spec_for
from ..core.parallel.fsdp import shard_size
from ..models.layers import inventory
from .requests import requests, simulate_requests


def lengths(w):
    return [request.length for request in requests(w)]


def role_shapes(r, rank, *, grouped=False):
    """PP contiguous layers, TP sharding; TP rank within replica, EP shares TP axis."""
    c = Config(model=r.model, parallel=Parallel(world_size=1, fsdp=1))
    tp_rank = rank % r.tp
    pp_rank = rank // r.tp % r.pp
    layer_start = r.model.layers * pp_rank // r.pp
    layer_end = r.model.layers * (pp_rank + 1) // r.pp
    groups = {}
    for p in inventory(c):
        if p.name.startswith("layers."):
            layer_index = int(p.name.split(".")[1])
            if not layer_start <= layer_index < layer_end:
                continue
        elif p.name == "embed.weight":
            if pp_rank != 0 and not (r.model.tied_embeddings and pp_rank == r.pp - 1):
                continue
        elif pp_rank != r.pp - 1:
            continue
        shape = list(p.shape)
        if p.kind == "expert":
            # if EP enabled, shard expert axis; otherwise split each expert intermediate axis
            axis = 0 if r.ep > 1 else (1 if "gate_up" in p.name else 2)
            shape[axis] = shard_size(shape[axis], r.ep if r.ep > 1 else r.tp, tp_rank)
        elif p.tp_axis is not None:
            # MQA singleton KV replication as a candidate.
            ax = p.tp_axis
            is_kv = p.name.endswith((".k", ".v"))
            sp = spec_for(c, int(p.name.split(".")[1])) if is_kv and p.name.startswith("layers.") else None
            if sp is None or sp.dimensions(r.model)[1] != 1 or sp.kind in RECURRENT_ATTENTION:
                shape[ax] = shard_size(shape[ax], r.tp, tp_rank)
        groups[p.group] = groups.get(p.group, 0) + prod(shape)
    return c, range(layer_start, layer_end), groups if grouped else sum(groups.values())


def rollout_profiles(cfg):
    r = cfg.rollout
    replicas = len(r.devices) // (r.tp * r.pp)
    pending = requests(cfg.workload)
    return [simulate_requests(pending[i::replicas], r, cfg.workload.prefix_paths) for i in range(replicas)]


def estimate_rollout_rank(cfg, rank, profiles=None):
    r, w, c = cfg.rollout, cfg.workload, cfg.cluster
    model, layers, groups = role_shapes(r, rank, grouped=True)
    weight_groups = [n * DTYPE[r.dtype] for n in groups.values()]
    weight = sum(weight_groups)
    all_lengths = lengths(w)
    replicas = len(r.devices) // (r.tp * r.pp)
    assigned = all_lengths[rank // (r.tp * r.pp) :: replicas]
    # worst simultaneous final-token cohort per replica, not total dataset KV.
    active = sorted(assigned, reverse=True)[: r.max_num_seqs]
    blocks = 0
    shared_blocks = 0
    dynamic, windows, curve = ({}, {}, [])
    if r.dynamic_scheduling:
        dynamic, windows, curve = (profiles if profiles is not None else rollout_profiles(cfg))[rank // (r.tp * r.pp)]
        blocks = dynamic["blocks"]
        shared_blocks = dynamic["shared_prompt_blocks"]
    elif r.prefix_sharing:
        # only full prompt blocks, one copy per prompt represented in active cohort;
        # identity unavailable after sorting: use worst-case distinct prompts, bounded by total prompts.
        shared_blocks = min(w.prompts, len(active)) * (w.prompt_tokens // r.block_size)
        blocks = shared_blocks + sum(
            ceil((L + r.speculative_extra_tokens) / r.block_size) - w.prompt_tokens // r.block_size for L in active
        )
    else:
        blocks = sum(ceil((L + r.speculative_extra_tokens) / r.block_size) for L in active)
    active_count = dynamic.get("active_sequences", len(active))
    kv = state = index = 0
    entries = []
    per_block = 0
    per_state = 0
    per_window = dict.fromkeys(windows, 0)
    for layer_index in layers:
        s = spec_for(model, layer_index)
        nh, nk, d = s.dimensions(r.model)
        b = DTYPE[r.kv_dtype]
        if nh % r.tp:
            raise ValueError("rollout TP must divide layer query/state heads")
        local_h = nh // r.tp
        if s.kind in RECURRENT_ATTENTION:
            unit = local_h * s.state_key_dim * s.state_value_dim * DTYPE[s.state_dtype]
            per_state += unit
            size = active_count * unit
            state += size
            entries.append({"layer": layer_index, "kind": s.kind, "state_bytes": size})
            continue
        if s.kind in LATENT_ATTENTION:
            # Inference latent vs expanded representation explicitly selected.
            width = (
                s.kv_lora_rank + s.qk_rope_dim
                if s.kv_representation == "latent"
                else local_h * (s.qk_nope_dim + s.qk_rope_dim + s.v_head_dim)
            )
        else:
            if nk % r.tp and nk != 1:
                raise ValueError("rollout TP cannot divide KV heads")
            width = 2 * max(1, nk // r.tp) * d
        layer_blocks = blocks
        if s.kind == "swa" and r.dynamic_scheduling:
            layer_blocks = windows.get(s, blocks)
        elif s.kind == "swa":
            layer_blocks = min(
                blocks, sum(ceil(min(L + r.speculative_extra_tokens, s.window) / r.block_size) for L in active)
            )
        kv_unit = r.block_size * width * b
        index_unit = r.block_size * s.index_dim * b if s.kind == "dsa" else 0
        if s in per_window:
            per_window[s] += kv_unit + index_unit
        else:
            per_block += kv_unit + index_unit
        size = layer_blocks * kv_unit
        kv += size
        ix = layer_blocks * index_unit
        index += ix
        entries.append(
            {"layer": layer_index, "kind": s.kind, "kv_bytes": size, "index_cache_bytes": ix, "blocks": layer_blocks}
        )
    n_prefill = min(r.max_num_batched_tokens, sum(min(L, w.prompt_tokens) for L in active))
    n_prefill = dynamic.get("prefill_tokens", n_prefill)
    n_decode = dynamic.get("decode_tokens", len(active))
    # candidate live work tensors; independent configurable runtime/graph/workspace terms.
    prefill = n_prefill * r.model.hidden * DTYPE[r.dtype] * 6 + n_prefill * r.model.vocab * DTYPE[r.dtype] // max(
        1, r.tp
    )
    decode = n_decode * (r.model.hidden * 6 + r.model.vocab // max(1, r.tp)) * DTYPE[r.dtype]
    overhead = int(
        (r.graph_gib + r.workspace_gib + r.runtime_gib + r.extra_draft_weight_gib + r.extra_draft_cache_gib) * GIB
    )
    workspace_per_token = (r.model.hidden * 6 + ceil(r.model.vocab / r.tp)) * DTYPE[r.dtype]
    mixed = dynamic.get("batched_tokens", 0) * workspace_per_token
    live_workspace = max(prefill, decode, mixed)
    samples = [
        (
            tick,
            per_block * usage.blocks + sum(n * size for n, size in zip(usage.window_blocks, per_window.values())),
            usage.sequences * per_state,
            usage.tokens * workspace_per_token,
        )
        for tick, usage in curve
    ]
    needed = max((kv_bytes for _, kv_bytes, _, _ in samples), default=kv + index)
    active_cost = max(
        (state_bytes + workspace for _, _, state_bytes, workspace in samples), default=state + live_workspace
    )
    budget = max(0, int(c.capacity_gib * r.memory_utilization * GIB) - weight - overhead - active_cost)
    allocated = (
        needed if r.cache_mode == "demand" else budget if r.cache_mode == "budget" else int(r.fixed_cache_gib * GIB)
    )
    engine_cost = allocated + active_cost
    if r.cache_mode == "demand" and r.free_cache_engine and samples:
        engine_cost = max(kv_bytes + state_bytes + workspace for _, kv_bytes, state_bytes, workspace in samples)
    return {
        "weight_bytes": weight,
        "weight_group_bytes": weight_groups,
        "kv_demand_bytes": kv,
        "index_demand_bytes": index,
        "state_bytes": state,
        "kv_pool_bytes": allocated,
        "cache_demand_fits": needed <= allocated,
        "peak_cache_demand_bytes": needed,
        "engine_budget_fits": weight + overhead + engine_cost <= int(c.capacity_gib * r.memory_utilization * GIB),
        "prefill_bytes": prefill,
        "decode_bytes": decode,
        "active_sequences": active_count,
        **({"scheduler": dynamic, "mixed_workspace_bytes": live_workspace, "memory_curve": samples} if dynamic else {}),
        "blocks": blocks,
        "shared_prompt_blocks": shared_blocks,
        "replica": rank // (r.pp * r.tp),
        "pp_rank": rank // r.tp % r.pp,
        "tp_rank": rank % r.tp,
        "layers": entries,
    }
