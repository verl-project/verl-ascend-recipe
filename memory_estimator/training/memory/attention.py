"""Per-layer attention memory models for context parallelism."""

from dataclasses import dataclass
from math import ceil

from ...core.config import DTYPE
from ...core.parallel.cp import spec_for, strategy_for, ulysses_degree
from ..optimization.chunk_mbs import effective_batch


@dataclass(frozen=True)
class AttentionMemory:
    architecture: str
    strategy: str
    saved: int
    temporary: int
    cp_buffer: int
    cp_backward: int
    cp_saved: int
    state_saved: int
    state_exchange: int
    score_elements: int
    layout: dict
    detail: dict


def attention_memory(config, layer):
    """Estimate per-layer activation, recurrent state, and CP communication memory."""
    model, parallel, training, memory = config.model, config.parallel, config.training, config.memory
    spec = spec_for(config, layer)
    strategy = strategy_for(config, spec)
    cp_degree = parallel.cp
    batch = training.batch
    sequence = training.seq
    local_sequence = sequence // cp_degree
    segments = training.sequence_segments or (sequence,)
    segment_queries = tuple(length // cp_degree * ulysses_degree(config, spec, strategy) for length in segments)
    chunk_batch = effective_batch(batch, memory.chunk_batch)
    width = DTYPE[training.compute_dtype]
    query_heads, kv_heads, head_dim = spec.dimensions(model)
    local_heads = query_heads // parallel.tp
    recurrent = spec.kind in ("gdn", "kda")
    mla = spec.kind in ("mla", "dsa")
    local_kv_heads = max(1, kv_heads // parallel.tp)
    inner_degree = ulysses_degree(config, spec, strategy)
    outer_degree = cp_degree // inner_degree
    attention_sequence = local_sequence * inner_degree
    attention_heads = local_heads // inner_degree
    # standard logical attention projection widths before CP
    query_width = local_heads * head_dim
    kv_width = 2 * local_kv_heads * head_dim
    output_width = local_heads * head_dim
    latent_width = 0
    if mla:
        query_width = local_heads * (spec.qk_nope_dim + spec.qk_rope_dim)
        output_width = local_heads * spec.v_head_dim
        latent_width = spec.kv_lora_rank + spec.qk_rope_dim  # compressed per-token representation, replicated across TP
        kv_width = (
            local_heads * (spec.qk_nope_dim + spec.qk_rope_dim + spec.v_head_dim)
            if spec.kv_representation == "expanded"
            else latent_width
        )
    if recurrent:
        query_width = local_heads * spec.state_key_dim
        kv_width = local_heads * (spec.state_key_dim + spec.state_value_dim)
        output_width = local_heads * spec.state_value_dim
        # All local projection/output activation estimates. Include low-rank projection input.
    saved = (
        batch
        * local_sequence
        * (
            query_width
            + kv_width
            + output_width
            + (latent_width if mla and spec.kv_representation == "expanded" else 0)
            + (spec.q_lora_rank if mla else 0)
        )
        * width
    )
    temporary = chunk_batch * local_sequence * (query_width + kv_width + output_width) * width
    forward_buffer = backward_buffer = cp_saved = state_saved = state_exchange = score_elements = 0
    detail = {}
    query_shape = (
        chunk_batch,
        attention_sequence,
        attention_heads,
        (spec.state_key_dim if recurrent else spec.qk_nope_dim + spec.qk_rope_dim if mla else head_dim),
    )
    if cp_degree > 1 and inner_degree > 1:
        forward_buffer = (
            chunk_batch * local_sequence * (query_width + kv_width + output_width) * width
        )  # conservative A2A transient pack/recv
        backward_buffer = forward_buffer
        detail["a2a_buffer_bytes"] = forward_buffer
    if recurrent:
        # State [batch, head, key_dim, value_dim], chunk snapshots for training.
        state_heads = attention_heads if inner_degree > 1 else local_heads
        per_state = batch * state_heads * spec.state_key_dim * spec.state_value_dim * DTYPE[spec.state_dtype]
        state_saved = sum(ceil(length / spec.state_chunk) for length in segment_queries) * per_state
        temporary += (
            len(segments)
            * chunk_batch
            * state_heads
            * spec.state_key_dim
            * spec.state_value_dim
            * DTYPE[spec.state_dtype]
        )
        if cp_degree > 1 and strategy == "state_prefix":
            state_exchange = (
                len(segments)
                * chunk_batch
                * local_heads
                * spec.state_key_dim
                * spec.state_value_dim
                * DTYPE[spec.state_dtype]
                * spec.state_summary_tensors
                * cp_degree
            )
            forward_buffer += state_exchange
            backward_buffer += state_exchange
            detail["state_summary_gather_bytes"] = state_exchange
        detail["state_saved_bytes"] = state_saved
    else:
        # KV exchange after any Ulysses inner group. Ring uses bounded local chunks.
        kv_block = (
            chunk_batch * attention_sequence * (kv_width // inner_degree if inner_degree > 1 else kv_width) * width
        )
        if cp_degree > 1 and strategy == "halo":
            halo = sum(min(length - length // cp_degree, max(0, spec.window - 1)) for length in segments)
            forward_buffer += chunk_batch * halo * kv_width * width
            backward_buffer += chunk_batch * halo * kv_width * width
            detail["halo_kv_bytes"] = chunk_batch * halo * kv_width * width
        if cp_degree > 1 and strategy == "kv_allgather":
            forward_buffer += chunk_batch * sequence * kv_width * width
            backward_buffer += chunk_batch * sequence * kv_width * width
            detail["full_kv_bytes"] = chunk_batch * sequence * kv_width * width
        if cp_degree > 1 and strategy in ("ring", "hierarchical") and outer_degree > 1:
            staging = kv_block * min(spec.ring_buffers, outer_degree)
            forward_buffer += staging
            backward_buffer += staging
            detail["ring_staging_bytes"] = staging
            # Eager score materialization: ring only a local block at a time (streaming assumption).
        key_len = attention_sequence if strategy in ("ring", "hierarchical") and outer_degree > 1 else sequence
        if spec.kind == "swa":
            key_len = min(key_len, spec.window) if strategy == "halo" else key_len
            # Windowed fused kernels need not materialize scores; eager full-mask path may.
        if spec.kind == "dsa":
            key_len = min(key_len, spec.sparse_topk)
        if (spec.kernel or memory.attention) == "eager":
            lengths = segment_queries if strategy in ("ring", "hierarchical") and outer_degree > 1 else segments
            score_elements = (
                chunk_batch * attention_heads * sum(q * min(k, key_len) for q, k in zip(segment_queries, lengths))
            )
            temporary += score_elements * width
            # Streaming ring accumulates block softmax; does not retain every score tile.
            if not (strategy in ("ring", "hierarchical") and outer_degree > 1):
                saved += score_elements * width * ceil(batch / chunk_batch)
        saved += batch * local_sequence * local_heads * 4  # LSE candidate
        if spec.kind == "dsa":
            idx_keys = chunk_batch * sequence * spec.index_dim * width
            idx_score = (
                chunk_batch * sum(length // cp_degree * length for length in segments) * spec.index_heads * 4
                if spec.index_materializes_scores
                else 0
            )
            idx_sel = batch * sum(length // cp_degree * min(length, spec.sparse_topk) for length in segments) * 8
            saved += idx_sel + batch * local_sequence * spec.index_heads * spec.index_dim * width
            temporary += idx_score
            if cp_degree > 1:
                forward_buffer += idx_keys
                backward_buffer += idx_keys
            detail.update(indexer_full_key_bytes=idx_keys, indexer_score_bytes=idx_score, indexer_indices_bytes=idx_sel)
    layout = {
        "q_compute_shape": list(query_shape),
        "local_tokens": batch * local_sequence,
        "sequence_after_a2a": attention_sequence,
        "heads_after_a2a": attention_heads,
        "kv_width_before_cp": kv_width,
        "latent_width": latent_width,
        "outer_cp": outer_degree,
    }
    return AttentionMemory(
        spec.kind,
        strategy,
        saved + state_saved,
        temporary,
        forward_buffer,
        backward_buffer,
        cp_saved,
        state_saved,
        state_exchange,
        score_elements,
        layout,
        detail,
    )
