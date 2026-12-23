"""Context-parallel strategy selection, validation, and common sizing."""

from ..config import DTYPE
from ..config.model_config import AttentionSpec

LEGACY_STRATEGIES = ("ulysses", "kv_allgather")
CP_STRATEGIES = (*LEGACY_STRATEGIES, "ring", "hierarchical", "state_prefix", "kcp", "halo", "none")
RECURRENT_ATTENTION = ("gdn", "kda")
LATENT_ATTENTION = ("mla", "dsa")
ATTENTION_KINDS = ("mha", "gqa", "mqa", "swa", *RECURRENT_ATTENTION, *LATENT_ATTENTION)


def uses_attention_model(config):
    """Select per-layer sizing for explicit specs or new CP strategies."""
    return bool(config.model.attention_layers) or config.parallel.cp_strategy not in LEGACY_STRATEGIES


def local_tokens(batch, seq, degree):
    """Return the number of tokens on the local context rank."""
    return batch * seq // degree


def buffer_bytes(tokens, query, kv, width, degree, strategy):
    """Size the modeled Ulysses or KV-AllGather buffer."""
    if degree == 1:
        return 0
    if strategy == "ulysses":
        return tokens * (query + 2 * kv) * width
    return 2 * tokens * degree * kv * width


def spec_for(config, layer):
    """Use a shared attention spec or the entry for this layer."""
    specs = config.model.attention_layers
    if not specs:
        return AttentionSpec()
    raw = specs[layer] if len(specs) > 1 else specs[0]
    if isinstance(raw, AttentionSpec):
        return raw
    if not isinstance(raw, dict):
        raise TypeError(f"layer {layer}: expected an attention configuration object")
    try:
        return AttentionSpec(**raw)
    except TypeError as error:
        raise ValueError(f"layer {layer}: {error}") from error


def strategy_for(config, spec):
    """Resolve the global or per-layer strategy, including KCP dispatch."""
    strategy = spec.cp_strategy if spec.cp_strategy is not None else config.parallel.cp_strategy
    if strategy != "kcp":
        return strategy
    if spec.kind == "mla":
        return "ulysses"
    if spec.kind == "kda":
        return "state_prefix"
    raise ValueError("KCP model supports MLA and KDA layers only")


def ulysses_degree(config, spec, strategy):
    """Return the inner head-A2A group size, independent of the outer ring."""
    if config.parallel.cp == 1:
        return 1
    if strategy == "ulysses":
        return config.parallel.cp
    return spec.hierarchical_ulysses if strategy == "hierarchical" else 1


def validate_attention(config):
    """Reject attention layouts that the communication models cannot represent."""
    p, t, m = config.parallel, config.training, config.model
    if p.cp_strategy not in CP_STRATEGIES:
        raise ValueError("unknown CP strategy")
    if not isinstance(m.attention_layers, (list, tuple)) or len(m.attention_layers) not in (0, 1, m.layers):
        raise ValueError("attention_layers must have 0, 1 or model.layers entries")
    if not uses_attention_model(config):
        if m.heads % p.tp or m.kv_heads % p.tp:
            raise ValueError("TP must evenly divide heads and KV heads")
        if p.cp_strategy == "ulysses" and ((m.heads // p.tp) % p.cp or (m.kv_heads // p.tp) % p.cp):
            raise ValueError("Ulysses CP must divide local Q/KV heads")
        return

    for layer in range(m.layers):
        spec = spec_for(config, layer)
        if spec.kind not in ATTENTION_KINDS:
            raise ValueError(f"layer {layer}: unknown attention architecture")
        strategy = strategy_for(config, spec)
        if strategy not in CP_STRATEGIES:
            raise ValueError(f"layer {layer}: unknown CP strategy")
        kcp = p.cp_strategy == "kcp" or spec.cp_strategy == "kcp"
        if kcp and (p.tp != 1 or t.batch != 1):
            raise ValueError("KCP requires TP=1 and batch=1")
        if p.cp_strategy == "kcp" and spec.cp_strategy not in (None, "kcp"):
            raise ValueError("KCP uses automatic per-layer MLA/KDA dispatch")
        if p.cp > 1 and strategy == "none":
            raise ValueError("CP>1 requires a strategy for every layer")
        if spec.kernel is not None and spec.kernel not in ("flash", "eager"):
            raise ValueError("invalid attention kernel")
        optional = (spec.heads, spec.kv_heads, spec.head_dim, spec.q_lora_rank, spec.window, spec.sparse_topk)
        required = (
            spec.qk_nope_dim,
            spec.qk_rope_dim,
            spec.v_head_dim,
            spec.kv_lora_rank,
            spec.index_heads,
            spec.index_dim,
            spec.state_key_dim,
            spec.state_value_dim,
            spec.state_chunk,
            spec.state_summary_tensors,
            spec.ring_buffers,
            spec.hierarchical_ulysses,
        )
        if any(type(x) is not int or x < 0 for x in optional) or any(type(x) is not int or x <= 0 for x in required):
            raise ValueError("invalid attention dimensions")
        heads, kv_heads, _ = spec.dimensions(m)
        if heads % p.tp:
            raise ValueError("TP must divide query/state heads")
        recurrent = spec.kind in RECURRENT_ATTENTION
        latent = spec.kind in LATENT_ATTENTION
        if not (recurrent or latent):
            if heads % kv_heads or (kv_heads % p.tp and kv_heads != 1):
                raise ValueError("Q/KV heads incompatible with TP (only singleton KV replication supported)")
            if (spec.kind == "mha" and heads != kv_heads) or (spec.kind == "mqa" and kv_heads != 1):
                raise ValueError("MHA/MQA head mismatch")
        if strategy == "halo" and spec.kind != "swa":
            raise ValueError("halo CP is only modeled for causal SWA")
        if spec.kind == "swa" and not spec.window:
            raise ValueError("SWA requires window")
        if spec.kind == "dsa" and not spec.sparse_topk:
            raise ValueError("DSA requires sparse_topk")
        if spec.state_dtype not in DTYPE or spec.kv_representation not in ("expanded", "latent"):
            raise ValueError("invalid state dtype or KV representation")
        if recurrent and p.cp > 1 and strategy not in ("ulysses", "state_prefix"):
            raise ValueError("recurrent attention supports only Ulysses or state_prefix")
        if not recurrent and strategy == "state_prefix":
            raise ValueError("state_prefix requires GDN/KDA")
        if kcp and recurrent and spec.state_key_dim > 256:
            raise ValueError("KCP KDA key head dimension must not exceed 256")
        ulysses = ulysses_degree(config, spec, strategy)
        if latent and spec.kv_representation == "latent" and ulysses > 1:
            raise ValueError("latent MLA head-A2A not modeled; use expanded KV or ring/KV gather")
        if p.cp % ulysses or (heads // p.tp) % ulysses:
            raise ValueError("A2A degree must divide CP and local query/state heads")
        if not (latent or recurrent) and max(1, kv_heads // p.tp) % ulysses:
            raise ValueError("A2A must divide local KV heads (no implicit KV duplication)")
