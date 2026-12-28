"""Parameter shapes for comparing Qwen3 checkpoints, independent of any wrap plan."""

from ..core.validation import positive, require


def qwen3_shapes(hf) -> dict[str, tuple[int, ...]]:
    """Count each weight once, using the packed expert layout of Transformers."""
    kind = hf["model_type"]
    require(kind in ("qwen3", "qwen3_moe"), "expected a Qwen3 text config")
    layers, hidden, vocab = hf["num_hidden_layers"], hf["hidden_size"], hf["vocab_size"]
    inner, heads = hf["intermediate_size"], hf["num_attention_heads"]
    kv = hf.get("num_key_value_heads")
    kv = heads if kv is None else kv
    positive(layers=layers, hidden=hidden, vocab=vocab, inner=inner, heads=heads, kv_heads=kv)
    require(heads % kv == 0, "KV heads must divide query heads")
    dim = hf.get("head_dim")
    if dim is None:
        require(hidden % heads == 0, "head_dim required for uneven hidden size")
        dim = hidden // heads
    positive(head_dim=dim)

    dense = hf.get("mlp_only_layers") or []
    if kind == "qwen3_moe":
        experts = hf.get("num_experts", hf.get("num_local_experts"))
        width = hf["moe_intermediate_size"]
        step, top_k = hf.get("decoder_sparse_step", 1), hf["num_experts_per_tok"]
        positive(experts=experts, width=width, step=step, top_k=top_k)
        require(top_k <= experts, "top-k exceeds experts")
        require(all(type(i) is int and 0 <= i < layers for i in dense), "invalid mlp_only_layers")

    shapes = {"model.embed_tokens.weight": (vocab, hidden), "model.norm.weight": (hidden,)}
    if not hf.get("tie_word_embeddings", False):
        shapes["lm_head.weight"] = (vocab, hidden)
    q, k = heads * dim, kv * dim
    projections = {"q": (q, hidden), "k": (k, hidden), "v": (k, hidden), "o": (hidden, q)}
    for index in range(layers):
        layer = f"model.layers.{index}"
        shapes[f"{layer}.input_layernorm.weight"] = (hidden,)
        shapes[f"{layer}.post_attention_layernorm.weight"] = (hidden,)
        for name, shape in projections.items():
            shapes[f"{layer}.self_attn.{name}_proj.weight"] = shape
            if hf.get("attention_bias", False):
                shapes[f"{layer}.self_attn.{name}_proj.bias"] = (shape[0],)
        shapes[f"{layer}.self_attn.q_norm.weight"] = (dim,)
        shapes[f"{layer}.self_attn.k_norm.weight"] = (dim,)
        if kind == "qwen3_moe" and index not in dense and (index + 1) % step == 0:
            shapes[f"{layer}.mlp.gate.weight"] = (experts, hidden)
            shapes[f"{layer}.mlp.experts.gate_up_proj"] = (experts, 2 * width, hidden)
            shapes[f"{layer}.mlp.experts.down_proj"] = (experts, hidden, width)
        else:
            shapes[f"{layer}.mlp.gate_proj.weight"] = (inner, hidden)
            shapes[f"{layer}.mlp.up_proj.weight"] = (inner, hidden)
            shapes[f"{layer}.mlp.down_proj.weight"] = (hidden, inner)
    return shapes
