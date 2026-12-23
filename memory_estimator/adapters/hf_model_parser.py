from ..core.config import Model


def from_hf_config(hf, *, moe_every=1, **overrides):
    """For standard decoder-only GQA/SwiGLU models with regular MoE cadence.

    Supply overrides for model-specific fields. This does not load model weights.
    """
    required = {
        "layers": "num_hidden_layers",
        "hidden": "hidden_size",
        "heads": "num_attention_heads",
        "intermediate": "intermediate_size",
        "vocab": "vocab_size",
    }
    result = {k: hf[v] for k, v in required.items()}
    result.update(
        kv_heads=hf.get("num_key_value_heads", result["heads"]),
        head_dim=hf.get("head_dim") or 0,
        qk_norm=hf.get("model_type") in {"qwen3", "qwen3_moe"},
        experts=hf.get("num_experts", hf.get("num_local_experts", 0)),
        expert_intermediate=hf.get("moe_intermediate_size", result["intermediate"]),
        top_k=hf.get("num_experts_per_tok", 2),
        moe_every=moe_every,
        tied_embeddings=hf.get("tie_word_embeddings", False),
    )
    result.update(overrides)
    return Model(**result)
