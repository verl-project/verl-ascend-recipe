"""Local inference weights for the K3 vLLM-Ascend layout."""

from ..core.memory import aligned_bytes
from ..core.validation import require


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
        # AscendMLAImpl.process_weights_after_loading keeps kv_b_proj for
        # prefill and materializes contiguous W_UK_T and W_UV for decode.
        mla_decode=mla * 2 * heads * u * (nope + v),
        shared=(layers - 1) * 6 * hidden * h["num_shared_experts"] * inner // tp,
        replicated_router=(layers - 1) * (2 * (2 * hidden * z + z + hidden * e) + 4 * e),
        norm_residual=2 * (6 * layers + 3) * hidden,
        experts=(layers - 1) * 6 * (e // ep) * z * inner,
    )
