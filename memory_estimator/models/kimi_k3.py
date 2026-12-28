"""K3 wrap groups. Count public matrices along dim 0 and packed experts separately."""

from math import prod

from ..core.tensor import shard_shape
from ..core.validation import positive, require
from .base import Group


def vision_shapes(v):
    if not v:
        return
    if (
        v["merge_kernel_size"] != [2, 2]
        or v["merge_type"] != "sd2_tpool"
        or v["mm_projector_type"] != "patchmergerv2"
        or not v["use_rot_proj"]
        or any(v[k] for k in ("attn_bias", "linear_bias", "patch_embed_proj_bias"))
    ):
        raise ValueError("unsupported K3 vision layout")
    h, i, q, p, x = (
        v[k] for k in ("vt_hidden_size", "vt_intermediate_size", "qkv_hidden_size", "patch_size", "text_hidden_size")
    )
    yield "vision.patch", [(h, 3, p, p), (v["init_pos_emb_height"], v["init_pos_emb_width"], h), (h,)]
    for j in range(v["vt_num_hidden_layers"]):
        yield f"vision.{j}", [(h,), (h,), (i, h), (h, i), (3 * q, h), (h, q)]
    yield "projector", [(4 * h, 4 * h), (x, 4 * h), (x,), (x, x)]


def text_shapes(h):
    hidden, vocab = h["hidden_size"], h["vocab_size"]
    heads, q, u = h["num_attention_heads"], h["q_lora_rank"], h["kv_lora_rank"]
    p, d, v = h["qk_rope_head_dim"], h["qk_nope_head_dim"], h["v_head_dim"]
    lin = h["linear_attn_config"]
    n, dim = lin["num_heads"], lin["head_dim"]
    width = n * dim
    e, z, i = h["num_experts"], h["routed_expert_hidden_size"], h["moe_intermediate_size"]
    layers = set(range(1, h["num_hidden_layers"] + 1))
    full = layers.intersection(lin["full_attn_layers"])
    kda = layers.intersection(lin["kda_layers"])
    if not full or not kda or full & kda or full | kda != layers:
        raise ValueError("expected disjoint 1-based MLA and KDA layer lists")
    if h["first_k_dense_replace"] != 1 or h["moe_layer_freq"] != 1 or h["tie_word_embeddings"]:
        raise ValueError("requires one dense layer, then MoE, with untied embeddings")
    if not (
        lin["use_full_rank_gate"] and h["mla_use_output_gate"] and h["latent_moe_use_norm"] and h["attn_res_block_size"]
    ):
        raise ValueError("requires K3 gates, AttnRes and latent norm")
    yield "embed_tokens", [(vocab, hidden)], 0
    root = []
    for j in range(h["num_hidden_layers"]):
        root.extend([(hidden,)] * 4 + [(1, hidden)] * 2)
        if j + 1 in full:
            attn = [
                (q, hidden),
                (heads * (d + p), q),
                (u + p, hidden),
                (heads * (d + v), u),
                (hidden, heads * v),
                (heads * v, hidden),
                (q,),
                (u,),
            ]
        else:
            attn = (
                [(width, hidden)] * 4
                + [(hidden, width), (dim, hidden), (width, dim), (n, hidden), (n,), (width,), (dim,)]
                + [(width, 1, lin["short_conv_kernel_size"])] * 3
            )
        yield f"{j}.self_attn", attn, 0
        inner = i * h["num_shared_experts"] if j else h["intermediate_size"]
        mlp = [(inner, hidden)] * 2 + [(hidden, inner)]
        if j:
            router = [(e, hidden), (e,), (z, hidden), (hidden, z), (z,)]
            yield f"{j}.block_sparse_moe", router + mlp, 3 * e * z * i
        else:
            yield "0.mlp", mlp, 0
    yield "lm_head", [(vocab, hidden)], 0
    yield "root", root + [(hidden,), (hidden,), (1, hidden)], 0


def groups(hf, mesh, rank, *, use_framework=False):
    # The same per-parameter dim-0 partition as DTensor, including empty ranks.
    if use_framework:
        from torch.distributed.tensor import Shard

    def elements(shape, r):
        if use_framework:
            rows, _ = Shard.local_shard_size_and_offset(shape[0], mesh.fsdp, r)
            return rows * prod(shape[1:])
        return prod(shard_shape(shape, mesh.fsdp, r))

    def wrap(name, shapes, routed=0):
        def local(r):
            return sum(elements(s, r) for s in shapes)

        return Group(
            name,
            sum(map(prod, shapes)),
            local(0) * mesh.fsdp,
            local(rank),
            routed // mesh.ep,
            routed // (mesh.ep * mesh.efsdp),
        )

    vision = [wrap(*item) for item in vision_shapes(hf.get("vision_config"))]
    text = [wrap(*item) for item in text_shapes(hf["text_config"])]
    return vision, text


def validate(hf):
    h = hf["text_config"]
    positive(experts=h["num_experts"], topk=h["num_experts_per_token"])
    require(h["num_experts_per_token"] <= h["num_experts"], "top-k exceeds experts")
    positive(
        **{
            k: h[k]
            for k in (
                "num_hidden_layers",
                "hidden_size",
                "num_attention_heads",
                "attn_res_block_size",
                "vocab_size",
                "intermediate_size",
                "moe_intermediate_size",
                "routed_expert_hidden_size",
                "num_shared_experts",
            )
        }
    )
    positive(**{k: h["linear_attn_config"][k] for k in ("head_dim", "num_heads", "short_conv_kernel_size")})
