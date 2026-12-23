"""Integer byte witnesses for full-layer recompute, BF16 AdamW and native Turbo."""

from math import ceil

from ..memory.optimizer import state_bytes
from ..simulator.memory_pool import aligned_bytes
from .model import groups


def inventory(hf, mesh, rank):
    vision, text = groups(hf, mesh, rank)
    all_groups = vision + text
    local = sum(g.local for g in all_groups)
    padding = sum(g.padded // mesh.fsdp - g.owned for g in all_groups)
    return text, dict(
        parameter=2 * local,
        weight_padding=2 * padding,
        adam=state_bytes(local, 2, 2, False),
        vision_parameter=2 * sum(g.local for g in vision),
        full_vision_parameter=2 * sum(g.logical for g in vision),
        gradient=2 * sum(g.local for g in text),
        routed_parameter=2 * sum(g.expert_shard for g in text),
        global_parameters=sum(g.logical + g.expert * mesh.ep for g in all_groups),
    )


def gradient_blocks(g, world, expert_width):
    # One public and one packed expert allocation per wrapped group.
    def block(size):
        return aligned_bytes(size + 32, 512) if size else 0

    return block(2 * (g.padded // world)) + block(expert_width * g.expert_shard)


def microbatch(h, mesh, text, plan, batch, length, later, *, attention, chunk_tokens, replay):
    """Peak over copy, compute and reduction events, excluding persistent state.

    Each key denotes a distinct allocation. Pending collectives are kept until
    their consumer finishes. A reduced view already in .grad has no extra cost.
    """
    world, ef = mesh.fsdp, mesh.efsdp
    layers, hidden, vocab = h["num_hidden_layers"], h["hidden_size"], h["vocab_size"]
    tokens = length * batch
    rows = tokens * h["num_experts_per_token"]
    z, inner = h["routed_expert_hidden_size"], h["moe_intermediate_size"]
    lin = h["linear_attn_config"]
    full = set(lin["full_attn_layers"])
    c = min(tokens, chunk_tokens or tokens)
    boundary = 2 * tokens * hidden
    root = text[-1]
    order = text[:-1]
    prior = sum(gradient_blocks(g, world, 2) for g in order) if later else 0
    live = dict(root_out=2 * root.padded, r3=10 * layers * rows if replay else 0, prior_grad=prior)
    peaks = {}

    def record(op, **terms):
        sizes = {k: v for k, v in (base | terms).items() if v}
        total = sum(sizes.values())
        if total > peaks.get(phase, {}).get("bytes", -1):
            peaks[phase] = dict(bytes=total, module=g.name, operation=op, breakdown=sizes)

    for phase, seq in (("forward", order), ("backward", order[::-1])):
        back = phase == "backward"
        depth = plan[f"num_to_{phase}_prefetch"]
        if type(depth) is not int or depth < 0:
            raise ValueError("invalid prefetch depth")
        for j, g in enumerate(seq):
            name = g.name
            layer = int(name.split(".")[0]) if name[0].isdigit() else None
            att = name.endswith(".self_attn")
            nr = layers if name == "lm_head" else 0 if layer is None else layer + 1
            versions = ceil(nr / h["attn_res_block_size"])
            base = dict(
                live,
                hidden_inputs=nr * boundary,
                attnres=versions * (versions + 1) // 2 * boundary,
                topk_cache=max(0, nr - 1 - int(att and not back)) * rows * 12,
            )
            if back and j:
                base["pending_rs"] = 2 * seq[j - 1].padded
            out = 2 * g.padded
            record("copy_out", ag_out=out, ag_flat=out)
            fetch = seq[j + 1 : j + 1 + depth]
            prefetch = 2 * sum(a.padded for a in fetch)
            work = dict(ag_out=out, pending_ag=out, prefetch=prefetch, full_gradient=2 * g.logical if back else 0)
            if name == "0.mlp":
                if back and fetch:
                    # During recomputation attention moves from prefetch to
                    # compute, and the next prefetch can start on embedding.
                    work.update(
                        attention_out=2 * fetch[0].padded,
                        attention_ag=2 * fetch[0].padded,
                        prefetch=2 * sum(a.padded for a in seq[j + 2 : j + 2 + depth]),
                        older_rs=2 * seq[j - 2].padded if j >= 2 else 0,
                    )
                dense = h["intermediate_size"]
                if back and c < tokens:
                    work.update(partial_dw=2 * hidden * dense, add_output=2 * hidden * dense)
                record("dense", **work, gate_up=4 * c * dense)
            elif att:
                if layer + 1 in full:
                    q = h["qk_nope_head_dim"] + h["qk_rope_head_dim"]
                    width = h["v_head_dim"] if attention == "eager" else q
                    if attention == "eager":
                        entries = batch * h["num_attention_heads"] * length**2
                        work.update(scores=2 * entries, softmax_fp32=4 * entries)
                    record("mla", **work, qkv=2 * tokens * h["num_attention_heads"] * (2 * q + width))
                else:
                    record("kda", **work, qkv=6 * tokens * lin["num_heads"] * lin["head_dim"])
            elif g.expert:
                experts = h["num_experts"]
                record(
                    "route",
                    ag_out=out,
                    pending_ag=out,
                    prefetch=prefetch,
                    router_fp32=4 * (tokens * experts + tokens * hidden + experts * hidden),
                )
                # When eFSDP=1 the local expert is already resident.
                ex = 2 * g.expert if ef > 1 else 0
                if ex:
                    record("expert_copy", ag_out=out, pending_ag=out, prefetch=prefetch, expert_out=ex, expert_flat=ex)
                record(
                    "experts",
                    **work,
                    expert_out=ex,
                    expert_gradient=2 * g.expert if back else 0,
                    dispatch_send=2 * rows * z,
                    dispatch_recv=2 * rows * z,
                    gate_up=4 * rows * inner,
                    activation=2 * rows * inner,
                    shared_gate_up=4 * c * inner * h["num_shared_experts"],
                )
            elif name == "lm_head":
                if not back:
                    record("cast", logits=2 * tokens * vocab, logits_fp32=4 * tokens * vocab)
                record("projection", **work, logits=2 * tokens * vocab)
            else:
                record("embedding", **work, output=boundary)
            if back:
                rs = 2 * (g.padded + (g.expert if ef > 1 else 0))
                output = 2 * (g.padded // world + (g.expert_shard if ef > 1 else 0))
                record("pack", prefetch=prefetch, rs_input=rs, source_gradient=2 * (g.logical + g.expert))
                record("reduce", prefetch=prefetch, rs_input=rs, rs_output=output)
                # Accumulation can overlap prior BF16 .grad and temporary
                # reductions with FP32-equivalent expert storage.
                live["gradients"] = live.get("gradients", 0) + (gradient_blocks(g, world, 4) if later else 2 * g.local)
    g = root
    base = {k: v for k, v in live.items() if k != "root_out"}
    record("root_reduce", root_gradient=2 * root.logical, root_rs_input=2 * root.padded)
    return peaks
