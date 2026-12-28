"""Integer byte witnesses for full-layer recompute, BF16 AdamW and native Turbo."""

from math import ceil

from .memory.attention import eager_score_elements
from .memory.optimizer import adamw_bytes_per_element, state_bytes


def _gradient_bytes(group, world):
    # .grad views share the padded BF16 reduce-scatter output.
    return 2 * (group.padded // world + group.expert_shard)


def inventory(mesh, vision, text, optim, *, use_framework=False):
    all_groups = vision + text
    local = sum(g.local for g in all_groups)
    padding = sum(g.padded // mesh.fsdp - g.owned for g in all_groups)
    # Text-only GRPO never runs the vision encoder. AdamW initializes state
    # lazily for parameters with a gradient, excluding inactive parameters.
    active = sum(g.local for g in text)
    amsgrad = (optim.get("override_optimizer_config") or {}).get("amsgrad", False)
    width = adamw_bytes_per_element(amsgrad) if use_framework else state_bytes(1, 2 + int(amsgrad), 2, False)
    return dict(
        parameter=2 * local,
        weight_padding=2 * padding,
        adam=active * width,
        adam_bytes_per_element=width,
        vision_parameter=2 * sum(g.local for g in vision),
        full_vision_parameter=2 * sum(g.logical for g in vision),
        gradient=sum(_gradient_bytes(g, mesh.fsdp) for g in text),
        # Turbo distributes all expert modules before it wraps any in eFSDP.
        ep_parameter=2 * sum(g.expert for g in text),
        routed_parameter=2 * sum(g.expert_shard for g in text),
        global_parameters=sum(g.logical + g.expert * mesh.ep for g in all_groups),
    )


def microbatch(
    h, mesh, text, plan, batch, length, later, *, attention, chunk_tokens, replay, log_prob_chunk, forward_only=False
):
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
    # KimiMLP disables training-time chunking under no_grad.
    c = tokens if forward_only else min(tokens, chunk_tokens or tokens)
    boundary = 2 * tokens * hidden
    scores = eager_score_elements([length] * batch, h["num_attention_heads"]) if attention == "eager" else 0
    root = text[-1]
    order = text[:-1]
    prior = sum(_gradient_bytes(g, world) for g in text) if later else 0
    # The input rows (T-1) coexist with the aligned T rows during the model
    # forward. Each row holds int64 expert IDs and BF16 weights.
    route_width = 10 * layers * h["num_experts_per_token"] if replay else 0
    live = dict(root_out=2 * root.padded, prior_grad=prior)
    peaks = {}

    def record(op, **terms):
        sizes = {k: v for k, v in (base | terms).items() if v}
        total = sum(sizes.values())
        if total > peaks.get(phase, {}).get("bytes", -1):
            peaks[phase] = dict(bytes=total, module=g.name, operation=op, breakdown=sizes)

    for phase, seq in (("forward", order), ("backward", order[::-1])):
        back = phase == "backward"
        if back and forward_only:
            break
        depth = plan.get(f"num_to_{phase}_prefetch", 0)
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
                hidden_inputs=(min(nr, 1) if forward_only else nr) * boundary,
                attnres=(versions if forward_only else versions * (versions + 1) // 2) * boundary,
                topk_cache=0 if forward_only else max(0, nr - 1 - int(att and not back)) * rows * 12,
                r3_input=0 if back else route_width * (tokens - batch),
                r3=route_width * tokens if name != "embed_tokens" else 0,
            )
            if back and j:
                prev = seq[j - 1]
                base["pending_rs"] = 2 * (prev.padded + prev.expert)
            out = 2 * g.padded
            record("copy_out", ag_out=out, ag_flat=out)
            fetch = seq[j + 1 : j + 1 + depth]
            prefetch = 2 * sum(a.padded for a in fetch)
            # Native FSDP2 releases the all-gather result after backward
            # copy-out. Only the unsharded parameters are used in compute.
            gathered = dict(ag_out=out, pending_ag=0 if back else out, prefetch=prefetch)
            work = dict(**gathered, full_gradient=2 * g.logical if back else 0)
            if name == "0.mlp":
                dense = h["intermediate_size"]
                if back and c < tokens:
                    work.update(partial_dw=2 * hidden * dense, add_output=2 * hidden * dense)
                record("dense", **work, gate_up=4 * c * dense)
            elif att:
                if layer + 1 in full:
                    q = h["qk_nope_head_dim"] + h["qk_rope_head_dim"]
                    width = h["v_head_dim"] if attention == "eager" else q
                    if attention == "eager":
                        work.update(scores=2 * scores, softmax_fp32=4 * scores)
                    record("mla", **work, qkv=2 * tokens * h["num_attention_heads"] * (2 * q + width))
                else:
                    record("kda", **work, qkv=6 * tokens * lin["num_heads"] * lin["head_dim"])
            elif g.expert:
                experts = h["num_experts"]
                record(
                    "route",
                    **gathered,
                    router_fp32=4 * (tokens * experts + tokens * hidden + experts * hidden),
                )
                # The size-one path copies its input into an unsharded
                # parameter. Shard(1/2) additionally repacks the all-gather.
                ex = 2 * g.expert
                if ef > 1:
                    record("expert_copy", **gathered, expert_out=ex, expert_flat=ex, expert_repack=ex)
                record(
                    "experts",
                    **work,
                    expert_out=ex,
                    expert_flat=ex if ef > 1 and not back else 0,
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
                    # Padded, unfused verl log-probability path concatenates
                    # the unbound logits after the model's output dtype cast.
                    width = 2 if plan.get("output_dtype") in ("bf16", "bfloat16") else 4
                    record(
                        "log_probs",
                        logits=width * tokens * vocab,
                        concatenated=width * tokens * vocab,
                        fp32_chunk=4 * min(tokens, log_prob_chunk) * vocab if forward_only and width == 2 else 0,
                    )
                record("projection", **work, logits=2 * tokens * vocab)
            else:
                record("embedding", **work, output=boundary)
            if back:
                rs = 2 * (g.padded + g.expert)
                output = _gradient_bytes(g, world)
                record("pack", prefetch=prefetch, rs_input=rs, source_gradient=2 * (g.logical + g.expert))
                record("reduce", prefetch=prefetch, rs_input=rs, rs_output=output)
                # foreach_reduce installs the first output as .grad. Subsequent
                # microbatches add into that same storage in place.
                if not later:
                    live["gradients"] = live.get("gradients", 0) + output
    if not forward_only:
        g = root
        base = {k: v for k, v in live.items() if k != "root_out"}
        record("root_reduce", root_gradient=2 * root.logical, root_rs_input=2 * root.padded)
    return peaks
