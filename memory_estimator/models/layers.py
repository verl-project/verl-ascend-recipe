"""Parameter inventory and logical FSDP groups for supported decoders."""

from dataclasses import dataclass

from ..core.config import Config
from ..core.parallel.cp import spec_for


@dataclass(frozen=True)
class Param:
    name: str
    shape: tuple[int, ...]
    group: str
    kind: str = "dense"
    tp_axis: int | None = None
    quantizable: bool = False


def inventory(c: Config):
    m, p = c.model, c.parallel
    H, intermediate, V = m.hidden, m.intermediate, m.vocab
    result = []

    def put(name, shape, group, kind="dense", axis=None, q=False):
        result.append(Param(name, tuple(shape), group, kind, axis, q))

    put("embed.weight", (V, H), "root")
    if m.output_head == "scalar":
        put("value_head.weight", (1, H), "root")
    elif not m.tied_embeddings:
        put("lm_head.weight", (V, H), "root", q=True)
    put("final_norm.weight", (H,), "root")
    for layer_index in range(m.layers):
        prefix = f"layers.{layer_index}"
        a = prefix if p.group_granularity == "layer" else prefix + ".attention"
        f = prefix if p.group_granularity == "layer" else prefix + ".mlp"
        put(prefix + ".norm1", (H,), a)
        for name, shape, axis, quantizable in parameter_specs(c, layer_index):
            put(prefix + "." + name, shape, a, axis=axis, q=quantizable)
        put(prefix + ".norm2", (H,), f)
        if m.experts and (layer_index + 1) % m.moe_every == 0:
            put(prefix + ".router", (m.experts, H), f)
            expert_group = f if p.expert_uses_dense_fsdp else prefix + ".experts"
            put(
                prefix + ".expert.gate_up",
                (m.experts, 2 * m.expert_intermediate, H),
                expert_group,
                "expert",
                q=True,
            )
            put(prefix + ".expert.down", (m.experts, H, m.expert_intermediate), expert_group, "expert", q=True)
        else:
            put(prefix + ".gate_up", (2 * intermediate, H), f, axis=0, q=True)
            put(prefix + ".down", (H, intermediate), f, axis=1, q=True)
    return result


def parameter_specs(c, layer):
    """Return (name,shape,tp_axis,quantizable) for analytical attention projections."""
    m, p = c.model, c.parallel
    s = spec_for(c, layer)
    H = m.hidden
    nh, nk, d = s.dimensions(m)
    if s.kind in ("mla", "dsa"):
        q = nh * (s.qk_nope_dim + s.qk_rope_dim)
        a = (
            [
                ("q_a", (s.q_lora_rank, H), None, True),
                ("q_b", (q, s.q_lora_rank), 0, True),
                ("q_norm", (s.q_lora_rank,), None, False),
            ]
            if s.q_lora_rank
            else [("q", (q, H), 0, True)]
        )
        a += [
            ("kv_a", (s.kv_lora_rank + s.qk_rope_dim, H), None, True),
            ("kv_norm", (s.kv_lora_rank,), None, False),
            ("kv_b", (nh * (s.qk_nope_dim + s.v_head_dim), s.kv_lora_rank), 0, True),
            ("o", (H, nh * s.v_head_dim), 1, True),
        ]
        if s.kind == "dsa":
            a.extend(
                [("index_q", (s.index_heads * s.index_dim, H), None, True), ("index_k", (s.index_dim, H), None, True)]
            )
        return a
    if s.kind in ("gdn", "kda"):
        return [
            ("q", (nh * s.state_key_dim, H), 0, True),
            ("k", (nh * s.state_key_dim, H), 0, True),
            ("v", (nh * s.state_value_dim, H), 0, True),
            ("gate", (nh * (s.state_key_dim if s.kind == "kda" else 1), H), 0, True),
            ("beta", (nh, H), 0, True),
            ("o", (H, nh * s.state_value_dim), 1, True),
        ]
    axis = None if nk == 1 and p.tp > 1 else 0
    projections = [
        ("q", (nh * d, H), 0, True),
        ("k", (nk * d, H), axis, True),
        ("v", (nk * d, H), axis, True),
        ("o", (H, nh * d), 1, True),
    ]
    if m.qk_norm:
        projections.extend((("q_norm", (d,), None, False), ("k_norm", (d,), None, False)))
    return projections
