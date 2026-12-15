"""Parameter inventory and logical FSDP groups for supported decoders."""

from dataclasses import dataclass

from ..config import Config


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
    H, I, V, D = m.hidden, m.intermediate, m.vocab, m.hidden // m.heads
    result = []

    def put(name, shape, group, kind="dense", axis=None, q=False):
        result.append(Param(name, tuple(shape), group, kind, axis, q))

    put("embed.weight", (V, H), "root")
    if not m.tied_embeddings:
        put("lm_head.weight", (V, H), "root", q=True)
    put("final_norm.weight", (H,), "root")
    for l in range(m.layers):
        prefix = f"layers.{l}"
        a = prefix if p.group_granularity == "layer" else prefix + ".attention"
        f = prefix if p.group_granularity == "layer" else prefix + ".mlp"
        put(prefix + ".norm1", (H,), a)
        put(prefix + ".q", (m.heads * D, H), a, axis=0, q=True)
        for k in ("k", "v"):
            put(prefix + "." + k, (m.kv_heads * D, H), a, axis=0, q=True)
        put(prefix + ".o", (H, m.heads * D), a, axis=1, q=True)
        put(prefix + ".norm2", (H,), f)
        if m.experts and (l + 1) % m.moe_every == 0:
            put(prefix + ".router", (m.experts, H), f)
            put(
                prefix + ".expert.gate_up",
                (m.experts, 2 * m.expert_intermediate, H),
                prefix + ".experts",
                "expert",
                q=True,
            )
            put(prefix + ".expert.down", (m.experts, H, m.expert_intermediate), prefix + ".experts", "expert", q=True)
        else:
            put(prefix + ".gate_up", (2 * I, H), f, axis=0, q=True)
            put(prefix + ".down", (H, I), f, axis=1, q=True)
    return result
