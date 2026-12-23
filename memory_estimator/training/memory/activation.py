"""Analytical activation estimates for a generic decoder/SwiGLU architecture."""

from dataclasses import dataclass
from math import ceil

from ...core.config import DTYPE
from ...core.parallel import cp, ep, tp
from ..optimization.chunk_mbs import effective_batch
from ..optimization.quantization import activation_bytes
from .attention import attention_memory


@dataclass(frozen=True)
class LayerMemory:
    saved: int
    boundary: int
    temporary: int
    cp_buffer: int
    ep_buffer: int
    ep_tokens: int
    tp_buffer: int
    quant_buffer: int
    cp_backward: int | None = None
    attention_state: int = 0


def layer_memory(c, layer, rank=0):
    m, p, t, o = c.model, c.parallel, c.training, c.memory
    b = DTYPE[t.compute_dtype]
    H = m.hidden
    D = m.head_dim or H // m.heads
    N = cp.local_tokens(t.batch, t.seq, p.cp)
    chunk = effective_batch(t.batch, o.chunk_batch)
    Nc = cp.local_tokens(chunk, t.seq, p.cp)
    q = m.heads * D // p.tp
    kv = m.kv_heads * D // p.tp
    boundary = N * H * b
    attn = attention_memory(c, layer) if cp.uses_attention_model(c) else None
    if attn is not None:
        save = 3 * boundary + attn.saved
        temp = Nc * H * b + attn.temporary
        cp_buffer, cp_backward, state = attn.cp_buffer, attn.cp_backward, attn.state_saved
    else:
        # Residual/norm inputs, QKV, attention output; no exact autograd claim.
        save = 3 * boundary + N * (2 * q + 2 * kv) * b
        temp = Nc * (q + 2 * kv + H) * b
        if o.attention == "eager":
            qlen = t.seq if p.cp > 1 and p.cp_strategy == "ulysses" else t.seq // p.cp
            klen = t.seq
            heads = m.heads // p.tp // (p.cp if p.cp_strategy == "ulysses" else 1)
            score = chunk * heads * qlen * klen * b
            save += score * ceil(t.batch / chunk)
            temp += score
        else:
            save += N * (m.heads // p.tp) * 4  # approximate LSE
        cp_buffer = cp.buffer_bytes(Nc, q, kv, b, p.cp, p.cp_strategy)
        cp_backward, state = cp_buffer, 0
    ep_buffer = ep_tokens = 0
    if m.experts and (layer + 1) % m.moe_every == 0:
        ep_tokens, recv_chunk = ep.routed_tokens(N, Nc, m.top_k, p, rank)
        save += ep_tokens * (H + 3 * m.expert_intermediate) * b + N * (m.experts * b + m.top_k * (8 + b))
        ep_buffer = ep.buffer_bytes(Nc * m.top_k, recv_chunk, H, b, p)
        temp += recv_chunk * (3 * m.expert_intermediate + H) * b
    else:
        save += N * 3 * (m.intermediate // p.tp) * b
        temp += Nc * 3 * (m.intermediate // p.tp) * b
    tp_buffer = tp.buffer_bytes(Nc, H, b, p.tp)
    quant = activation_bytes(Nc, H, o)
    return LayerMemory(save, boundary, temp, cp_buffer, ep_buffer, ep_tokens, tp_buffer, quant, cp_backward, state)
