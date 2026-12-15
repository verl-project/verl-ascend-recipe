"""Analytical activation estimates for a generic decoder/SwiGLU architecture."""
from dataclasses import dataclass
from math import ceil
from .config import DTYPE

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

def layer_memory(c, layer, rank=0):
    m,p,t,o=c.model,c.parallel,c.training,c.memory
    b=DTYPE[t.compute_dtype]; H=m.hidden; D=H//m.heads
    N=t.batch*t.seq//p.cp
    Nc=min(t.batch,o.chunk_batch or t.batch)*t.seq//p.cp
    q=m.heads*D//p.tp; kv=m.kv_heads*D//p.tp
    boundary=N*H*b
    # Residual/norm inputs, QKV, attention output; no exact autograd claim.
    save=3*boundary+N*(2*q+2*kv)*b
    temp=Nc*(q+2*kv+H)*b
    if o.attention=="eager":
        qlen=t.seq if p.cp>1 and p.cp_strategy=="ulysses" else t.seq//p.cp
        klen=t.seq
        heads=m.heads//p.tp//(p.cp if p.cp_strategy=="ulysses" else 1)
        score=min(t.batch,o.chunk_batch or t.batch)*heads*qlen*klen*b
        save+=score*ceil(t.batch/min(t.batch,o.chunk_batch or t.batch)); temp+=score
    else:
        save+=N*(m.heads//p.tp)*4 # approximate LSE
    ep=0; ep_tokens=0
    if m.experts and (layer+1)%m.moe_every==0:
        # Worst EP receiver is EP coordinate 0; conserve total assignments in group.
        er=rank%p.ep
        factor=p.expert_imbalance if er==0 else (p.ep-p.expert_imbalance)/(p.ep-1) if p.ep>1 else 1
        ep_tokens=ceil(N*m.top_k*factor)
        recv_chunk=ceil(Nc*m.top_k*factor)
        save+=ep_tokens*(H+3*m.expert_intermediate)*b+N*(m.experts*b+m.top_k*(8+b))
        # Explicit candidate estimate, not backend-verified allocation.
        multiplier={"eager":2.0,"fused":1.0,"mc2":1.5,"domino":1.5,"mx":1.25}[p.dispatcher]
        ep=ceil(multiplier*(Nc*m.top_k+recv_chunk)*H*b) if p.ep>1 else 0
        temp+=recv_chunk*(3*m.expert_intermediate+H)*b
    else:
        save+=N*3*(m.intermediate//p.tp)*b
        temp+=Nc*3*(m.intermediate//p.tp)*b
    cp=0
    if p.cp>1:
        cp=Nc*(q+2*kv)*b if p.cp_strategy=="ulysses" else 2*Nc*p.cp*kv*b
    tp=Nc*H*b if p.tp>1 else 0
    quant=0
    if o.quantization=="mxfp8":
        quant=Nc*(H+ceil(H/o.quant_block)*o.scale_bytes)
    return LayerMemory(save,boundary,temp,cp,ep,ep_tokens,tp,quant)

def quant_bytes(shape,block,scale_bytes):
    from math import prod
    rows=prod(shape[:-1]); blocks=ceil(shape[-1]/block)
    return rows*blocks*(block+scale_bytes)
