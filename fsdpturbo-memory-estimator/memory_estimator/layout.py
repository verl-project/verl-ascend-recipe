"""Logical parameter layout; no torch or accelerator allocations."""
from dataclasses import dataclass
from math import prod, ceil
from .config import Config

def shard_size(n, degree, rank):
    # torch.chunk-like contiguous ceil tiles, including empty trailing ranks.
    tile=ceil(n/degree)
    return max(0,min(tile,n-rank*tile))

@dataclass(frozen=True)
class Mesh:
    world: int
    fsdp: int
    tp: int
    ep: int
    efsdp: int
    cp: int
    @classmethod
    def from_config(cls,c):
        p=c.parallel
        return cls(p.world_size,p.fsdp,p.tp,p.ep,p.efsdp,p.cp)
    def coords(self,r):
        if not 0<=r<self.world: raise ValueError("rank outside world")
        return {"dp":r//(self.fsdp*self.tp),"fsdp":r//self.tp%self.fsdp,
                "tp":r%self.tp,"edp":r//(self.efsdp*self.ep),
                "efsdp":r//self.ep%self.efsdp,"ep":r%self.ep,
                "cp":r//self.tp%self.cp}

@dataclass(frozen=True)
class Param:
    name: str
    shape: tuple[int,...]
    group: str
    kind: str = "dense"
    tp_axis: int|None = None
    quantizable: bool = False

@dataclass(frozen=True)
class Layout:
    param: Param
    pre_fsdp_shape: tuple[int,...]
    local_shape: tuple[int,...]
    padded_elements: int
    degree: int
    replica_degree: int
    @property
    def full(self): return prod(self.pre_fsdp_shape)
    @property
    def local(self): return prod(self.local_shape)

def inventory(c:Config):
    m,p=c.model,c.parallel
    H,I,V,D=m.hidden,m.intermediate,m.vocab,m.hidden//m.heads
    result=[]
    def put(name,shape,group,kind="dense",axis=None,q=False):
        result.append(Param(name,tuple(shape),group,kind,axis,q))
    put("embed.weight",(V,H),"root")
    if not m.tied_embeddings: put("lm_head.weight",(V,H),"root",q=True)
    put("final_norm.weight",(H,),"root")
    for l in range(m.layers):
        prefix=f"layers.{l}"
        a=prefix if p.group_granularity=="layer" else prefix+".attention"
        f=prefix if p.group_granularity=="layer" else prefix+".mlp"
        put(prefix+".norm1",(H,),a)
        put(prefix+".q",(m.heads*D,H),a,axis=0,q=True)
        for k in ("k","v"): put(prefix+"."+k,(m.kv_heads*D,H),a,axis=0,q=True)
        put(prefix+".o",(H,m.heads*D),a,axis=1,q=True)
        put(prefix+".norm2",(H,),f)
        if m.experts and (l+1)%m.moe_every==0:
            put(prefix+".router",(m.experts,H),f)
            put(prefix+".expert.gate_up",(m.experts,2*m.expert_intermediate,H),prefix+".experts","expert",q=True)
            put(prefix+".expert.down",(m.experts,H,m.expert_intermediate),prefix+".experts","expert",q=True)
        else:
            put(prefix+".gate_up",(2*I,H),f,axis=0,q=True)
            put(prefix+".down",(H,I),f,axis=1,q=True)
    return result

def layout(c:Config, param:Param, rank:int):
    mesh=Mesh.from_config(c); r=mesh.coords(rank); p=c.parallel
    s=list(param.shape)
    if param.kind=="expert":
        s[0]=shard_size(s[0],p.ep,r["ep"])
        degree=p.efsdp; pos=r["efsdp"]; axis=0 if c.memory.low_precision_ag or len(s)==1 else 1
        replica=p.world_size//(p.ep*p.efsdp)
    else:
        if param.tp_axis is not None:
            a=param.tp_axis; s[a]=shard_size(s[a],p.tp,r["tp"])
        degree=p.fsdp; pos=r["fsdp"]; axis=0
        replica=p.world_size//(p.fsdp*p.tp)
    local=list(s); local[axis]=shard_size(s[axis],degree,pos)
    padded=ceil(s[axis]/degree)*degree*prod(x for i,x in enumerate(s) if i!=axis)
    return Layout(param,tuple(s),tuple(local),padded,degree,replica)

def group_layouts(c,rank):
    groups={}
    for param in inventory(c):
        groups.setdefault(param.group,[]).append(layout(c,param,rank))
    return groups
