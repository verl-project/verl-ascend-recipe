"""Portable estimator configuration (not a drop-in Turbo YAML parser)."""
from dataclasses import dataclass, fields
import json
from pathlib import Path

DTYPE = {"fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "int32": 4, "int64": 8}
GIB = 1024**3

@dataclass(frozen=True)
class Model:
    layers: int = 12
    hidden: int = 1024
    heads: int = 16
    kv_heads: int = 4
    intermediate: int = 4096
    vocab: int = 32000
    experts: int = 0
    expert_intermediate: int = 1024
    top_k: int = 2
    moe_every: int = 1
    tied_embeddings: bool = True

@dataclass(frozen=True)
class Parallel:
    world_size: int = 8
    fsdp: int = 8
    tp: int = 1
    ep: int = 1
    efsdp: int = 1
    cp: int = 1
    cp_strategy: str = "ulysses"
    implementation: str = "native"
    forward_prefetch: int = 0
    backward_prefetch: int = 0
    reshard_after_forward: bool = True
    group_granularity: str = "layer"
    # custom: groups in a layer share a hook; communication context by group index
    custom_shared_layer_hook: bool = True
    dispatcher: str = "eager"
    expert_imbalance: float = 1.0

@dataclass(frozen=True)
class Training:
    batch: int = 1
    seq: int = 2048
    storage_dtype: str = "bf16"
    compute_dtype: str = "bf16"
    reduce_dtype: str = "fp32"
    grad_dtype: str = "bf16"
    optimizer_dtype: str = "fp32"
    master_weight: bool = False
    optimizer_states: int = 2
    accumulation_steps: int = 1
    sync_each_microstep: bool = True
    steady_state: bool = True

@dataclass(frozen=True)
class Memory:
    recompute: bool = False
    chunk_batch: int = 0
    chunk_loss: int = 0
    swap_activation: bool = False
    swap_optimizer: bool = False
    cpu_offload: bool = False
    optimizer_batch_bytes: int = 256 * 1024**2
    swap_prefetch: int = 1
    swap_optimizer_prefetch: bool = True
    attention: str = "flash"
    logits_dtype: str = "fp32"
    quantization: str = "none"
    low_precision_ag: bool = False
    quant_block: int = 32
    scale_bytes: int = 1
    quant_cache: bool = False

@dataclass(frozen=True)
class Hardware:
    capacity_gib: float = 64
    allocation_alignment: int = 512
    reserve_overhead: float = 0.1
    runtime_gib: float = 0.5
    workspace_bytes: int = 0
    collective_workspace_bytes: int = 0

@dataclass(frozen=True)
class Config:
    model: Model = Model()
    parallel: Parallel = Parallel()
    training: Training = Training()
    memory: Memory = Memory()
    hardware: Hardware = Hardware()

    def validate(self):
        m,p,t,o,h = self.model,self.parallel,self.training,self.memory,self.hardware
        def need(ok,msg):
            if not ok: raise ValueError(msg)
        need(all(type(v) is int and v>0 for v in [m.layers,m.hidden,m.heads,m.kv_heads,m.intermediate,m.vocab,m.expert_intermediate,m.moe_every,p.world_size,p.fsdp,p.tp,p.ep,p.efsdp,p.cp,t.batch,t.seq,t.accumulation_steps,o.quant_block,o.scale_bytes,o.optimizer_batch_bytes,h.allocation_alignment]),"positive integer dimensions required")
        need(m.hidden%m.heads==0 and m.heads%m.kv_heads==0,"invalid attention heads")
        need(m.heads%p.tp==0 and m.kv_heads%p.tp==0 and m.intermediate%p.tp==0,"TP must evenly divide heads, KV heads and intermediate")
        need(t.seq%p.cp==0,"CP must divide sequence")
        need(p.world_size%(p.fsdp*p.tp)==0 and p.world_size%(p.ep*p.efsdp)==0 and p.world_size%(p.cp*p.tp)==0,"independent meshes must divide world_size")
        need(type(m.experts) is int and m.experts>=0 and (m.experts==0 or (m.experts%p.ep==0 and 1<=m.top_k<=m.experts)), "invalid expert count/top_k")
        need(m.experts>0 or (p.ep==1 and p.efsdp==1),"EP/EFSDP require experts")
        need(p.implementation in ("native","custom") and p.group_granularity in ("layer","submodule"),"invalid FSDP scheduler or granularity")
        need(p.cp_strategy in ("ulysses","kv_allgather"),"KCP and other CP paths not implemented")
        need(p.cp_strategy!="ulysses" or (m.heads//p.tp)%p.cp==0 and (m.kv_heads//p.tp)%p.cp==0,"Ulysses CP must divide local Q/KV heads")
        need(p.dispatcher in ("eager","fused","mc2","domino","mx"),"unknown dispatcher")
        need(1<=p.expert_imbalance<=p.ep,"expert imbalance must be between 1 and EP")
        need(all(x in DTYPE for x in [t.storage_dtype,t.compute_dtype,t.reduce_dtype,t.grad_dtype,t.optimizer_dtype,o.logits_dtype]),"unsupported dtype")
        need(all(type(x) is int and x>=0 for x in [p.forward_prefetch,p.backward_prefetch,o.chunk_batch,o.chunk_loss,o.swap_prefetch,t.optimizer_states]),"nonnegative integer knobs required")
        need(o.quantization in ("none","mxfp8","w8a16"),"unsupported quantization")
        need(not o.low_precision_ag or o.quantization=="mxfp8","low precision AG requires MXFP8")
        need(o.attention in ("flash","eager"),"unknown attention")
        need(h.capacity_gib>0 and h.reserve_overhead>=0 and h.runtime_gib>=0 and h.workspace_bytes>=0 and h.collective_workspace_bytes>=0,"invalid hardware budget")
        need(type(p.reshard_after_forward) is bool,"integer reshard_after_forward is not implemented")
        return self

def load_config(path):
    path=Path(path)
    if path.suffix in (".yaml",".yml"):
        try: import yaml
        except ImportError as e: raise ValueError("YAML requires pip install PyYAML; JSON works without dependencies") from e
        obj=yaml.safe_load(path.read_text())
    else: obj=json.loads(path.read_text())
    classes={"model":Model,"parallel":Parallel,"training":Training,"memory":Memory,"hardware":Hardware}
    if not isinstance(obj,dict) or set(obj)-classes.keys(): raise ValueError("unknown config section")
    return Config(**{k: cls(**obj.get(k,{})) for k,cls in classes.items()}).validate()
