"""Configuration types, cross-section validation, and file loading."""

import json
from dataclasses import dataclass, field
from pathlib import Path

from .hardware_config import Hardware
from .model_config import AttentionSpec, Model
from .parallel_config import Parallel
from .training_config import Memory, Training

__all__ = [
    "DTYPE",
    "GIB",
    "AttentionSpec",
    "Config",
    "Hardware",
    "Memory",
    "Model",
    "Parallel",
    "Training",
    "load_config",
]

DTYPE = {"fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "int32": 4, "int64": 8}
GIB = 1024**3


@dataclass(frozen=True)
class Config:
    model: Model = field(default_factory=Model)
    parallel: Parallel = field(default_factory=Parallel)
    training: Training = field(default_factory=Training)
    memory: Memory = field(default_factory=Memory)
    hardware: Hardware = field(default_factory=Hardware)

    def validate(self):
        m, p, t, o, h = self.model, self.parallel, self.training, self.memory, self.hardware

        def need(ok, msg):
            if not ok:
                raise ValueError(msg)

        need(
            all(
                type(v) is int and v > 0
                for v in [
                    m.layers,
                    m.hidden,
                    m.heads,
                    m.kv_heads,
                    m.intermediate,
                    m.vocab,
                    m.expert_intermediate,
                    m.moe_every,
                    p.world_size,
                    p.fsdp,
                    p.tp,
                    p.ep,
                    p.efsdp,
                    p.cp,
                    t.batch,
                    t.seq,
                    t.accumulation_steps,
                    o.quant_block,
                    o.scale_bytes,
                    o.optimizer_batch_bytes,
                    h.allocation_alignment,
                ]
            ),
            "positive integer dimensions required",
        )
        need(type(m.head_dim) is int and m.head_dim >= 0, "invalid model attention head dimension")
        need((m.head_dim or m.hidden % m.heads == 0) and m.heads % m.kv_heads == 0, "invalid attention heads")
        need(m.output_head in ("lm", "scalar"), "unknown output head")
        need(m.intermediate % p.tp == 0, "TP must evenly divide the intermediate size")
        need(t.seq % p.cp == 0, "CP must divide sequence")
        need(
            not t.sequence_segments
            or t.batch == 1
            and sum(t.sequence_segments) == t.seq
            and all(type(n) is int and n > 0 and n % p.cp == 0 for n in t.sequence_segments),
            "packed sequence segments must be positive, CP aligned and sum to seq with batch=1",
        )
        need(
            p.world_size % (p.fsdp * p.tp) == 0
            and p.world_size % (p.ep * p.efsdp) == 0
            and p.world_size % (p.cp * p.tp) == 0,
            "independent meshes must divide world_size",
        )
        need(
            type(m.experts) is int
            and m.experts >= 0
            and (m.experts == 0 or (m.experts % p.ep == 0 and 1 <= m.top_k <= m.experts)),
            "invalid expert count/top_k",
        )
        need(m.experts > 0 or (p.ep == 1 and p.efsdp == 1), "EP/EFSDP require experts")
        need(
            p.implementation in ("native", "custom") and p.group_granularity in ("layer", "submodule"),
            "invalid FSDP scheduler or granularity",
        )
        need(p.dispatcher in ("eager", "fused", "mc2", "domino", "mx"), "unknown dispatcher")
        need(1 <= p.expert_imbalance <= p.ep, "expert imbalance must be between 1 and EP")
        need(
            all(
                x in DTYPE
                for x in [
                    t.storage_dtype,
                    t.compute_dtype,
                    t.reduce_dtype,
                    t.grad_dtype,
                    t.optimizer_dtype,
                    o.logits_dtype,
                ]
            ),
            "unsupported dtype",
        )
        need(
            all(
                type(x) is int and x >= 0
                for x in [
                    p.forward_prefetch,
                    p.backward_prefetch,
                    o.chunk_batch,
                    o.chunk_loss,
                    o.swap_prefetch,
                    t.optimizer_states,
                ]
            ),
            "nonnegative integer knobs required",
        )
        need(o.quantization in ("none", "mxfp8", "w8a16"), "unsupported quantization")
        need(not o.low_precision_ag or o.quantization == "mxfp8", "low precision AG requires MXFP8")
        need(o.attention in ("flash", "eager"), "unknown attention")
        need(
            h.capacity_gib > 0
            and h.reserve_overhead >= 0
            and h.runtime_gib >= 0
            and h.workspace_bytes >= 0
            and h.collective_workspace_bytes >= 0,
            "invalid hardware budget",
        )
        need(type(p.reshard_after_forward) is bool, "integer reshard_after_forward is not implemented")
        from ..parallel.cp import validate_attention

        validate_attention(self)
        return self


def read_config_mapping(path):
    """Load an estimator JSON or optional YAML mapping."""
    path = Path(path)
    if path.suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as e:
            raise ValueError("YAML requires pip install PyYAML; JSON works without dependencies") from e
        obj = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    else:
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(obj, dict):
        raise TypeError(f"{path}: expected a configuration object")
    return obj


def config_from_mapping(obj):
    """Build estimator configuration types from a nested mapping."""
    classes = {"model": Model, "parallel": Parallel, "training": Training, "memory": Memory, "hardware": Hardware}
    if not isinstance(obj, dict) or set(obj) - classes.keys():
        raise ValueError("unknown config section")
    return Config(**{k: cls(**obj.get(k, {})) for k, cls in classes.items()})


def load_config(path):
    """Load and validate a training configuration."""
    return config_from_mapping(read_config_mapping(path)).validate()
