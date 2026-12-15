from dataclasses import dataclass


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
    sequence_segments: tuple[int, ...] = ()  # CP-aligned members of a flattened variable-length batch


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
