from dataclasses import dataclass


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
    expert_uses_dense_fsdp: bool = False
