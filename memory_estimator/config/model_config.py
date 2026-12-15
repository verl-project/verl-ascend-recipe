from dataclasses import dataclass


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
