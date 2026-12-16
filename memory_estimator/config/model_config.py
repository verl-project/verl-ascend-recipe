from dataclasses import dataclass


@dataclass(frozen=True)
class AttentionSpec:
    """Projection, kernel, and communication settings for one decoder layer."""

    kind: str = "gqa"  # mha/gqa/mqa/mla/swa/dsa/gdn/kda
    cp_strategy: str | None = None  # defaults to parallel.cp_strategy
    kernel: str | None = None  # flash/eager; recurrent uses chunk model
    heads: int = 0
    kv_heads: int = 0
    head_dim: int = 0
    qk_nope_dim: int = 128
    qk_rope_dim: int = 64
    v_head_dim: int = 128
    kv_lora_rank: int = 512
    q_lora_rank: int = 0
    kv_representation: str = "expanded"  # MLA/DSA only
    window: int = 0
    sparse_topk: int = 0
    index_heads: int = 1
    index_dim: int = 128
    index_materializes_scores: bool = False
    state_key_dim: int = 128
    state_value_dim: int = 128
    state_chunk: int = 64
    state_dtype: str = "fp32"
    state_summary_tensors: int = 2  # e.g. affine/transfer summaries; configurable hypothesis
    ring_buffers: int = 2
    hierarchical_ulysses: int = 1

    def dimensions(self, model):
        """Resolve query heads, KV heads, and baseline width against the model."""
        nh = self.heads or model.heads
        nk = self.kv_heads or (nh if self.kind == "mha" else 1 if self.kind == "mqa" else model.kv_heads)
        d = self.head_dim or model.head_dim or model.hidden // model.heads
        return nh, nk, d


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
    output_head: str = "lm"
    attention_layers: tuple[AttentionSpec | dict, ...] = ()
    head_dim: int = 0  # Infer from hidden size and query heads when omitted.
    qk_norm: bool = False
