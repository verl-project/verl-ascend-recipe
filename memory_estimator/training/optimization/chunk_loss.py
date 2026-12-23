"""Chunked language-model head memory."""

from ...core.config import DTYPE
from ...core.parallel.cp import local_tokens


def logits_bytes(config):
    """Return the bytes occupied by the largest logits chunk."""
    tokens = local_tokens(config.training.batch, config.training.seq, config.parallel.cp)
    outputs = config.model.vocab if config.model.output_head == "lm" else 1
    return min(tokens, config.memory.chunk_loss or tokens) * outputs * DTYPE[config.memory.logits_dtype]
