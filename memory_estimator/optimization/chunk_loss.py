"""Chunked language-model head memory."""

from ..config import DTYPE
from ..parallel.cp import local_tokens


def logits_bytes(config):
    """Return the bytes occupied by the largest logits chunk."""
    tokens = local_tokens(config.training.batch, config.training.seq, config.parallel.cp)
    return min(tokens, config.memory.chunk_loss or tokens) * config.model.vocab * DTYPE[config.memory.logits_dtype]
