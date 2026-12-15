"""Tensor-parallel parameter and collective memory estimates."""

from .fsdp import shard_size


def shard_tensor(shape, axis, degree, rank):
    """Apply a tensor-parallel partition when the parameter declares an axis."""
    if axis is not None:
        shape[axis] = shard_size(shape[axis], degree, rank)


def buffer_bytes(tokens, hidden, width, degree):
    """Size the candidate TP communication buffer."""
    return tokens * hidden * width if degree > 1 else 0
