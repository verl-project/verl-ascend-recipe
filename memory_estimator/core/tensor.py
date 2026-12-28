"""Local tensor shapes for contiguous, ceil-sized shards."""

from .parallel.fsdp import shard_size
from .validation import positive, require


def shard_shape(shape, degree, rank, axis=0) -> tuple[int, ...]:
    """Shard a single parameter before summing a wrap group, keeping empty ranks."""
    positive(degree=degree)
    require(type(rank) is int and 0 <= rank < degree, "rank outside shard group")
    require(type(axis) is int and 0 <= axis < len(shape), "invalid shard axis")
    require(all(type(n) is int and n >= 0 for n in shape), "invalid tensor shape")
    local = list(shape)
    local[axis] = shard_size(local[axis], degree, rank)
    return tuple(local)
