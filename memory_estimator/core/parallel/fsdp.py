"""FSDP shard sizes and parallel group dimensions."""

from dataclasses import dataclass


def shard_size(n, degree, rank):
    # torch.chunk-like contiguous ceil tiles, including empty trailing ranks.
    tile = (n + degree - 1) // degree
    return max(0, min(tile, n - rank * tile))


@dataclass(frozen=True)
class Mesh:
    world: int
    fsdp: int
    tp: int
    ep: int
    efsdp: int
    cp: int
