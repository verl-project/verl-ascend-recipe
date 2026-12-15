"""Dense sharding and independent mesh coordinates."""

from dataclasses import dataclass
from math import ceil


def shard_size(n, degree, rank):
    # torch.chunk-like contiguous ceil tiles, including empty trailing ranks.
    tile = ceil(n / degree)
    return max(0, min(tile, n - rank * tile))


@dataclass(frozen=True)
class Mesh:
    world: int
    fsdp: int
    tp: int
    ep: int
    efsdp: int
    cp: int

    @classmethod
    def from_config(cls, c):
        p = c.parallel
        return cls(p.world_size, p.fsdp, p.tp, p.ep, p.efsdp, p.cp)

    def coords(self, r):
        if not 0 <= r < self.world:
            raise ValueError("rank outside world")
        return {
            "dp": r // (self.fsdp * self.tp),
            "fsdp": r // self.tp % self.fsdp,
            "tp": r % self.tp,
            "edp": r // (self.efsdp * self.ep),
            "efsdp": r // self.ep % self.efsdp,
            "ep": r % self.ep,
            "cp": r // self.tp % self.cp,
        }


def dense_shard(mesh, coordinates):
    """Return the dense shard degree, rank, tensor axis and replica degree."""
    return mesh.fsdp, coordinates["fsdp"], 0, mesh.world // (mesh.fsdp * mesh.tp)
