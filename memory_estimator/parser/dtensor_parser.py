"""Resolve logical DTensor-style placements without a Torch runtime."""

from dataclasses import dataclass
from math import ceil, prod

from ..config import Config
from ..parallel.efsdp import expert_shard
from ..parallel.ep import local_experts
from ..parallel.fsdp import Mesh, dense_shard, shard_size
from ..parallel.tp import shard_tensor
from .module_graph import Param, inventory


@dataclass(frozen=True)
class Layout:
    param: Param
    pre_fsdp_shape: tuple[int, ...]
    local_shape: tuple[int, ...]
    padded_elements: int
    degree: int
    replica_degree: int

    @property
    def full(self):
        return prod(self.pre_fsdp_shape)

    @property
    def local(self):
        return prod(self.local_shape)


def layout(c: Config, param: Param, rank: int) -> Layout:
    """Resolve TP or EP placements, followed by FSDP or EFSDP sharding."""
    mesh = Mesh.from_config(c)
    coordinates = mesh.coords(rank)
    shape = list(param.shape)
    if param.kind == "expert" and not c.parallel.expert_uses_dense_fsdp:
        shape[0] = local_experts(shape[0], mesh.ep, coordinates["ep"])
        degree, position, axis, replica = expert_shard(mesh, coordinates, shape, c.memory.low_precision_ag)
    else:
        shard_tensor(shape, param.tp_axis, mesh.tp, coordinates["tp"])
        degree, position, axis, replica = dense_shard(mesh, coordinates)
    local = shape.copy()
    local[axis] = shard_size(shape[axis], degree, position)
    padded = ceil(shape[axis] / degree) * degree * prod(size for dim, size in enumerate(shape) if dim != axis)
    return Layout(param, tuple(shape), tuple(local), padded, degree, replica)


def group_layouts(c, rank):
    groups = {}
    for param in inventory(c):
        groups.setdefault(param.group, []).append(layout(c, param, rank))
    return groups
