"""A flat Native FSDP2 schedule for one training step on one rank."""

from dataclasses import dataclass
from math import prod

from .layout import dtype_bytes
from .model import Model
from .timeline import Allocation, Event


@dataclass(frozen=True)
class Group:
    """One FSDP unit in forward order, with per-rank saved activation bytes."""

    name: str
    parameters: tuple[str, ...]
    shard_axis: str
    reshard_after_forward: bool = True
    param_dtype: str | None = None
    reduce_dtype: str | None = None
    activation_bytes: int = 0


@dataclass(frozen=True)
class Schedule:
    """Explicit forward/backward prefetch and gradient accumulation policy."""

    microbatches: int = 1
    forward_prefetch: int = 0
    backward_prefetch: int = 0
    sync_each_microbatch: bool = True

    def __post_init__(self):
        if (
            type(self.microbatches) is not int
            or self.microbatches < 1
            or any(type(depth) is not int or depth < 0 for depth in (self.forward_prefetch, self.backward_prefetch))
            or type(self.sync_each_microbatch) is not bool
        ):
            raise ValueError("invalid microbatch count, prefetch depth, or sync policy")


def native_events(
    model: Model, rank: int, groups: list[Group], schedule: Schedule, gradients: dict[str, Allocation]
) -> list[Event]:
    """Generate allocations for a flat forward/reverse-backward FSDP2 schedule."""
    parameters = {parameter.name: parameter for parameter in model.parameters}
    sizes = {}
    assigned = set()
    for group in groups:
        if not group.name or group.name in sizes or not group.parameters:
            raise ValueError(f"{group.name}: expected a unique named group with parameters")
        if type(group.reshard_after_forward) is not bool:
            raise ValueError(f"{group.name}: reshard_after_forward must be boolean")
        if type(group.activation_bytes) is not int or group.activation_bytes < 0:
            raise ValueError(f"{group.name}: activation_bytes must be a nonnegative integer")
        if group.param_dtype is not None:
            dtype_bytes(group.param_dtype)
        if group.reduce_dtype is not None:
            dtype_bytes(group.reduce_dtype)
        full_weights = gather = full_grads = scatter = scatter_output = 0
        group_mesh = None
        for name in group.parameters:
            if name in assigned or name not in parameters:
                raise ValueError(f"{group.name}: unknown or repeated parameter {name}")
            assigned.add(name)
            parameter = parameters[name]
            mesh = model.meshes[parameter.mesh]
            if group_mesh is not None and parameter.mesh != group_mesh:
                raise ValueError(f"{group.name}: all parameters must share the same mesh")
            group_mesh = parameter.mesh
            if (
                group.shard_axis not in mesh.axes
                or next(reversed(parameter.layout.shards), None) != group.shard_axis
                or parameter.tier != "hbm"
            ):
                raise ValueError(f"{name}: native groups require HBM parameters sharded last on {group.shard_axis}")
            shards = mesh.axes[group.shard_axis]
            full_shape = parameter.layout.local_shape(mesh, rank, skip_axis=group.shard_axis)
            padded_shape = parameter.layout.local_shape(mesh, rank, pad_axis=group.shard_axis)
            weight_width = dtype_bytes(group.param_dtype or parameter.dtype)
            if shards > 1:
                full_weights += prod(full_shape) * weight_width
                gather += prod(padded_shape) * shards * weight_width
            elif group.param_dtype is not None and group.param_dtype != parameter.dtype:
                full_weights += prod(full_shape) * weight_width
            if parameter.grad_dtype is not None:
                full_grads += prod(full_shape) * dtype_bytes(group.param_dtype or parameter.grad_dtype)
                if shards > 1:
                    reduce_width = dtype_bytes(group.reduce_dtype or group.param_dtype or parameter.grad_dtype)
                    scatter_output += prod(padded_shape) * reduce_width
                    scatter += prod(padded_shape) * shards * reduce_width
        sizes[group.name] = (full_weights, gather, full_grads, scatter, scatter_output)

    if gradients.keys() - assigned:
        missing = ", ".join(sorted(gradients.keys() - assigned))
        raise ValueError(f"trainable parameters outside native FSDP groups: {missing}")

    events = []
    resident = set()
    pending = set()
    accumulated = set()
    sharded_gradients = set()

    def allocate(allocation: Allocation, stream: str = "compute") -> None:
        if allocation.nbytes:
            events.append(Event(f"{len(events)}:alloc:{allocation.name}", stream, allocate=allocation))

    def release(name: str, stream: str = "compute") -> None:
        events.append(Event(f"{len(events)}:free:{name}", stream, release=name))

    def issue(group: Group) -> None:
        if group.name not in resident and group.name not in pending:
            gather = sizes[group.name][1]
            allocate(Allocation(f"{group.name}/ag", gather, "all_gather"), "all_gather")
            pending.add(group.name)

    def materialize(group: Group) -> None:
        if group.name in pending:
            weights, gather, *_ = sizes[group.name]
            allocate(Allocation(f"{group.name}/full_weight", weights, "unsharded_parameter"))
            if gather:
                release(f"{group.name}/ag")
            pending.remove(group.name)
            resident.add(group.name)

    def reshard(group: Group) -> None:
        if sizes[group.name][0]:
            release(f"{group.name}/full_weight")
        resident.remove(group.name)

    def prefetch(order: list[Group], index: int, depth: int) -> None:
        for target in order[index + 1 : index + 1 + depth]:
            issue(target)

    backward = list(reversed(groups))
    for microbatch in range(schedule.microbatches):
        sync = schedule.sync_each_microbatch or microbatch == schedule.microbatches - 1
        for index, group in enumerate(groups):
            issue(group)
            materialize(group)
            prefetch(groups, index, schedule.forward_prefetch)
            allocate(Allocation(f"{group.name}/activation", group.activation_bytes, "activation"))
            if group.reshard_after_forward:
                reshard(group)
        for index, group in enumerate(backward):
            issue(group)
            materialize(group)
            prefetch(backward, index, schedule.backward_prefetch)
            _, _, full_grads, scatter, scatter_output = sizes[group.name]
            retain_grad = not sync and group.name not in accumulated
            grad_kind = "accumulated_grad" if retain_grad else "full_grad"
            grad_name = f"{group.name}/{grad_kind}"
            allocate(Allocation(grad_name, full_grads, "unsharded_gradient"))
            if group.activation_bytes:
                release(f"{group.name}/activation")
            reshard(group)
            if full_grads and retain_grad:
                accumulated.add(group.name)
                continue
            if sync:
                allocate(Allocation(f"{group.name}/rs_input", scatter, "reduce_scatter"), "reduce_scatter")
            if full_grads:
                release(grad_name)
            if not sync:
                continue
            if group.name in accumulated:
                release(f"{group.name}/accumulated_grad")
                accumulated.remove(group.name)
            allocate(Allocation(f"{group.name}/rs_output", scatter_output, "reduce_scatter"), "reduce_scatter")
            for name in group.parameters:
                if name in gradients and name not in sharded_gradients:
                    allocate(gradients[name], "reduce_scatter")
                    sharded_gradients.add(name)
            if scatter_output:
                release(f"{group.name}/rs_output", "reduce_scatter")
            if scatter:
                release(f"{group.name}/rs_input", "reduce_scatter")
    return events
