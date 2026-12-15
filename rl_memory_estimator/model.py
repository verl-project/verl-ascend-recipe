"""Parse explicit model metadata and build the per-rank storage ledger."""

from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING

from .layout import DeviceMesh, Parameter, TensorLayout, dtype_bytes
from .timeline import Allocation

if TYPE_CHECKING:
    from torch.nn import Module


def describe_module(module: "Module", mesh: str) -> list[dict]:
    """Describe an unsharded PyTorch module, including meta tensors and tied parameters."""
    records = {}
    for name, parameter in module.named_parameters(remove_duplicate=False):
        if hasattr(parameter, "device_mesh"):
            raise ValueError(f"{name}: describe the module before applying distributed layouts")
        if id(parameter) in records:
            records[id(parameter)]["aliases"].append(name)
            continue
        dtype = str(parameter.dtype).removeprefix("torch.")
        records[id(parameter)] = {
            "name": name,
            "mesh": mesh,
            "shape": list(parameter.shape),
            "dtype": dtype,
            "grad_dtype": dtype if parameter.requires_grad else None,
            "aliases": [],
        }
    return list(records.values())


@dataclass(frozen=True)
class Model:
    """A tensor manifest with independent mesh views over one world."""

    meshes: dict[str, DeviceMesh]
    parameters: tuple[Parameter, ...]

    @classmethod
    def from_manifest(cls, manifest: dict) -> "Model":
        """Parse tensor metadata without importing or instantiating the model."""
        meshes = {name: DeviceMesh(axes) for name, axes in manifest["meshes"].items()}
        if len({mesh.world_size for mesh in meshes.values()}) != 1:
            raise ValueError("all meshes must cover the same nonempty world")
        seen = set()
        parameters = []
        for record in manifest["parameters"]:
            fields = record.copy()
            layout = TensorLayout(tuple(fields.pop("shape")), fields.pop("shards", {}))
            parameter = Parameter(layout=layout, **fields)
            for name in (parameter.name, *parameter.aliases):
                if not name or name in seen:
                    raise ValueError(f"empty or duplicate parameter name: {name!r}")
                seen.add(name)
            if parameter.mesh not in meshes:
                raise ValueError(f"{parameter.name}: unknown mesh {parameter.mesh}")
            layout.local_shape(meshes[parameter.mesh], 0)
            parameters.append(parameter)
        return cls(meshes, tuple(parameters))

    def local_numel(self, parameter: Parameter, rank: int) -> int:
        """Return the number of elements in the stored local shard."""
        return prod(parameter.layout.local_shape(self.meshes[parameter.mesh], rank, pad_axis=parameter.pad_axis))

    def allocations(self, rank: int) -> tuple[list[Allocation], dict[str, Allocation]]:
        """Return current weights/initialized state and the possible steady-state gradients."""
        next(iter(self.meshes.values())).coordinate(rank)
        persistent = []
        gradients = {}
        for index, parameter in enumerate(self.parameters):
            numel = self.local_numel(parameter, rank)
            prefix = f"tensor/{index}"
            persistent.append(
                Allocation(f"{prefix}/weight", numel * dtype_bytes(parameter.dtype), "parameter", parameter.tier)
            )
            for state, dtype in parameter.optimizer_states.items():
                persistent.append(
                    Allocation(
                        f"{prefix}/optimizer/{state}", numel * dtype_bytes(dtype), "optimizer", parameter.optimizer_tier
                    )
                )
            if parameter.grad_dtype is not None:
                gradients[parameter.name] = Allocation(
                    f"{prefix}/grad", numel * dtype_bytes(parameter.grad_dtype), "gradient", parameter.tier
                )
        return persistent, gradients
