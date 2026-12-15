"""Per-rank tensor layouts and persistent training state."""

from dataclasses import dataclass, field
from math import prod

DTYPE_BYTES = {
    "bool": 1,
    "int8": 1,
    "uint8": 1,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "float16": 2,
    "bfloat16": 2,
    "int16": 2,
    "float32": 4,
    "int32": 4,
    "float64": 8,
    "int64": 8,
}


def dtype_bytes(dtype: str) -> int:
    """Return bytes per element for a supported unpacked dtype."""
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"unsupported dtype: {dtype}")
    return DTYPE_BYTES[dtype]


@dataclass(frozen=True)
class DeviceMesh:
    """Row-major view of the same ranks, with unsharded axes replicated."""

    axes: dict[str, int]

    def __post_init__(self):
        if not self.axes or any(type(size) is not int or size < 1 for size in self.axes.values()):
            raise ValueError("mesh axes must have positive integer sizes")

    @property
    def world_size(self) -> int:
        return prod(self.axes.values())

    def coordinate(self, rank: int) -> dict[str, int]:
        """Map a global rank to coordinates in this mesh."""
        if not 0 <= rank < self.world_size:
            raise ValueError(f"rank {rank} outside mesh of size {self.world_size}")
        coordinates = {}
        for axis, size in reversed(self.axes.items()):
            rank, coordinates[axis] = divmod(rank, size)
        return coordinates


@dataclass(frozen=True)
class TensorLayout:
    """A global tensor shape and ordered mesh-axis to tensor-dimension shards."""

    shape: tuple[int, ...]
    shards: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        if any(type(size) is not int or size < 0 for size in self.shape):
            raise ValueError("tensor dimensions must be nonnegative integers")

    def local_shape(
        self, mesh: DeviceMesh, rank: int, *, skip_axis: str | None = None, pad_axis: str | None = None
    ) -> tuple[int, ...]:
        """Apply ceil-sized chunks, optionally storing a full chunk on one axis."""
        coordinate = mesh.coordinate(rank)
        shape = list(self.shape)
        for axis, dim in self.shards.items():
            if axis not in coordinate or type(dim) is not int or not 0 <= dim < len(shape):
                raise ValueError(f"invalid placement {axis} -> {dim} for shape {self.shape}")
            if axis == skip_axis:
                continue
            size = mesh.axes[axis]
            chunk = (shape[dim] + size - 1) // size
            shape[dim] = chunk if axis == pad_axis else max(0, min(chunk, shape[dim] - coordinate[axis] * chunk))
        return tuple(shape)


@dataclass(frozen=True)
class Parameter:
    """One unique parameter storage, with explicit gradient and optimizer dtypes."""

    name: str
    mesh: str
    layout: TensorLayout
    dtype: str
    grad_dtype: str | None = None
    optimizer_states: dict[str, str] = field(default_factory=dict)
    pad_axis: str | None = None
    aliases: tuple[str, ...] = ()
    tier: str = "hbm"
    optimizer_tier: str = "hbm"

    def __post_init__(self):
        for dtype in (self.dtype, *self.optimizer_states.values()):
            dtype_bytes(dtype)
        if self.grad_dtype is not None:
            dtype_bytes(self.grad_dtype)
        if self.grad_dtype is None and self.optimizer_states:
            raise ValueError(f"{self.name}: optimizer state requires a trainable parameter")
        if self.pad_axis is not None and next(reversed(self.layout.shards), None) != self.pad_axis:
            raise ValueError(f"{self.name}: pad_axis must be the final shard placement")
