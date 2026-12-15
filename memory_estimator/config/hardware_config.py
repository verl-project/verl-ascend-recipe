from dataclasses import dataclass


@dataclass(frozen=True)
class Hardware:
    capacity_gib: float = 64
    allocation_alignment: int = 512
    reserve_overhead: float = 0.1
    runtime_gib: float = 0.5
    workspace_bytes: int = 0
    collective_workspace_bytes: int = 0
