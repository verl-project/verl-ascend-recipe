from dataclasses import dataclass


@dataclass(frozen=True)
class Storage:
    id: str
    bytes: int
    category: str
    module: str
    device: str = "HBM"
    source: str = ""
    stream: str = "compute"


@dataclass(frozen=True)
class Event:
    tick: float
    action: str
    storage: Storage
