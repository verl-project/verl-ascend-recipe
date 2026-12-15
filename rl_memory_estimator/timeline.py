"""Replay allocation and release events in observed or modeled completion order."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Allocation:
    """A unique physical allocation with a memory tier and reporting category."""

    name: str
    nbytes: int
    category: str
    tier: str = "hbm"

    def __post_init__(self):
        if type(self.nbytes) is not int or self.nbytes < 0 or self.tier not in ("hbm", "ddr"):
            raise ValueError(f"{self.name}: expected nonnegative integer bytes and tier hbm or ddr")


@dataclass(frozen=True)
class Event:
    """An atomic lifetime change with explicit cross-stream dependencies."""

    name: str
    stream: str = "compute"
    after: tuple[str, ...] = ()
    allocate: Allocation | None = None
    release: str | None = None


def replay(initial: list[Allocation], events: list[Event]) -> dict:
    """Return per-tier peaks and category breakdowns from a linearized event sequence."""
    live = {}
    totals = {"hbm": 0, "ddr": 0}
    categories = {"hbm": {}, "ddr": {}}
    completed = set()

    def update(allocation: Allocation, sign: int) -> None:
        totals[allocation.tier] += sign * allocation.nbytes
        breakdown = categories[allocation.tier]
        breakdown[allocation.category] = breakdown.get(allocation.category, 0) + sign * allocation.nbytes

    def allocate(allocation: Allocation) -> None:
        if allocation.name in live:
            raise ValueError(f"allocation already live: {allocation.name}")
        live[allocation.name] = allocation
        update(allocation, 1)

    def snapshot(tier: str, event: Event | None) -> dict:
        return {
            "bytes": totals[tier],
            "event": event.name if event else "initial",
            "stream": event.stream if event else None,
            "categories": {name: size for name, size in categories[tier].items() if size},
        }

    for allocation in initial:
        allocate(allocation)
    peaks = {tier: snapshot(tier, None) for tier in totals}
    for event in events:
        if event.name in completed or any(dependency not in completed for dependency in event.after):
            raise ValueError(f"{event.name}: duplicate event or unmet dependency")
        if event.allocate is not None and event.release is not None:
            raise ValueError(f"{event.name}: put allocation and release in separate events")
        if event.release is not None:
            if event.release not in live:
                raise ValueError(f"{event.name}: release of unknown allocation {event.release}")
            update(live.pop(event.release), -1)
        if event.allocate is not None:
            allocate(event.allocate)
        for tier, size in totals.items():
            if size > peaks[tier]["bytes"]:
                peaks[tier] = snapshot(tier, event)
        completed.add(event.name)
    return {"peaks": peaks, "final_bytes": totals}


def compare_bytes(estimated: int, observed: int, tolerance: float) -> dict:
    """Compare like-for-like byte counts against a fractional tolerance."""
    if type(observed) is not int or observed < 0 or not isfinite(tolerance) or tolerance < 0:
        raise ValueError("observation and tolerance must be nonnegative")
    absolute = abs(estimated - observed)
    return {
        "observed_bytes": observed,
        "absolute_error_bytes": absolute,
        "relative_error": absolute / observed if observed else (None if absolute else 0.0),
        "within_tolerance": absolute <= tolerance * observed,
    }
