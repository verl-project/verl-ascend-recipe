"""Validate measured counters without losing rank, stage, layout or clock information."""

import json
from pathlib import Path

COUNTERS = ("allocated_bytes", "reserved_bytes", "device_bytes")


def parse_snapshot(snapshot):
    if not isinstance(snapshot, dict):
        raise TypeError("expected an object containing peak memory counters")
    if all(snapshot.get(k) is None for k in COUNTERS):
        raise ValueError("missing peak counters")
    for key in COUNTERS:
        value = snapshot.get(key)
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"{key} must be a nonnegative integer")
    allocated, reserved = snapshot.get("allocated_bytes"), snapshot.get("reserved_bytes")
    if allocated is not None and reserved is not None and reserved < allocated:
        raise ValueError("reserved peak cannot be lower than allocated peak")
    return dict(snapshot)


def load_snapshot(path):
    return parse_snapshot(json.loads(Path(path).read_text(encoding="utf-8-sig")))
