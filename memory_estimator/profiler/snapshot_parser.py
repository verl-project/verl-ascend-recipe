"""Read the estimator's portable JSON measurement format."""

import json
from pathlib import Path


def parse_snapshot(snapshot):
    """Validate normalized peak counters exported for a single rank and window."""
    if not isinstance(snapshot, dict):
        raise TypeError("expected an object containing peak memory counters")
    counters = {}
    for key in ("allocated_bytes", "reserved_bytes", "device_bytes"):
        value = snapshot.get(key)
        if value is not None:
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
            counters[key] = value
    if "allocated_bytes" not in counters:
        raise ValueError("allocated_bytes is required")
    return counters


def load_snapshot(path):
    """Load a portable measurement file, without deserializing binary snapshots."""
    return parse_snapshot(json.loads(Path(path).read_text(encoding="utf-8-sig")))
