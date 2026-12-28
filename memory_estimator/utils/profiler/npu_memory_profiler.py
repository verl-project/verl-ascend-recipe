"""Measure one operation on a caller-owned, initialized accelerator backend."""

import json
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

from .snapshot_parser import COUNTERS, parse_snapshot

_active = set()
_lock = Lock()


@contextmanager
def _window(backend, device, context):
    # Other processes and callers outside this module must coordinate resets themselves.
    if set(COUNTERS).intersection(context):
        raise ValueError("measurement context cannot supply peak counters")
    key = (id(backend), device)
    with _lock:
        if any(b == key[0] and (device is None or d is None or device == d) for b, d in _active):
            raise RuntimeError("overlapping peak measurement on the same device")
        _active.add(key)
    try:
        backend.synchronize(device)
        backend.reset_peak_memory_stats(device)
        yield
        backend.synchronize(device)
        context["allocated_bytes"] = backend.max_memory_allocated(device)
        if hasattr(backend, "max_memory_reserved"):
            context["reserved_bytes"] = backend.max_memory_reserved(device)
        if device is not None:
            context["device"] = device
    finally:
        with _lock:
            _active.remove(key)


def measure_peak(backend, workload, *, device=None, **context):
    """Return the workload result and process allocator peaks with the supplied stage and rank metadata."""
    with _window(backend, device, context):
        result = workload()
    return result, parse_snapshot(context)


async def measure_peak_async(backend, workload, *, device=None, **context):
    """Keep the same exclusive counter window open until the awaited operation completes."""
    with _window(backend, device, context):
        result = await workload()
    return result, parse_snapshot(context)


def export_torchnpu_snapshot(memory, path):
    """Export an allocator history for offline alignment with worker traces."""
    snapshot = memory._snapshot()
    Path(path).write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
