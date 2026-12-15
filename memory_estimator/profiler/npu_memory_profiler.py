"""Capture peak memory counters through a caller-supplied NPU backend."""

from .snapshot_parser import parse_snapshot


def measure_peak(backend, workload, *, device=None):
    """Synchronize, reset peak statistics, run workload, and return its result and counters.

    The caller supplies the initialized accelerator memory API. The window uses
    process-level counters on the selected device and assumes no competing reset.
    """
    backend.synchronize(device)
    backend.reset_peak_memory_stats(device)
    result = workload()
    backend.synchronize(device)
    snapshot = {"allocated_bytes": backend.max_memory_allocated(device)}
    read_reserved = getattr(backend, "max_memory_reserved", None)
    if read_reserved is not None:
        snapshot["reserved_bytes"] = read_reserved(device)
    return result, parse_snapshot(snapshot)
