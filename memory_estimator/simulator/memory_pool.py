"""Allocation alignment and configurable reserved-memory estimates."""

from math import ceil

from ..config import GIB


def aligned_bytes(size, alignment):
    """Round a storage request up to the configured allocator granularity."""
    return ceil(size / alignment) * alignment


def capacity_metrics(peak, hardware):
    """Return the analytic reserved and device peaks and capacity decision."""
    reserved = peak * (1 + hardware.reserve_overhead)
    device = ceil(reserved + hardware.runtime_gib * GIB)
    return {
        "peak_reserved_estimate_bytes": ceil(reserved),
        "peak_device_estimate_bytes": device,
        "fits_estimated_capacity": device <= hardware.capacity_gib * GIB,
    }
