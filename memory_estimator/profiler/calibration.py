from ..config import GIB


def compare_measurement(result, *, allocated_bytes, reserved_bytes=None, device_bytes=None):
    """Compare measured peaks, without silently fitting across workloads."""
    peak = result["worst_rank"]
    predicted = {
        "allocated": peak["peak_allocated_bytes"],
        "reserved": peak["peak_reserved_estimate_bytes"],
        "device": peak["peak_device_estimate_bytes"],
    }
    measured = {"allocated": allocated_bytes, "reserved": reserved_bytes, "device": device_bytes}
    out = {}
    for k, m in measured.items():
        if m is None:
            continue
        if m <= 0:
            raise ValueError("measured peak must be positive")
        p = predicted[k]
        out[k] = {"estimated_gib": p / GIB, "measured_gib": m / GIB, "signed_error_percent": 100 * (p - m) / m}
    return out
