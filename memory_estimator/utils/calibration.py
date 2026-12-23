from collections import defaultdict
from math import ceil
from statistics import median

from ..core.config import GIB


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


def _stage_allocated(result, sample):
    stage_key = f"{sample['step']}:{sample['name']}"
    devices = result["stage_device_peaks"].get(stage_key, {})
    device = sample["device"]
    return devices.get(device, devices.get(str(device)))


def fit_rl_calibration(result, measurements):
    """Fit robust stage-family factors using paired rank/stage allocations."""
    ratios = defaultdict(list)
    reserve = defaultdict(list)
    skipped = []
    for sample in measurements:
        predicted = _stage_allocated(result, sample)
        measured = sample["allocated_bytes"]
        if type(measured) is not int or measured <= 0:
            raise ValueError("measured allocated_bytes must be a positive integer")
        if not predicted:
            skipped.append({key: sample[key] for key in ("step", "name", "device")})
            continue
        name = sample["name"]
        ratios[name].append(measured / predicted)
        reserved = sample.get("reserved_bytes")
        if reserved is not None:
            if type(reserved) is not int or reserved < measured:
                raise ValueError("reserved peak must be an integer >= allocated peak")
            reserve[name].append(reserved / measured)
    if not ratios:
        raise ValueError("no measurements matched modeled stage/device peaks")
    return {
        "stages": {
            name: {
                "allocation_factor": median(values),
                "reserve_factor": median(reserve[name]) if reserve[name] else None,
                "samples": len(values),
            }
            for name, values in ratios.items()
        },
        "unmatched": skipped,
    }


def apply_rl_calibration(result, calibration):
    """Apply stage factors and report coverage without changing raw estimates."""
    stage_results = {}
    config = result["config"]["cluster"]
    capacity = int(config["capacity_gib"] * GIB)
    original_reserve = 1 + config["reserve_overhead"]
    for stage in result["stages"]:
        key = f"{stage['step']}:{stage['name']}"
        factor = calibration["stages"].get(stage["name"])
        for device, raw in result["stage_device_peaks"].get(key, {}).items():
            allocated = ceil(raw * factor["allocation_factor"]) if factor else raw
            overhead = factor["reserve_factor"] if factor else None
            stage_results.setdefault(key, {})[device] = {
                "allocated_bytes": allocated,
                "reserved_estimate_bytes": ceil(allocated * (overhead if overhead is not None else original_reserve)),
                "calibrated": factor is not None,
            }
    peak = max(
        (device["reserved_estimate_bytes"] for devices in stage_results.values() for device in devices.values()),
        default=0,
    )
    return {"peak_reserved_estimate_bytes": peak, "fits_capacity": peak <= capacity, "stages": stage_results}


def validate_rl_calibration(calibrated, measurements):
    """Report signed peak error on independent observations."""
    observations = []
    errors = defaultdict(list)
    unmatched = 0
    for sample in measurements:
        devices = calibrated["stages"].get(f"{sample['step']}:{sample['name']}", {})
        device = sample["device"]
        predicted = devices.get(device, devices.get(str(device)))
        if not predicted:
            unmatched += 1
            continue
        row = {key: sample[key] for key in ("step", "name", "device")}
        for kind, field in (("allocated", "allocated_bytes"), ("reserved", "reserved_estimate_bytes")):
            measured = sample.get(f"{kind}_bytes")
            if measured is None:
                continue
            if type(measured) is not int or measured <= 0:
                raise ValueError(f"{kind} peak must be positive")
            error = 100 * (predicted[field] - measured) / measured
            row[f"{kind}_signed_error_percent"] = error
            errors[kind].append(abs(error))
        observations.append(row)
    return {
        "observations": observations,
        "unmatched": unmatched,
        "max_absolute_error_percent": {kind: max(values) for kind, values in errors.items()},
    }
