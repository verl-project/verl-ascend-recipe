"""Pair byte estimates with like-for-like measurements. Missing costs stay unknown."""

import json

from .profiler.snapshot_parser import COUNTERS, parse_snapshot


def _key(row):
    for field in ("rank", "step"):
        if type(row.get(field)) is not int or row[field] < 0:
            raise ValueError(f"{field} must be a nonnegative integer")
    if not row.get("layout") or not row.get("stage"):
        raise ValueError("stage and parallel layout are required")
    layout = json.dumps(row["layout"], sort_keys=True, allow_nan=False)
    return row.get("run_id"), row["step"], row["stage"], row["rank"], layout


def compare_peaks(estimates, measurements):
    """Compare explicit byte counters, never an unlabelled subtotal or a different rank's peak.

    Supply one estimate per (run_id, step, stage, rank, layout). Repeated observations
    remain separate. Positive deltas mean the estimate is low. A zero measurement
    admits a byte difference but no percentage.
    """
    index = {}
    for row in estimates:
        key = _key(row)
        if key in index:
            raise ValueError(f"ambiguous estimates for {key}")
        index[key] = row
    comparisons = []
    for row in measurements:
        sample = parse_snapshot(row)
        prediction = index.get(_key(sample), {})
        errors = {}
        for metric in COUNTERS:
            measured, estimated = sample.get(metric), prediction.get(metric)
            if measured is None or estimated is None:
                continue
            if type(estimated) is not int or estimated < 0:
                raise ValueError(f"{metric} estimate must be a nonnegative integer")
            delta = measured - estimated
            errors[metric] = {
                "estimated_bytes": estimated,
                "delta_bytes": delta,
                "signed_error_percent": 100 * delta / measured if measured else None,
            }
        comparisons.append({**sample, "errors": errors})
    return comparisons
