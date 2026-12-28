"""Candidate enumeration and selection, independent of the estimator and training backend."""

from itertools import islice, product
from math import isfinite


def bounded_grid(grid, *, max_candidates=32):
    """Expand a finite grid in field order and return (candidates, truncated)."""
    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer")
    if any(not isinstance(values, (list, tuple)) or not values for values in grid.values()):
        raise ValueError("each search dimension needs a nonempty list or tuple")
    rows = [dict(zip(grid, values)) for values in islice(product(*grid.values()), max_candidates + 1)]
    return rows[:max_candidates], len(rows) > max_candidates


def pareto_front(candidates):
    """Minimize device peak and maximize throughput for the same workload.

    The caller must check parallel constraints, cache capacity and HBM margin
    before setting feasible=True. Unknown peaks or rates cannot be ranked.
    """
    eligible = []
    for row in candidates:
        peak, rate = row.get("peak_device_bytes"), row.get("tokens_per_second")
        if row.get("feasible") is not True or peak is None or rate is None:
            continue
        if type(peak) is not int or peak < 0 or type(rate) not in (int, float) or not isfinite(rate) or rate <= 0:
            raise ValueError("expected nonnegative peak bytes and finite positive throughput")
        eligible.append(row)
    eligible.sort(key=lambda row: (row["peak_device_bytes"], -row["tokens_per_second"]))
    frontier = []
    for row in eligible:
        rate = row["tokens_per_second"]
        if not frontier or rate > frontier[-1]["tokens_per_second"]:
            frontier.append(row)
        elif (
            rate == frontier[-1]["tokens_per_second"] and row["peak_device_bytes"] == frontier[-1]["peak_device_bytes"]
        ):
            # Distinct parallel layouts can attain the same point.
            frontier.append(row)
    return frontier
