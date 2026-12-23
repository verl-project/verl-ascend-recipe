"""Small bounded strategy search. Estimates capacity, not throughput."""

from dataclasses import replace
from itertools import product

from ...core.config import GIB
from ...training.estimator import MemoryEstimator


def search_strategies(
    config, *, fsdp_values, tp_values, ep_values, efsdp_values, cp_values, prefetch_values=(0, 1), max_candidates=256
):
    results = []
    rejected = []
    tried = 0
    for f, t, e, ef, cp, prefetch in product(
        fsdp_values, tp_values, ep_values, efsdp_values, cp_values, prefetch_values
    ):
        if tried >= max_candidates:
            break
        tried += 1
        p = replace(
            config.parallel, fsdp=f, tp=t, ep=e, efsdp=ef, cp=cp, forward_prefetch=prefetch, backward_prefetch=prefetch
        )
        c = replace(config, parallel=p)
        knobs = {"fsdp": f, "tp": t, "ep": e, "efsdp": ef, "cp": cp, "prefetch": prefetch}
        try:
            c.validate()
            worst = MemoryEstimator(c).estimate(include_timeline=False)["worst_rank"]
        except ValueError as ex:
            rejected.append({"strategy": knobs, "reason": str(ex)})
            continue
        results.append(
            {
                "strategy": knobs,
                "peak_allocated_gib": worst["peak_allocated_bytes"] / GIB,
                "peak_device_estimate_gib": worst["peak_device_estimate_bytes"] / GIB,
                "worst_rank": worst["rank"],
                "fits": worst["fits_estimated_capacity"],
            }
        )
    results.sort(key=lambda x: (not x["fits"], x["peak_device_estimate_gib"]))
    return {
        "results": results,
        "rejected": rejected,
        "tried": tried,
        "ranking": "estimated capacity only; no throughput prediction",
    }
