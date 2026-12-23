"""Enumerate validated native configuration candidates and update ranking from observations."""

from copy import deepcopy
from itertools import islice, product
from statistics import median

from ...rl.estimator import RLMemoryEstimator
from ...rollout.requests import requests
from .config import adapt_config
from .execution import diagnose
from .performance import timed_config

# These fields preserve the configured objective and data volume. Precision and
# controller switches require explicit opt-in via separate deployment profiles.
PATHS = {
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu",
    "actor_rollout_ref.actor.ppo_mini_batch_size",
    "actor_rollout_ref.actor.use_dynamic_bsz",
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu",
    "actor_rollout_ref.actor.ulysses_sequence_parallel_size",
    "actor_rollout_ref.actor.fsdp_config.fsdp_size",
    "actor_rollout_ref.actor.fsdp_config.param_offload",
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload",
    "actor_rollout_ref.actor.fsdp_config.forward_prefetch",
    "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.expert_parallel_size",
    "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.expert_fully_shard_parallel_size",
    "actor_rollout_ref.model.enable_gradient_checkpointing",
    "actor_rollout_ref.rollout.tensor_model_parallel_size",
    "actor_rollout_ref.rollout.pipeline_model_parallel_size",
    "actor_rollout_ref.rollout.expert_parallel_size",
    "actor_rollout_ref.rollout.max_num_batched_tokens",
    "actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes",
}


def fit_residuals(samples, profile):
    """Fit robust signed stage corrections within one exact deployment fingerprint."""
    errors = {}
    for sample in samples:
        if sample["profile"] != profile:
            continue
        for metric in ("allocated_bytes", "duration_us"):
            measured = sample.get(f"measured_{metric}")
            predicted = sample.get(f"predicted_{metric}")
            if measured is None or predicted is None:
                continue
            if measured <= 0 or predicted <= 0:
                raise ValueError(f"{metric} must be positive")
            errors.setdefault(sample["stage"], {}).setdefault(metric, []).append(measured - predicted)
    return {
        stage: {key: {"delta": median(values), "samples": len(values)} for key, values in metrics.items()}
        for stage, metrics in errors.items()
    }


def _set(config, path, value):
    sections = path.split(".")
    for section in sections[:-1]:
        config = config.setdefault(section, {})
    config[sections[-1]] = value


def search_native(config, deployment, search):
    """Run a bounded grid over explicit workload-preserving native knobs."""
    grid = search["grid"]
    unknown = grid.keys() - PATHS
    if unknown:
        raise ValueError(f"unverified search knobs: {sorted(unknown)}")
    if any(not isinstance(values, list) or not values for values in grid.values()):
        raise ValueError("each search dimension must contain at least one value")
    limit = search.get("max_candidates", 32)
    if type(limit) is not int or limit < 1:
        raise ValueError("max_candidates must be a positive integer")
    rates = deployment.get("performance_rates")
    seconds_per_tick = search.get("seconds_per_tick", rates["us_per_tick"] / 1e6 if rates else None)
    profile = deployment.get("calibration_profile")
    residuals = fit_residuals(search.get("residual_samples", ()), profile) if profile is not None else {}
    if seconds_per_tick is not None and not 0 < seconds_per_tick < float("inf"):
        raise ValueError("seconds_per_tick must be finite and positive")
    candidates = []
    rejected = []
    combinations = list(islice(product(*grid.values()), limit + 1))
    for values in combinations[:limit]:
        overrides = dict(zip(grid, values))
        variant = deepcopy(config)
        for key, value in overrides.items():
            _set(variant, key, value)
        try:
            cfg, _ = adapt_config(variant, deployment)
            cfg = timed_config(cfg, rates)
            prediction = RLMemoryEstimator(cfg).estimate(include_timeline=False)
        except (ValueError, KeyError) as error:
            rejected.append({"overrides": overrides, "reason": str(error)})
            continue
        end = max(stage["end"] for stage in prediction["stages"])
        # Compute corrections per stage and rank. Preserve the modeled peak as a conservative floor.
        residual_peak = max(
            (
                value + residuals.get(stage["name"], {}).get("allocated_bytes", {}).get("delta", 0)
                for stage in prediction["stages"]
                for value in prediction["stage_device_peaks"].get(f"{stage['step']}:{stage['name']}", {}).values()
            ),
            default=0,
        )
        peak = max(prediction["peak_device_estimate_bytes"], int(residual_peak * (1 + cfg.cluster.reserve_overhead)))
        effective = sum(sample.generated for sample in requests(cfg.workload)) * cfg.workload.steps
        candidates.append(
            {
                "overrides": overrides,
                "feasible": prediction["feasible_candidate"] and peak <= cfg.cluster.capacity_gib * 2**30,
                "peak_device_bytes": peak,
                "wall_ticks": end,
                "estimated_tokens_per_second": effective / (end * seconds_per_tick) if seconds_per_tick else None,
                "diagnosis": diagnose(prediction),
            }
        )
    eligible = [row for row in candidates if row["feasible"]]
    eligible.sort(key=lambda row: (-(row["estimated_tokens_per_second"] or 0), row["peak_device_bytes"]))
    frontier = []
    peak = float("inf")
    for row in eligible:
        if row["peak_device_bytes"] < peak:
            frontier.append(row)
            peak = row["peak_device_bytes"]
    return {
        "best": next(iter(frontier), None),
        "pareto": frontier,
        "candidates": candidates,
        "rejected": rejected,
        "truncated": len(combinations) > limit,
        "confidence": "UNVERIFIED",
        "residuals": residuals,
        "timing": "scaled_stage_ticks" if seconds_per_tick else "no_throughput_ranking",
    }
