"""Turn measured service rates into a timing prior for the RL workflow."""

from dataclasses import replace
from math import isfinite

from ...core.config import DTYPE
from ...rollout.estimator import role_shapes
from ...rollout.requests import requests


def timed_config(config, rates):
    """Use per-rank/replica measured rates and retain explicit stage overrides."""
    if not rates:
        return config
    required = (
        "us_per_tick",
        "actor_tokens_per_second_per_rank",
        "prefill_tokens_per_second_per_replica",
        "decode_tokens_per_second_per_replica",
        "weight_transfer_bytes_per_second_per_rank",
    )
    for key in required:
        value = rates.get(key)
        if type(value) not in (int, float) or not isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
    samples = requests(config.workload)
    r = config.rollout
    replicas = len(r.devices) // (r.tp * r.pp)
    scale = 1e6 / rates["us_per_tick"]
    rollout = max(
        sum(sample.length - sample.generated for sample in samples[replica::replicas])
        / rates["prefill_tokens_per_second_per_replica"]
        + sum(sample.generated for sample in samples[replica::replicas]) / rates["decode_tokens_per_second_per_replica"]
        for replica in range(replicas)
    )
    tokens = sum(sample.length for sample in samples) * config.workload.update_epochs
    actor = tokens / (len(config.actor.devices) * rates["actor_tokens_per_second_per_rank"])
    max_rank_bytes = max(role_shapes(r, rank)[2] for rank in range(r.tp * r.pp)) * DTYPE[r.dtype]
    # The per-rank rate must be measured end-to-end including export and load.
    sync = max_rank_bytes / rates["weight_transfer_bytes_per_second_per_rank"]
    duration = {
        "rollout": rollout * scale,
        "validation_rollout": rollout * scale,
        "actor_update": actor * scale,
        "initial_weight_sync": sync * scale,
        "weight_sync": sync * scale,
        **config.workflow.stage_durations,
    }
    return replace(config, workflow=replace(config.workflow, stage_durations=duration)).validate()


def summarize_timing(memory, rates):
    scale = rates["us_per_tick"]
    elapsed = max(stage["end"] for stage in memory["stages"]) * scale
    by_stage = {}
    for stage in memory["stages"]:
        key = stage["name"]
        by_stage[key] = by_stage.get(key, 0) + (stage["end"] - stage["start"]) * scale
    return {
        "wall_us": elapsed,
        "stage_busy_us": by_stage,
        "confidence": "UNVERIFIED",
        "source": rates.get("source", "unspecified service rate provenance"),
    }
