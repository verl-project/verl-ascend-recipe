"""Search disaggregated actor/rollout splits under memory and service-rate constraints."""

from dataclasses import replace
from math import isfinite

from ..rollout.requests import requests
from .estimator import RLMemoryEstimator


def _resize(role, devices):
    p = role.config.parallel
    world = len(devices)
    if world % (p.tp * p.cp) or world % p.ep:
        raise ValueError("device split does not divide the actor-side TP/CP/EP mesh")
    fsdp = p.fsdp if world % (p.fsdp * p.tp) == 0 else world // p.tp
    efsdp = p.efsdp if world % (p.efsdp * p.ep) == 0 else world // p.ep
    parallel = replace(p, world_size=world, fsdp=fsdp, efsdp=efsdp)
    return replace(role, devices=devices, config=replace(role.config, parallel=parallel))


def search_splits(
    cfg,
    *,
    train_tokens_per_second_per_device,
    prefill_tokens_per_second_per_replica,
    decode_tokens_per_second_per_replica,
    seconds_per_tick,
    actor_counts=None,
):
    """Rank valid splits by throughput and return a memory/throughput Pareto frontier.

    Supplied rates are per worker or replica; fixed stages use seconds_per_tick.
    Only roles placed on the original actor pool follow the actor placement.
    Other roles stay fixed and their devices are excluded from the split.
    """
    if cfg.workflow.mode != "separate_async":
        raise ValueError("train/rollout split search requires separate_async")
    rates = (
        train_tokens_per_second_per_device,
        prefill_tokens_per_second_per_replica,
        decode_tokens_per_second_per_replica,
        seconds_per_tick,
    )
    if any(type(x) not in (int, float) or not isfinite(x) or x <= 0 for x in rates):
        raise ValueError("service rates and seconds_per_tick must be finite and positive")

    actor_set = set(cfg.actor.devices)
    other_roles = [cfg.reference, cfg.critic, cfg.reward, *(t.role for t in cfg.teachers)]
    fixed = {d for role in other_roles if role and set(role.devices) != actor_set for d in role.devices}
    pool = sorted((actor_set | set(cfg.rollout.devices)) - fixed)
    replica_size = cfg.rollout.tp * cfg.rollout.pp
    counts = actor_counts if actor_counts is not None else range(1, len(pool))
    samples = requests(cfg.workload)
    prefill_tokens = sum(sample.length - sample.generated for sample in samples)
    generated_tokens = sum(sample.generated for sample in samples)
    evaluated = []
    rejected = []
    for count in dict.fromkeys(counts):
        if type(count) is not int or not 1 <= count < len(pool) or (len(pool) - count) % replica_size:
            rejected.append({"actor_devices": count, "reason": "device split cannot host complete rollout replicas"})
            continue
        actor_devices, rollout_devices = tuple(pool[:count]), tuple(pool[count:])
        replicas = len(rollout_devices) // replica_size

        def mapped(role):
            return _resize(role, actor_devices) if role is not None and set(role.devices) == actor_set else role

        rollout_seconds = max(
            prefill_tokens / (replicas * prefill_tokens_per_second_per_replica)
            + generated_tokens / (replicas * decode_tokens_per_second_per_replica),
            seconds_per_tick,
        )
        actor_seconds = (
            sum(sample.length for sample in samples)
            * cfg.workload.update_epochs
            / (count * train_tokens_per_second_per_device)
        )
        times = {
            **cfg.workflow.stage_durations,
            "rollout": rollout_seconds / seconds_per_tick,
            "actor_update": actor_seconds / seconds_per_tick,
        }
        try:
            candidate = replace(
                cfg,
                actor=mapped(cfg.actor),
                rollout=replace(cfg.rollout, devices=rollout_devices),
                reference=mapped(cfg.reference),
                critic=mapped(cfg.critic),
                reward=mapped(cfg.reward),
                teachers=tuple(replace(t, role=mapped(t.role)) for t in cfg.teachers),
                workflow=replace(cfg.workflow, stage_durations=times),
            )
            result = RLMemoryEstimator(candidate).estimate(include_timeline=False)
        except ValueError as exc:
            rejected.append({"actor_devices": count, "reason": str(exc)})
            continue
        seconds = max(s["end"] for s in result["stages"]) * seconds_per_tick
        evaluated.append(
            {
                "actor_devices": list(actor_devices),
                "rollout_devices": list(rollout_devices),
                "rollout_replicas": replicas,
                "actor_fsdp": candidate.actor.config.parallel.fsdp,
                "feasible": result["feasible_candidate"],
                "peak_device_bytes": result["peak_device_estimate_bytes"],
                "samples_per_second": len(samples) * cfg.workload.steps / seconds,
                "generated_tokens_per_second": generated_tokens * cfg.workload.steps / seconds,
            }
        )
    evaluated.sort(key=lambda c: (-c["samples_per_second"], c["peak_device_bytes"]))
    frontier = []
    best_peak = float("inf")
    for item in evaluated:
        if item["feasible"] and item["peak_device_bytes"] < best_peak:
            frontier.append(item)
            best_peak = item["peak_device_bytes"]
    return {"best": next(iter(frontier), None), "pareto": frontier, "candidates": evaluated, "rejected": rejected}
