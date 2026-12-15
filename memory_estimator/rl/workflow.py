"""Global scheduling of RL stages in abstract ticks (not throughput simulation)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    name: str
    role: str
    step: int
    start: float
    end: float
    policy_version: int | None = None


def schedule(cfg):
    f, w = cfg.workflow, cfg.workload
    stages = []
    cursor = 0
    version = 0
    rollout_versions = {}
    rollout_ends = {}
    producer_available = 0
    next_to_generate = 0

    def add(name, role, step, start, duration, version=None):
        duration = f.stage_durations.get(name, duration)
        s = Stage(name, role, step, start, start + duration, version)
        stages.append(s)
        return s.end

    def gen(step, start, v):
        nonlocal producer_available, next_to_generate
        rollout_versions[step] = v
        rollout_ends[step] = add("rollout", "rollout", step, start, 20, v)
        producer_available = rollout_ends[step]
        next_to_generate = step + 1
        return rollout_ends[step]

    if f.initial_weight_sync:
        cursor = add("initial_weight_sync", "sync", -1, 0, 6, 0)
    gen(0, cursor, version)
    for step in range(w.steps):
        if step not in rollout_ends:
            gen(step, max(cursor, producer_available), version)
        cursor = max(cursor, rollout_ends[step])
        # Queue limit counts the current batch plus queued/in-flight future batches.
        # Producer serializes generation, uses current rollout weights, and joins at sync.
        if f.mode == "separate_async":
            while next_to_generate < min(w.steps, step + f.queue_batches):
                gen(next_to_generate, max(cursor, producer_available), version)
        if f.reward_type == "model":
            cursor = add("reward_score", "reward", step, cursor, 8)
        else:
            cursor = add("reward_rule" if f.reward_type == "rule" else "reward_remote", "controller", step, cursor, 5)
        if f.recompute_old_logprob:
            cursor = add("old_log_prob", "actor", step, cursor, 10)
        if f.use_reference:
            cursor = add("ref_log_prob", "actor" if f.ref_in_actor else "reference", step, cursor, 10)
        if cfg.critic:
            cursor = add("critic_value", "critic", step, cursor, 10)
        cursor = add("advantage", "controller", step, cursor, 4)
        if cfg.critic:
            cursor = add("critic_update", "critic", step, cursor, 24 * w.update_epochs)
        cursor = add("actor_update", "actor", step, cursor, 24 * w.update_epochs)
        if (step + 1) % f.parameter_sync_step == 0:
            if f.mode == "separate_async":
                cursor = max(cursor, producer_available)
            cursor = add("weight_sync", "sync", step, cursor, 6, step + 1)
            version = step + 1
        if f.checkpoint_every and (step + 1) % f.checkpoint_every == 0:
            cursor = add("checkpoint", "actor", step, cursor, 5)
        if f.validation_every and (step + 1) % f.validation_every == 0:
            if f.mode == "separate_async":
                cursor = max(cursor, producer_available)
            cursor = add("validation_rollout", "rollout", step, cursor, 20, version)
            producer_available = cursor
    stages.sort(key=lambda s: (s.start, s.end, s.name))
    return stages, rollout_versions
