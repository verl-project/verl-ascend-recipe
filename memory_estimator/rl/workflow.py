"""Global scheduling of RL stages in abstract ticks (not throughput simulation)."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Stage:
    name: str
    role: str
    step: int
    start: float
    end: float
    policy_version: int | None = None
    rollout_fraction_start: float = 0
    rollout_fraction_end: float = 1


def schedule(cfg, rollout_ticks=20):
    f, w = cfg.workflow, cfg.workload
    stages = []
    cursor = 0
    version = 0
    rollout_versions = {}
    rollout_ends = {}
    producer_available = 0
    next_to_generate = 0
    producer_paused = False

    def add(name, role, step, start, duration, version=None):
        duration = f.stage_durations.get(name, f.stage_durations.get(name.split(":", 1)[0], duration))
        s = Stage(name, role, step, start, start + duration, version)
        stages.append(s)
        return s.end

    def gen(step, start, v):
        nonlocal producer_available, next_to_generate
        rollout_versions[step] = v
        rollout_ends[step] = generate("rollout", step, start, v)
        producer_available = finish_generation(step, rollout_ends[step], v)
        next_to_generate = step + 1
        return rollout_ends[step]

    def generate(name, step, start, v):
        if f.wakeup_ticks:
            start = add(f"{name}_wake", "engine", step, start, f.wakeup_ticks, v)
        return add(name, "rollout", step, start, rollout_ticks, v)

    def finish_generation(step, stop, v, name="rollout"):
        if f.sleep_ticks:
            stop = add(f"{name}_sleep", "engine", step, stop, f.sleep_ticks, v)
        return stop

    if f.initial_weight_sync:
        cursor = add("initial_weight_sync", "sync", -1, 0, 6, 0)
    gen(0, cursor, version)
    for step in range(w.steps):
        if step not in rollout_ends:
            gen(step, max(cursor, producer_available), version)
        cursor = max(cursor, rollout_ends[step])
        if f.mode != "separate_async":
            cursor = max(cursor, producer_available)
        # Queue limit counts the current batch plus queued/in-flight future batches.
        # Producer serializes generation, uses current rollout weights, and joins at sync.
        if f.mode == "separate_async":
            outstanding = next_to_generate - step - 1
            if f.queue_low_watermark is None or outstanding <= f.queue_low_watermark:
                producer_paused = False
            if not producer_paused:
                while next_to_generate < min(w.steps, step + f.queue_batches):
                    gen(next_to_generate, max(cursor, producer_available), version)
                producer_paused = next_to_generate == step + f.queue_batches
        if f.reward_type == "model":
            cursor = add("reward_score", "reward", step, cursor, 8)
        else:
            cursor = add("reward_rule" if f.reward_type == "rule" else "reward_remote", "controller", step, cursor, 5)
        if f.recompute_old_logprob:
            cursor = add("old_log_prob", "actor", step, cursor, 10)
        if f.use_reference:
            cursor = add("ref_log_prob", "actor" if f.ref_in_actor else "reference", step, cursor, 10)
        for teacher in cfg.teachers:
            cursor = add(f"teacher_log_prob:{teacher.name}", f"teacher:{teacher.name}", step, cursor, 10)
        if cfg.critic:
            cursor = add("critic_value", "critic", step, cursor, 10)
        cursor = add("advantage", "controller", step, cursor, 4)
        if cfg.critic:
            cursor = add("critic_update", "critic", step, cursor, 24 * w.update_epochs)
        cursor = add("actor_update", "actor", step, cursor, 24 * w.update_epochs)
        if (step + 1) % f.parameter_sync_step == 0:
            sync_start = cursor
            if f.mode == "separate_async" and not f.partial_rollout:
                sync_start = max(cursor, producer_available)
            cursor = add("weight_sync", "sync", step, sync_start, 6, step + 1)
            version = step + 1
            if f.partial_rollout:
                delayed_end = cursor
                replay = 0
                for index, stage in enumerate(tuple(stages)):
                    if stage.role not in ("rollout", "engine") or stage.end <= sync_start:
                        continue
                    if stage.name == "rollout" and stage.start < sync_start:
                        fraction = stage.rollout_fraction_start + (
                            stage.rollout_fraction_end - stage.rollout_fraction_start
                        ) * (sync_start - stage.start) / (stage.end - stage.start)
                        stages[index] = replace(
                            stage, name="rollout_partial", end=sync_start, rollout_fraction_end=fraction
                        )
                        replay = f.partial_replay_ticks
                        stages.append(
                            replace(
                                stage,
                                start=cursor,
                                end=cursor + stage.end - sync_start + replay,
                                policy_version=version,
                                rollout_fraction_start=fraction,
                            )
                        )
                        rollout_ends[stage.step] = stages[-1].end
                        delayed_end = max(delayed_end, stages[-1].end)
                    else:
                        start = max(stage.start, sync_start) + cursor - sync_start + replay
                        stages[index] = replace(
                            stage,
                            start=start,
                            end=start + stage.end - max(stage.start, sync_start),
                            policy_version=version,
                        )
                        delayed_end = max(delayed_end, stages[index].end)
                        if stage.name == "rollout":
                            rollout_versions[stage.step] = (
                                version
                                if not any(
                                    item.name == "rollout_partial" and item.step == stage.step for item in stages
                                )
                                else rollout_versions[stage.step]
                            )
                            rollout_ends[stage.step] = stages[index].end
                producer_available = delayed_end
        if f.checkpoint_every and (step + 1) % f.checkpoint_every == 0:
            cursor = add("checkpoint", "actor", step, cursor, 5)
        if f.validation_every and (step + 1) % f.validation_every == 0:
            if f.mode == "separate_async":
                cursor = max(cursor, producer_available)
            cursor = generate("validation_rollout", step, cursor, version)
            cursor = finish_generation(step, cursor, version, "validation_rollout")
            producer_available = cursor
    stages.sort(key=lambda s: (s.start, s.end, s.name))
    return stages, rollout_versions
