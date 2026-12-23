"""Form rank-local batches from actual sequence lengths and a token budget."""

from dataclasses import replace
from math import ceil

from ..rollout.requests import requests


def teacher_requests(cfg, teacher_index):
    samples = requests(cfg.workload)
    routes = cfg.workload.teacher_routes
    if not routes:
        return samples[teacher_index :: len(cfg.teachers)]
    name = cfg.teachers[teacher_index].name
    return [sample for index, sample in enumerate(samples) if routes[index % len(routes)] == name]


def batch_profiles(cfg, role, stage, template, rank):
    """Yield padded or segmented shapes for each local microbatch."""
    p = template.parallel
    dp = p.world_size // (p.cp * p.tp)
    dp_rank = rank // (p.cp * p.tp)
    workload = cfg.workload
    samples = requests(workload)
    if stage.startswith("teacher_log_prob:"):
        name = stage.split(":", 1)[1]
        teacher_index = next(i for i, teacher in enumerate(cfg.teachers) if teacher.name == name)
        samples = teacher_requests(cfg, teacher_index)
    train = stage.endswith("_update")
    mini = (
        (workload.actor_minibatch if stage == "actor_update" else workload.critic_minibatch) if train else 0
    ) or len(samples)
    if not mini:
        return
    limit = role.config.training.batch if train else role.forward_micro_batch
    cap = role.max_tokens_per_rank
    dynamic = role.dynamic_batch
    if train and role.train_max_tokens_per_rank is not None:
        cap = role.train_max_tokens_per_rank
    if not train and role.forward_dynamic_batch is not None:
        dynamic = role.forward_dynamic_batch
    cap *= p.cp
    for start in range(0, len(samples), mini):
        lengths = [ceil(item.length / p.cp) * p.cp for item in samples[start : start + mini][dp_rank::dp]]
        groups = microbatches(lengths, limit, cap, role.data_layout, dynamic)
        for group in groups:
            packed = role.data_layout != "padded"
            training = replace(
                template.training,
                batch=1 if packed else len(group),
                seq=sum(group) if packed else max(group),
                sequence_segments=tuple(group) if packed else (),
                accumulation_steps=len(groups) if train else 1,
            )
            yield (
                replace(template, training=training).validate(),
                {
                    "data_layout": role.data_layout,
                    "sequence_lengths": group,
                    "sequence": training.seq,
                    "micro_batch": training.batch,
                    "local_tokens": training.batch * training.seq // p.cp,
                    "microsteps": len(groups),
                    "local_samples": len(lengths),
                    "data_parallel": dp,
                    "minibatches": ceil(len(samples) / mini),
                },
            )


def microbatches(lengths, limit, cap, layout, dynamic):
    groups = []
    order = sorted(lengths, reverse=True) if layout == "packing" else lengths
    for length in order:
        if cap and length > cap:
            raise ValueError(f"sequence of {length} tokens exceeds the CP-aligned token budget of {cap}")
        candidates = groups if layout == "packing" else groups[-1:]
        for group in candidates:
            tokens = (len(group) + 1) * max(max(group), length) if layout == "padded" else sum(group) + length
            if (dynamic or len(group) < limit) and (not cap or tokens <= cap):
                group.append(length)
                break
        else:
            groups.append([length])
    return groups
