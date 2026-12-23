"""Compose role storage intervals on physical devices; controller has its own Host timeline."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import asdict, replace
from itertools import pairwise
from math import ceil

from ..core.config import DTYPE, GIB, AttentionSpec
from ..core.tensor import group_layouts
from ..core.timeline import Timeline
from ..rollout.estimator import estimate_rollout_rank, lengths, rollout_profiles
from ..rollout.requests import requests
from ..training.estimator import MemoryEstimator
from ..training.memory.activation import layer_memory
from ..training.memory.communication import gather_bytes
from ..training.memory.optimizer import state_bytes
from ..training.optimization.chunk_loss import logits_bytes
from .data import batch_profiles, teacher_requests
from .workflow import schedule


def merge(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def complement(intervals, end):
    cursor = 0
    for a, b in merge(intervals):
        if cursor < a:
            yield cursor, a
        cursor = b
    if cursor < end:
        yield cursor, end


def intervals(tl):
    alloc = {}
    for e in tl.events:
        if e.action == "ALLOC":
            alloc[e.storage.id] = (e.tick, e.storage)
        else:
            start, s = alloc.pop(e.storage.id)
            yield start, e.tick, s


def role_config(cfg, role, stage):
    c = role.config
    p = c.parallel
    t = c.training
    w = cfg.workload
    seq = ceil(max(lengths(w)) / p.cp) * p.cp
    dp = p.world_size // (p.cp * p.tp)
    n = w.prompts * w.responses_per_prompt
    train = stage.endswith("_update")
    mini = (w.actor_minibatch if stage == "actor_update" else w.critic_minibatch) if train else 0
    local = ceil(min(n, mini or n) / dp)
    micro = min(local, t.batch if train else role.forward_micro_batch)
    if (
        not train
        and role.max_tokens_per_rank
        and not role.dynamic_batch
        and not role.forward_dynamic_batch
        and role.data_layout == "padded"
        and not stage.startswith("teacher_log_prob:")
    ):
        # max_tokens_per_rank uses local sequence after CP; reject a too-small cap.
        cap = role.max_tokens_per_rank // (seq // p.cp)
        if cap < 1:
            raise ValueError(f"{stage}: forward token cap cannot fit longest sequence")
        micro = min(micro, cap)
    # RL v0.3 uses the per-layer attention model even for implicit GQA.
    model = replace(
        c.model,
        attention_layers=c.model.attention_layers or (AttentionSpec(),),
        output_head="scalar" if role.value_head else c.model.output_head,
    )
    new = replace(
        c,
        model=model,
        training=replace(
            t, seq=seq, batch=micro, sequence_segments=(), accumulation_steps=ceil(local / micro) if train else 1
        ),
    )
    return new.validate(), {
        "local_samples": local,
        "micro_batch": micro,
        "sequence": seq,
        "data_parallel": dp,
        "microsteps": ceil(local / micro),
        "minibatches": ceil(n / (mini or n)) if train else 1,
    }


def forward_intervals(c, rank, stage):
    """No-grad candidate: parameters already accounted; FSDP unshard, CP and logits."""
    t, p, o, h = c.training, c.parallel, c.memory, c.hardware
    groups = group_layouts(c, rank)
    nonroot = [g for g in groups if g != "root"]
    n = len(nonroot)
    end = (n + 2) * 10
    comp = DTYPE[t.compute_dtype]
    stored = DTYPE[t.storage_dtype]
    tl = Timeline(h.allocation_alignment)
    for i, g in enumerate(["root"] + nonroot):
        ls = groups[g]
        a = 1 if g == "root" else i * 10
        z = end if g == "root" else a + 8
        full = sum(x.full for x in ls)
        degree = ls[0].degree
        cb = 2 if ls[0].param.kind == "expert" else comp
        prefetch = p.forward_prefetch if p.implementation == "native" else max(1, p.forward_prefetch)
        pre = max(0, a - 10 * prefetch - 2)
        if degree > 1:
            gathered = gather_bytes(ls, o, cb)
            copy_end = a + 0.25
            # Implicit prefetch retains the packed result until the next group's wait.
            release = copy_end if p.forward_prefetch else (i + 1) * 10
            if i == n and not p.forward_prefetch:
                release = end
            if p.implementation == "custom":
                release = min(end, a + 10)
            tl.interval(g + ":ag_in", ceil(gathered / degree), "allgather_input", g, pre, copy_end)
            tl.interval(g + ":ag_out", gathered, "allgather_output", g, pre, release)
        if degree > 1 or o.cpu_offload:
            tl.interval(g + ":ag_workspace", h.collective_workspace_bytes, "workspace", g, pre, a + 0.5)
        if degree > 1 or o.cpu_offload or cb != stored:
            tl.interval(g + ":weight", full * cb, "unsharded_weight", g, a, z)
    for layer_index in range(c.model.layers):
        name = f"layers.{layer_index}"
        indices = [i + 1 for i, g in enumerate(nonroot) if g == name or g.startswith(name + ".")]
        a = min(indices) * 10
        z = max(indices) * 10 + 8
        m = layer_memory(c, layer_index, rank)
        for label, size in [
            ("forward_activation", m.temporary + m.boundary),
            ("cp_buffer", m.cp_buffer),
            ("ep_buffer", m.ep_buffer),
            ("tp_buffer", m.tp_buffer),
            ("quant_activation", m.quant_buffer),
            ("workspace", h.workspace_bytes),
        ]:
            tl.interval(name + label, size, label, name, a, z)
    nt = t.batch * t.seq // p.cp
    tl.interval("logits", logits_bytes(c), "logits", "head", end - 2, end)
    if stage in ("old_log_prob", "ref_log_prob") or stage.startswith("teacher_log_prob:"):
        tl.interval("log_probs", nt * 4, "log_prob_output", "head", end - 2, end)
    return tl


def resident(c, rank, trainable):
    t, o = c.training, c.memory
    groups = group_layouts(c, rank)
    for name, g in groups.items():
        n = sum(x.local for x in g)
        yield "parameter:" + name, n * DTYPE[t.storage_dtype], "parameter", "HOST" if o.cpu_offload else "HBM"
        if trainable:
            yield (
                "optim:" + name,
                state_bytes(n, t.optimizer_states, DTYPE[t.optimizer_dtype], t.master_weight),
                "optimizer",
                "HOST" if o.cpu_offload or o.swap_optimizer else "HBM",
            )


class RLMemoryEstimator:
    def __init__(self, cfg):
        self.cfg = cfg.validate()

    def estimate(self, include_timeline=True):
        cfg = self.cfg
        f, w, c = cfg.workflow, cfg.workload, cfg.cluster
        profiles = rollout_profiles(cfg) if cfg.rollout.dynamic_scheduling else None
        rollout_ticks = max(p[0]["ticks"] for p in profiles) if profiles else 20
        stages, versions = schedule(cfg, rollout_ticks)
        end = max(s.end for s in stages) + 1
        tls = {d: Timeline(c.alignment) for d in range(c.devices)}
        host = Timeline(1)
        roles = {"actor": cfg.actor, "reference": cfg.reference, "critic": cfg.critic, "reward": cfg.reward}
        teachers = {f"teacher:{t.name}": t for t in cfg.teachers}
        roles.update({name: t.role for name, t in teachers.items()})
        max_top_k = max((t.top_k for t in cfg.teachers), default=0)
        stage_params = {}
        rollout_stats = {}

        def add(d, id, size, category, a, b, device="HBM", source=""):
            tls[d].interval(id, size, category, id.split(":")[0], a, b, device, source)

        # persistent and sleeping role models: only one copy for ref_in_actor
        for name, role in roles.items():
            if role is None:
                continue
            base = (
                replace(role.config, model=replace(role.config.model, output_head="scalar"))
                if role.value_head
                else role.config
            )
            trainable = name in ("actor", "critic")
            active = [(s.start, s.end) for s in stages if s.role == name or (s.role == "sync" and name == "actor")]
            active = merge(active)
            for rank, d in enumerate(role.devices):
                for ident, size, cat, device in resident(base, rank, trainable):
                    # optimizer state on first-step is approximated resident; disclose.
                    if device == "HOST":
                        add(d, f"{name}:resident:{ident}", size, f"{name}.{cat}", 0, end, "HOST")
                    else:
                        policy = role.optimizer_residency if cat == "optimizer" else "follow_role"
                        windows = (
                            [(0, end)]
                            if policy == "always" or (policy == "follow_role" and role.residency == "always")
                            else active
                        )
                        if policy == "update_only":
                            windows = merge(
                                [(s.start, s.end) for s in stages if s.role == name and s.name.endswith("_update")]
                            )
                        for i, (a, b) in enumerate(windows):
                            add(d, f"{name}:active:{ident}:{i}", size, f"{name}.{cat}", a, b)
                        for i, (a, b) in enumerate(complement(windows, end)):
                            add(d, f"{name}:parked:{ident}:{i}", size, f"{name}.{cat}", a, b, "HOST")
        # Inference engine persistent weights / graph / KV pool and dynamic prefill/decode.
        rollstages = [s for s in stages if s.role == "rollout"]
        fragments = defaultdict(list)
        for s in rollstages:
            if s.name in ("rollout", "rollout_partial"):
                fragments[s.step].append(s)
        syncstages = [s for s in stages if s.role == "sync"]
        r = cfg.rollout
        for rank, d in enumerate(r.devices):
            m = estimate_rollout_rank(cfg, rank, profiles)
            curve = m.pop("memory_curve", [])
            rollout_stats[d] = m
            windows = merge([(s.start, s.end) for s in rollstages + syncstages])
            if r.weight_residency == "always":
                windows = [(0, end)]
            wakes = {s.end: s for s in stages if s.role == "engine" and s.name.endswith("_wake")}
            sleeps = {s.start: s.end for s in stages if s.role == "engine" and s.name.endswith("_sleep")}
            sizes = m["weight_group_bytes"]
            group_count = min(len(sizes), f.weight_restore_groups)
            for group in range(group_count):
                size = sum(sizes[len(sizes) * group // group_count : len(sizes) * (group + 1) // group_count])
                active = []
                for a, b in windows:
                    wake = wakes.get(a)
                    start = a if wake is None else wake.start + (a - wake.start) * group / group_count
                    active.append((start, sleeps.get(b, b)))
                    if wake is not None:
                        stop = wake.start + (a - wake.start) * (group + 1) / group_count
                        add(
                            d,
                            f"rollout:restore:{group}:{wake.step}:{a}",
                            min(size, f.weight_restore_staging_mib * 1024**2),
                            "rollout.restore_staging",
                            start,
                            stop,
                        )
                for i, (a, b) in enumerate(merge(active)):
                    add(d, f"rollout:weight:{group}:{i}", size, "rollout.weight", a, b)
                for i, (a, b) in enumerate(complement(active, end)):
                    add(d, f"rollout:parked:{group}:{i}", size, "rollout.weight", a, b, "HOST")
            draft = int(r.extra_draft_weight_gib * GIB)
            for i, (a, b) in enumerate(windows):
                add(d, f"rollout:draft_weight:{i}", draft, "rollout.draft_weight", a, b)
            for i, (a, b) in enumerate(complement(windows, end)):
                add(d, f"rollout:draft_parked:{i}", draft, "rollout.weight", a, b, "HOST")
            add(d, "rollout:graph", int(r.graph_gib * GIB), "rollout.graph", 0, end)
            add(d, "rollout:runtime", int(r.runtime_gib * GIB), "rollout.runtime", 0, end)
            if not r.free_cache_engine:
                add(
                    d,
                    "rollout:kv_pool",
                    m["kv_pool_bytes"] + int(r.extra_draft_cache_gib * GIB),
                    "rollout.kv_pool",
                    0,
                    end,
                )
                if not r.dynamic_scheduling:
                    add(d, "rollout:state", m["state_bytes"], "rollout.state", 0, end)
            for s in rollstages:
                tag = f"rollout:{s.step}:{s.name}"
                if r.free_cache_engine:
                    add(
                        d,
                        tag + ":kv",
                        (m["kv_pool_bytes"] if not r.dynamic_scheduling or r.cache_mode != "demand" else 0)
                        + int(r.extra_draft_cache_gib * GIB),
                        "rollout.kv_pool",
                        s.start,
                        s.end,
                    )
                    if not r.dynamic_scheduling:
                        add(d, tag + ":state", m["state_bytes"], "rollout.state", s.start, s.end)
                mid = (s.start + s.end) / 2
                if r.dynamic_scheduling:
                    first = s.rollout_fraction_start * rollout_ticks
                    last = s.rollout_fraction_end * rollout_ticks
                    terminal = (m["scheduler"]["ticks"], 0, 0, 0)
                    for i, ((a, kv, state, workspace), following) in enumerate(pairwise([*curve, terminal])):
                        left, right = max(a, first), min(following[0], last)
                        if left >= right:
                            continue
                        start = s.start + (s.end - s.start) * (left - first) / (last - first)
                        stop = s.start + (s.end - s.start) * (right - first) / (last - first)
                        if r.free_cache_engine and r.cache_mode == "demand":
                            add(d, f"{tag}:kv:{i}", kv, "rollout.kv_pool", start, stop)
                        add(d, f"{tag}:state:{i}", state, "rollout.state", start, stop)
                        add(d, f"{tag}:mixed:{i}", workspace, "rollout.mixed", start, stop)
                else:
                    add(d, tag + ":prefill", m["prefill_bytes"], "rollout.prefill", s.start, mid)
                    add(d, tag + ":decode", m["decode_bytes"], "rollout.decode", mid, s.end)
                add(d, tag + ":workspace", int(r.workspace_gib * GIB), "rollout.workspace", s.start, s.end)
        # Compose existing training storage trace, without duplicate persistent model states.
        template_cache = {}

        def add_batch(s, rc, params, rank, d, index, begin, end_batch):
            key = (
                s.role,
                s.name,
                rank,
                rc.training.batch,
                rc.training.seq,
                tuple(rc.training.sequence_segments),
                rc.training.accumulation_steps,
            )
            if key not in template_cache:
                tl = (
                    MemoryEstimator(rc).estimate_rank(rank, return_events=True)
                    if s.name.endswith("_update")
                    else forward_intervals(rc, rank, s.name)
                )
                ints = [(a, b, st) for a, b, st in intervals(tl) if st.category not in ("parameter", "optimizer")]
                template_cache[key] = (ints, max((b for a, b, st in ints), default=1))
            ints, max_tick = template_cache[key]
            tag = f"{s.role}:{s.step}:{s.name}:{index}"
            for j, (a, b, st) in enumerate(ints):
                start = begin + (end_batch - begin) * a / max_tick
                stop = begin + (end_batch - begin) * b / max_tick
                add(d, f"{tag}:{j}", st.bytes, f"{s.role}.{st.category}", start, stop, st.device, st.source)
            tokens = rc.training.batch * rc.training.seq // rc.parallel.cp
            staging = tokens * (3 * 8 + (5 + int(f.use_reference) + int(f.include_entropy)) * DTYPE[f.trajectory_dtype])
            add(d, f"{tag}:data", staging, f"{s.role}.batch_data", begin, end_batch)
            if s.role in teachers:
                k = teachers[s.role].top_k
                add(
                    d,
                    f"{tag}:teacher_output",
                    tokens * (k * 12 if k else 4),
                    "distillation.teacher_logprob",
                    begin,
                    end_batch,
                )
            if s.name == "actor_update" and teachers:
                add(
                    d,
                    f"{tag}:kl",
                    tokens * (max_top_k * 20 if max_top_k else 12),
                    "distillation.kl_workspace",
                    begin,
                    end_batch,
                )
            if f.include_entropy and s.name in ("old_log_prob", "actor_update"):
                entropy = min(tokens, f.entropy_chunk_tokens or tokens) * rc.model.vocab * 4
                start = begin + (end_batch - begin) * 0.4
                stop = begin + (end_batch - begin) * 0.6
                add(d, f"{tag}:entropy", entropy, f"{s.role}.entropy_workspace", start, stop)

        for s in stages:
            role = roles.get(s.role)
            if role is None or s.name == "checkpoint":
                continue
            template, default = role_config(cfg, role, s.name)
            stage_key = f"{s.step}:{s.name}"
            detailed = (
                role.dynamic_batch or role.forward_dynamic_batch or role.data_layout != "padded" or s.role in teachers
            )
            stage_params[stage_key] = {"per_device": {}} if detailed else default
            for rank, d in enumerate(role.devices):
                batches = list(batch_profiles(cfg, role, s.name, template, rank)) if detailed else [(template, default)]
                if detailed:
                    stage_params[stage_key]["per_device"][d] = [params for _, params in batches]
                for i, (rc, params) in enumerate(batches):
                    start = s.start + (s.end - s.start) * i / len(batches)
                    stop = s.start + (s.end - s.start) * (i + 1) / len(batches)
                    add_batch(s, rc, params, rank, d, i, start, stop)

        # Sync: weight export and inference update on physical devices. Distinct buffers on same device.
        for s in syncstages:
            for rank, d in enumerate(cfg.actor.devices):
                groups = group_layouts(cfg.actor.config, rank)
                # full export accumulates every local-TP unsharded group; else bounded staging.
                full = sum(
                    sum(x.full for x in ls) * DTYPE[cfg.actor.config.training.compute_dtype] for ls in groups.values()
                )
                chunk = min(full, f.sync_bucket_mib * 1024**2)
                dtype_bytes = DTYPE[cfg.actor.config.training.compute_dtype]
                largest_tensor = max(x.full for group in groups.values() for x in group) * dtype_bytes
                largest_group = max(sum(x.full for x in group) for group in groups.values()) * dtype_bytes
                if f.sync_export_mode != "legacy":
                    gather = largest_group if f.sync_export_mode == "layered" else largest_tensor
                    add(d, f"sync:{s.step}:gather", gather, "sync.fsdp_materialize", s.start, s.end)
                add(
                    d,
                    f"sync:{s.step}:src",
                    full if f.sync_full_export else chunk * (2 if f.sync_double_buffer else 1),
                    "sync.export",
                    s.start,
                    s.end,
                    "HOST" if f.sync_transport == "host" else "HBM",
                )
            for d, m in rollout_stats.items():
                chunk = min(m["weight_bytes"], f.sync_bucket_mib * 1024**2)
                add(
                    d,
                    f"sync:{s.step}:dst",
                    chunk * (2 if f.sync_double_buffer else 1),
                    "sync.receive",
                    s.start,
                    s.end,
                    "HOST" if f.sync_transport == "host" else "HBM",
                )
                if f.sync_transport == "host":
                    add(d, f"sync:{s.step}:copy", chunk, "sync.device_staging", s.start, s.end)
                if (
                    f.sync_export_mode == "legacy"
                    or cfg.actor.config.training.compute_dtype != r.dtype
                    or r.tp > 1
                    or r.ep > 1
                ):
                    add(d, f"sync:{s.step}:convert", chunk, "sync.convert", s.start, s.end)
        for s in stages:
            if s.name == "checkpoint":
                for d in cfg.actor.devices:
                    add(
                        d,
                        f"checkpoint:{s.step}:stage",
                        f.checkpoint_staging_mib * 1024**2,
                        "checkpoint.staging",
                        s.start,
                        s.end,
                    )
        # Controller trajectory/queue: actual batch count overlap from schedule, no copy per role.
        # IDs/masks/positions + response scalars/logprobs/advantage/return/reward.
        seq_tokens = sum(lengths(w))
        resp_tokens = sum(request.generated for request in requests(w))
        data = (
            seq_tokens * 3 * 8
            + resp_tokens
            * (5 + int(f.use_reference) + int(cfg.critic is not None) + int(f.include_entropy))
            * DTYPE[f.trajectory_dtype]
        )
        queue_events = defaultdict(int)
        for s in rollstages:
            if s.name != "rollout":
                continue
            consumed = min(x.start for x in stages if x.step == s.step and x.role not in ("rollout", "sync", "engine"))
            queue_events[s.end] += 1
            queue_events[consumed] -= 1
            end_batch = max(x.end for x in stages if x.step == s.step and x.name == "actor_update")
            host.interval(
                f"controller:batch:{s.step}", data, "trajectory_queue", "controller", s.end, end_batch, "HOST"
            )
            # Keep partial trajectory assembly live during a policy-sync pause.
            first = fragments[s.step][0].start
            host.interval(
                f"controller:generation:{s.step}", data, "generation_results", "controller", first, s.end, "HOST"
            )
        for s in stages:
            if s.role in teachers:
                teacher = teachers[s.role]
                index = cfg.teachers.index(teacher)
                tokens = sum(request.generated for request in teacher_requests(cfg, index))
                end_batch = max(x.end for x in stages if x.step == s.step and x.name == "actor_update")
                host.interval(
                    f"controller:teacher:{teacher.name}:{s.step}",
                    tokens * (teacher.top_k * 12 if teacher.top_k else 4),
                    "teacher_logprob",
                    "controller",
                    s.end,
                    end_batch,
                    "HOST",
                )
            if s.name == "advantage":
                tmp = resp_tokens * 3 * DTYPE[f.trajectory_dtype]
                if f.reward_on_cpu:
                    host.interval(
                        f"controller:adv:{s.step}", tmp, "advantage_workspace", "controller", s.start, s.end, "HOST"
                    )
                else:
                    add(cfg.actor.devices[0], f"controller:adv:{s.step}", tmp, "advantage_workspace", s.start, s.end)
        device_results = {}
        stage_peaks = {}
        stage_device_peaks = {}
        for d, tl in tls.items():
            add(d, "device:runtime", int(c.runtime_gib * GIB), "device.runtime", 0, end)
            result = tl.sweep(True)
            peak = result["peak_allocated_bytes"]
            result["peak_device_estimate_bytes"] = ceil(peak * (1 + c.reserve_overhead))
            result["fits_capacity"] = result["peak_device_estimate_bytes"] <= int(c.capacity_gib * GIB)
            result["active_stages_at_peak"] = [
                {"name": s.name, "step": s.step} for s in stages if s.start <= result["peak_tick"] < s.end
            ]
            rows = result["timeline"]
            ticks = [row["tick"] for row in rows]
            for s in stages:
                left = bisect_right(ticks, s.start)
                right = bisect_left(ticks, s.end)
                candidates = [x["hbm_bytes"] for x in rows[max(0, left - 1) : right]]
                k = f"{s.step}:{s.name}"
                if candidates:
                    v = max(candidates)
                    stage_device_peaks.setdefault(k, {})[d] = v
                    if k not in stage_peaks or v > stage_peaks[k]["allocated_bytes"]:
                        stage_peaks[k] = {"device": d, "allocated_bytes": v}
            if not include_timeline:
                result.pop("timeline")
            device_results[d] = result
        worst = max(device_results, key=lambda d: device_results[d]["peak_device_estimate_bytes"])
        hostresult = host.sweep(include_timeline)
        queued = 0
        queue_timeline = []
        for tick, delta in sorted(queue_events.items()):
            if delta:
                queued += delta
                queue_timeline.append({"tick": tick, "ready_batches": queued})
        return {
            "config": asdict(cfg),
            "stages": [asdict(s) for s in stages],
            "policy_versions": versions,
            "rollout_fragments": {step: [asdict(s) for s in parts] for step, parts in fragments.items()},
            "ready_queue_timeline": queue_timeline,
            "ready_queue_peak_batches": max((row["ready_batches"] for row in queue_timeline), default=0),
            "queue_high_watermark": f.queue_batches,
            "queue_low_watermark": f.queue_low_watermark,
            "policy_lag_at_update": {i: i - v for i, v in versions.items()},
            "device_results": device_results,
            "worst_device": worst,
            "peak_device_estimate_bytes": device_results[worst]["peak_device_estimate_bytes"],
            "fits_capacity": all(x["fits_capacity"] for x in device_results.values()),
            "feasible_candidate": all(x["fits_capacity"] for x in device_results.values())
            and all(m["cache_demand_fits"] and m["engine_budget_fits"] for m in rollout_stats.values()),
            "rollout_cache_fits": all(
                m["cache_demand_fits"] and m["engine_budget_fits"] for m in rollout_stats.values()
            ),
            "rollout_ranks": rollout_stats,
            "stage_parameters": stage_params,
            "stage_peaks": stage_peaks,
            "stage_device_peaks": stage_device_peaks,
            "controller_host_peak_bytes": hostresult["peak_host_bytes"],
            "controller_timeline": hostresult.get("timeline", []),
            "warnings": [
                "Analytical prototype; not a trace of a specific verl commit or measured NPU workload.",
                "Stage timing uses abstract ticks. Feed measured durations for throughput and compare scheduler traces for queue or sleep behavior.",
                "Prefill/decode, paged KV/state, graph/workspace and export staging are explicit approximations; no backend-specific vLLM/SGLang allocator.",
                "Training templates reuse the shared estimator; model-specific weights, CP, quantization and kernel workspace require calibration.",
                "Legacy stages use one representative microbatch. Variable-length stages use all planned rank-local shapes. Optimizer state assumes steady state.",
                "Rollout budget allocates after modeled engine costs, not actual free device memory; capacity check also includes colocated roles.",
                "Host peaks are reported per device and controller. Ray object-store allocator overhead is excluded.",
                "Budget fits is separate from allocated capacity: cache shortage means requests must be reduced/preempted, not a valid complete run.",
            ],
        }
