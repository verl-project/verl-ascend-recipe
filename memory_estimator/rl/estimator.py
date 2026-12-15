"""Compose role storage intervals on physical devices; controller has its own Host timeline."""

from dataclasses import asdict, replace
from math import ceil

from ..config import DTYPE, GIB, AttentionSpec
from ..estimator import MemoryEstimator
from ..memory.activation import layer_memory
from ..memory.communication import gather_bytes
from ..memory.optimizer import state_bytes
from ..optimization.chunk_loss import logits_bytes
from ..parser.dtensor_parser import group_layouts
from ..simulator.tensor_lifecycle import Timeline
from .rollout import estimate_rollout_rank, lengths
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
    if not train and role.max_tokens_per_rank:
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
        training=replace(t, seq=seq, batch=micro, accumulation_steps=ceil(local / micro) if train else 1),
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
        if degree > 1:
            pre = max(0, a - 10 * max(1, p.forward_prefetch) - 2)
            gathered = gather_bytes(ls, o, cb)
            tl.interval(g + ":ag_in", ceil(gathered / degree), "allgather_input", g, pre, a + 0.25)
            tl.interval(g + ":ag_out", gathered, "allgather_output", g, pre, min(end, a + 10))
        if degree > 1 or o.cpu_offload:
            tl.interval(
                g + ":ag_workspace",
                h.collective_workspace_bytes,
                "workspace",
                g,
                max(0, a - 10 * max(1, p.forward_prefetch) - 2),
                a + 0.5,
            )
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
    if stage in ("old_log_prob", "ref_log_prob"):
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
        stages, versions = schedule(cfg)
        end = max(s.end for s in stages) + 1
        tls = {d: Timeline(c.alignment) for d in range(c.devices)}
        host = Timeline(1)
        roles = {"actor": cfg.actor, "reference": cfg.reference, "critic": cfg.critic, "reward": cfg.reward}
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
        syncstages = [s for s in stages if s.role == "sync"]
        r = cfg.rollout
        for rank, d in enumerate(r.devices):
            m = estimate_rollout_rank(cfg, rank)
            rollout_stats[d] = m
            windows = merge([(s.start, s.end) for s in rollstages + syncstages])
            if r.weight_residency == "always":
                windows = [(0, end)]
            for i, (a, b) in enumerate(windows):
                add(d, f"rollout:weight:{i}", m["weight_bytes"], "rollout.weight", a, b)
                add(d, f"rollout:draft_weight:{i}", int(r.extra_draft_weight_gib * GIB), "rollout.draft_weight", a, b)
            for i, (a, b) in enumerate(complement(windows, end)):
                add(
                    d,
                    f"rollout:parked:{i}",
                    m["weight_bytes"] + int(r.extra_draft_weight_gib * GIB),
                    "rollout.weight",
                    a,
                    b,
                    "HOST",
                )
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
                add(d, "rollout:state", m["state_bytes"], "rollout.state", 0, end)
            for s in rollstages:
                tag = f"rollout:{s.step}:{s.name}"
                if r.free_cache_engine:
                    add(
                        d,
                        tag + ":kv",
                        m["kv_pool_bytes"] + int(r.extra_draft_cache_gib * GIB),
                        "rollout.kv_pool",
                        s.start,
                        s.end,
                    )
                    add(d, tag + ":state", m["state_bytes"], "rollout.state", s.start, s.end)
                mid = (s.start + s.end) / 2
                add(d, tag + ":prefill", m["prefill_bytes"], "rollout.prefill", s.start, mid)
                add(d, tag + ":decode", m["decode_bytes"], "rollout.decode", mid, s.end)
                add(d, tag + ":workspace", int(r.workspace_gib * GIB), "rollout.workspace", s.start, s.end)
        # Compose existing training storage trace, without duplicate persistent model states.
        template_cache = {}
        for s in stages:
            role = roles.get(s.role)
            if role is None or s.name == "checkpoint":
                continue
            rc, params = role_config(cfg, role, s.name)
            stage_params[f"{s.step}:{s.name}"] = params
            for rank, d in enumerate(role.devices):
                key = (s.role, s.name, rank)
                if key not in template_cache:
                    tl = (
                        MemoryEstimator(rc).estimate_rank(rank, return_events=True)
                        if s.name.endswith("_update")
                        else forward_intervals(rc, rank, s.name)
                    )
                    ints = [(a, b, st) for a, b, st in intervals(tl) if st.category not in ("parameter", "optimizer")]
                    max_tick = max((b for a, b, st in ints), default=1)
                    template_cache[key] = (ints, max_tick)
                ints, max_tick = template_cache[key]
                # identical microbatch shapes/epochs repeated; one normalized representative window for peak.
                for j, (a, b, st) in enumerate(ints):
                    start = s.start + (s.end - s.start) * a / max_tick
                    stop = s.start + (s.end - s.start) * b / max_tick
                    add(
                        d,
                        f"{s.role}:{s.step}:{s.name}:{j}",
                        st.bytes,
                        f"{s.role}.{st.category}",
                        start,
                        stop,
                        st.device,
                        st.source,
                    )
                # Experience minibatch tensors staged on accelerator (IDs, masks, position IDs, logprobs etc).
                tokens = params["micro_batch"] * params["sequence"] // rc.parallel.cp
                staging = tokens * (
                    3 * 8 + (5 + int(f.use_reference) + int(f.include_entropy)) * DTYPE[f.trajectory_dtype]
                )
                add(d, f"{s.role}:{s.step}:{s.name}:data", staging, f"{s.role}.batch_data", s.start, s.end)
                if f.include_entropy and s.name in ("old_log_prob", "actor_update"):
                    entropy = min(tokens, f.entropy_chunk_tokens or tokens) * rc.model.vocab * 4
                    # candidate additional FP32 probability/log-softmax scratch, not permanent activation.
                    start = s.start + (s.end - s.start) * 0.4
                    stop = s.start + (s.end - s.start) * 0.6
                    add(d, f"{s.role}:{s.step}:{s.name}:entropy", entropy, f"{s.role}.entropy_workspace", start, stop)
        # Sync: weight export and inference update on physical devices. Distinct buffers on same device.
        for s in syncstages:
            for rank, d in enumerate(cfg.actor.devices):
                groups = group_layouts(cfg.actor.config, rank)
                # full export accumulates every local-TP unsharded group; else bounded staging.
                full = sum(
                    sum(x.full for x in ls) * DTYPE[cfg.actor.config.training.compute_dtype] for ls in groups.values()
                )
                chunk = min(full, f.sync_bucket_mib * 1024**2)
                add(
                    d,
                    f"sync:{s.step}:src",
                    full if f.sync_full_export else chunk * (2 if f.sync_double_buffer else 1),
                    "sync.export",
                    s.start,
                    s.end,
                )
            for d, m in rollout_stats.items():
                chunk = min(m["weight_bytes"], f.sync_bucket_mib * 1024**2)
                add(d, f"sync:{s.step}:dst", chunk * (2 if f.sync_double_buffer else 1), "sync.receive", s.start, s.end)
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
        resp_tokens = seq_tokens - w.prompts * w.responses_per_prompt * w.prompt_tokens
        data = (
            seq_tokens * 3 * 8
            + resp_tokens
            * (5 + int(f.use_reference) + int(cfg.critic is not None) + int(f.include_entropy))
            * DTYPE[f.trajectory_dtype]
        )
        for s in rollstages:
            if s.name != "rollout":
                continue
            end_batch = max(x.end for x in stages if x.step == s.step and x.name == "actor_update")
            host.interval(
                f"controller:batch:{s.step}", data, "trajectory_queue", "controller", s.end, end_batch, "HOST"
            )
            # generation data assembly on driver, discrete candidate footprint
            host.interval(
                f"controller:generation:{s.step}", data, "generation_results", "controller", s.start, s.end, "HOST"
            )
        for s in stages:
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
            for s in stages:
                candidates = [x["hbm_bytes"] for x in rows if s.start <= x["tick"] < s.end]
                earlier = [x["hbm_bytes"] for x in rows if x["tick"] <= s.start]
                if earlier:
                    candidates.append(earlier[-1])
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
        return {
            "config": asdict(cfg),
            "stages": [asdict(s) for s in stages],
            "policy_versions": versions,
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
                "Abstract ticks; sync/colocate stages serial, separate_async bounded producer lookahead; no real queue throughput, sleep allocator, Ray scheduling or comm contention.",
                "Prefill/decode, paged KV/state, graph/workspace and export staging are explicit approximations; no backend-specific vLLM/SGLang allocator.",
                "Training templates reuse the shared estimator; model-specific weights, CP, quantization and kernel workspace require calibration.",
                "Only one representative microbatch/update shape per stage; static optimizer state assumes steady state; no full epoch timing.",
                "Rollout budget allocates after modeled engine costs, not actual free device memory; capacity check also includes colocated roles.",
                "Host peaks are per device and controller, not total physical node DDR; controller queue uses bounded producer lookahead; no physical Ray object store allocator.",
                "Budget fits is separate from allocated capacity: cache shortage means requests must be reduced/preempted, not a valid complete run.",
            ],
        }
