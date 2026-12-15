"""Analytical, dependency-free FSDPTurbo memory estimator."""

from dataclasses import asdict, dataclass

from .config import DTYPE, Config
from .memory import communication, gradient, optimizer, parameter, workspace
from .memory.activation import layer_memory
from .memory.attention import attention_memory
from .optimization.chunk_loss import logits_bytes
from .optimization.quantization import group_weight_bytes
from .optimization.recompute import activation_sizes
from .optimization.swap_activation import schedule_activation
from .optimization.swap_optimizer import schedule_staging
from .parallel.cp import uses_attention_model
from .parallel.efsdp import collective_widths
from .parallel.fsdp import Mesh
from .parser.dtensor_parser import group_layouts
from .simulator.memory_pool import capacity_metrics
from .simulator.scheduler import GroupRun, group_runs, make_scheduler
from .simulator.tensor_lifecycle import Timeline


@dataclass(frozen=True)
class GroupMemory:
    local: int
    full: int
    degree: int
    replica: int
    compute_width: int
    reduce_width: int
    padded: int
    gather: int
    quantized: int


class MemoryEstimator:
    def __init__(self, config: Config):
        self.c = config.validate()

    def estimate_rank(self, rank, include_timeline=True, *, return_events=False):
        """Estimate one rank, or return its storage events for workflow composition."""
        c = self.c
        m, p, t, o, h = c.model, c.parallel, c.training, c.memory, c.hardware
        groups = group_layouts(c, rank)
        mesh = Mesh.from_config(c)
        scheduler = make_scheduler(p)
        names = [g for g in groups if g != "root"]
        # Root params gathered at model entry and held through whole forward/backward.
        period = (2 * len(names) + 8) * 10
        end = period * t.accumulation_steps + 40
        opt_at = end - 30
        tl = Timeline(h.allocation_alignment)
        dtype = DTYPE[t.storage_dtype]
        comp = DTYPE[t.compute_dtype]
        grad = DTYPE[t.grad_dtype]
        opt = DTYPE[t.optimizer_dtype]
        stat = {}
        group_info = []
        total_optim = 0
        total_param = 0

        def put(id, size, cat, group, start, stop, device="HBM", source="", stream="compute"):
            tl.interval(id, size, cat, group, start, stop, device, source, stream)

        for g, ls in groups.items():
            n = sum(x.local for x in ls)
            full = sum(x.full for x in ls)
            degree = ls[0].degree
            replica = ls[0].replica_degree
            cb, rb = collective_widths(ls[0].param.kind == "expert", comp, DTYPE[t.reduce_dtype])
            padded = sum(x.padded_elements for x in ls)
            ag = communication.gather_bytes(ls, o, cb)
            quant = group_weight_bytes(ls, o)
            state = optimizer.state_bytes(n, t.optimizer_states, opt, t.master_weight)
            total_optim += state
            total_param += n * dtype
            stat[g] = GroupMemory(n, full, degree, replica, cb, rb, padded, ag, quant)
            parameter.schedule_parameter(put, g, n, dtype, end, o.cpu_offload)
            optimizer.schedule_optimizer(
                put, g, state, 0 if t.steady_state else opt_at, end, o.swap_optimizer or o.cpu_offload
            )
            group_info.append(
                {
                    "group": g,
                    "local_elements": n,
                    "unsharded_elements": full,
                    "padded_elements": padded,
                    "shard_degree": degree,
                    "replicate_degree": replica,
                    "compute_bytes_per_element": cb,
                    "reduce_bytes_per_element": rb,
                }
            )
        indexes = {}
        for g in names:
            hook = scheduler.hook(g)
            indexes[g] = sum(1 for x in indexes if scheduler.hook(x) == hook)
        first_grad = {}
        for micro in range(t.accumulation_steps):
            origin = micro * period
            fwd_end = origin + (len(names) + 2) * 10
            bwd_start = fwd_end + 10
            bwd_end = origin + period - 5
            fwd, bwd = group_runs(names, scheduler, indexes, micro, origin, bwd_start, p)

            def weigh(r, release, keep_until=None, *, micro=micro, bwd=bwd, bwd_end=bwd_end):
                g = r.name
                group = stat[g]
                prefix = f"{micro}:{r.phase}:{g}"
                if group.degree > 1:
                    communication.schedule_gather(put, prefix, r, group.gather, group.degree, release)
                parameter.schedule_unsharded(
                    put,
                    prefix,
                    r,
                    group.full,
                    group.compute_width,
                    group.degree,
                    dtype,
                    o.cpu_offload,
                    keep_until or r.end,
                )
                if group.degree > 1 or o.cpu_offload:
                    workspace.schedule_collective(put, prefix, r, h.collective_workspace_bytes)
                q = group.quantized
                if q and not (o.quant_cache and r.phase == "bwd"):
                    # LP AG already includes weight+scale but candidate compute-layout copy is counted separately.
                    until = (
                        next((x.end for x in bwd if x.name == g), bwd_end)
                        if o.quant_cache and r.phase == "fwd"
                        else r.end
                    )
                    put(
                        prefix + ":quant",
                        q,
                        "quant_weight",
                        g,
                        r.start + 0.5,
                        until,
                        source="quantization layout conversion assumption",
                    )

            for i, r in enumerate(fwd):
                weigh(
                    r,
                    scheduler.ag_release(fwd, i, fwd_end),
                    None if p.reshard_after_forward else next(x.end for x in bwd if x.name == r.name),
                )
            for i, r in enumerate(bwd):
                if p.reshard_after_forward:
                    weigh(r, min(bwd_end, r.start + 0.5))
                elif not o.quant_cache and stat[r.name].quantized:
                    put(f"{micro}:bwd:{r.name}:quant", stat[r.name].quantized, "quant_weight", r.name, r.start, r.end)
            # Root group spans the network; one root restoration per phase (or retained).
            root_runs = [GroupRun("root", "root", 0, origin + 1, fwd_end, micro, "fwd", origin)]
            if p.reshard_after_forward:
                root_runs.append(GroupRun("root", "root", 0, bwd_start - 2, bwd_end, micro, "bwd", fwd_end))
            for r in root_runs:
                weigh(r, r.start + 1, bwd_end if not p.reshard_after_forward else None)
            all_bwd = bwd + [GroupRun("root", "root", 0, bwd_end - 2, bwd_end, micro, "bwd", bwd_end - 3)]
            for i, r in enumerate(all_bwd):
                g = r.name
                group = stat[g]
                prefix = f"{micro}:bwd:{g}"
                sync = t.sync_each_microstep or micro == t.accumulation_steps - 1
                if sync:
                    first_grad.setdefault(g, r.end + 0.25)
                    gradient.schedule_full(put, prefix, r, group.full, group.compute_width)
                    release = r.end + 0.5
                    if group.degree > 1:
                        release = max(release, scheduler.rs_release(all_bwd, i, bwd_end + 2))
                    communication.schedule_reduce(
                        put, prefix, r, group.padded, group.degree, group.replica, group.reduce_width, release
                    )
                elif micro == 0:
                    final_time = (t.accumulation_steps - 1) * period + r.end - origin + 0.25
                    gradient.schedule_accumulated(put, r, group.full, group.reduce_width, final_time)
            for layer_index in range(m.layers):
                layer = f"layers.{layer_index}"
                fr = [r for r in fwd if r.name == layer or r.name.startswith(layer + ".")]
                br = [r for r in bwd if r.name == layer or r.name.startswith(layer + ".")]
                fs = min(r.start for r in fr)
                fe = max(r.end for r in fr)
                bs = min(r.start for r in br)
                be = max(r.end for r in br)
                mem = layer_memory(c, layer_index, rank)
                save, regenerate = activation_sizes(mem, o.recompute)
                prefix = f"{micro}:layer:{layer_index}"
                state = 0 if o.recompute or o.swap_activation else mem.attention_state
                schedule_activation(put, prefix, layer, save - state, fs, fe, bs, be, o)
                if state:
                    put(
                        prefix + ":state_saved",
                        state,
                        "attention_state",
                        layer,
                        fs,
                        be,
                        source="recurrent chunk state candidate",
                    )
                if regenerate:
                    put(
                        prefix + ":recompute",
                        regenerate,
                        "recompute_activation",
                        layer,
                        bs,
                        be,
                        source="checkpoint candidate",
                    )
                phases = [("fwd", fs, fe, mem.cp_buffer), ("bwd", bs, be, mem.cp_backward)]
                for phase, start, stop, cp_size in phases:
                    for label, size in [
                        ("operator_temp", mem.temporary),
                        ("cp_buffer", cp_size),
                        ("ep_buffer", mem.ep_buffer),
                        ("tp_buffer", mem.tp_buffer),
                        ("quant_activation", mem.quant_buffer),
                        ("workspace", h.workspace_bytes),
                    ]:
                        put(
                            prefix + ":" + phase + ":" + label,
                            size,
                            label,
                            layer,
                            start,
                            stop,
                            source="operator analytical candidate",
                        )
            put(
                f"{micro}:logits",
                logits_bytes(c),
                "logits",
                "lm_head",
                fwd_end - 1,
                bwd_start + 1,
                source="chunked head assumption",
            )
        for group, start in first_grad.items():
            gradient.schedule_shard(put, group, stat[group].local, grad, start, opt_at + 10, o.cpu_offload)
        parameter_grad_size = total_param + sum(group.local * grad for group in stat.values())
        schedule_staging(put, o, total_optim, parameter_grad_size, opt_at)
        workspace.schedule_optimizer(put, h.workspace_bytes, opt_at)
        if return_events:
            return tl
        result = tl.sweep(include_timeline)
        result.update(
            rank=rank, mesh=mesh.coords(rank), groups=group_info, **capacity_metrics(result["peak_allocated_bytes"], h)
        )
        if uses_attention_model(c):
            result["attention_layers"] = [{"layer": i, **asdict(attention_memory(c, i))} for i in range(m.layers)]
        return result

    def estimate(self, ranks=None, include_timeline=True):
        ranks = list(range(self.c.parallel.world_size)) if ranks is None else list(ranks)
        if not ranks:
            raise ValueError("at least one rank required")
        # First pass does not retain all timelines in memory.
        summaries = []
        peak = None
        for r in ranks:
            s = self.estimate_rank(r, False)
            summaries.append(
                {
                    k: s[k]
                    for k in (
                        "rank",
                        "peak_allocated_bytes",
                        "peak_host_bytes",
                        "peak_device_estimate_bytes",
                        "fits_estimated_capacity",
                    )
                }
            )
            if peak is None or s["peak_allocated_bytes"] > peak["peak_allocated_bytes"]:
                peak = s
        if include_timeline:
            peak = self.estimate_rank(peak["rank"], True)
        config = asdict(self.c)
        if self.c.model.output_head == "lm":
            config["model"].pop("output_head")
        extended_attention = uses_attention_model(self.c)
        if not extended_attention:
            config["model"].pop("attention_layers")
        attention_warning = (
            "Per-layer attention and CP modeling are analytical; recurrent state and indexer buffers require runtime validation."
            if extended_attention
            else "Generic decoder/GQA/SwiGLU shapes; no model-specific MLA/GDN/vision/VP or KCP."
        )
        return {
            "config": config,
            "worst_rank": peak,
            "rank_summaries": summaries,
            "time_unit": "abstract ticks (not measured latency)",
            "warnings": [
                "Analytical prototype, not an exact FSDPTurbo trace; verify against target commit and runtime.",
                attention_warning,
                "Group scheduling, activation saves, dispatcher multipliers, LP AG padding/cache, and offload windows are candidate assumptions.",
                "Reserved/device estimates use configurable overhead, not a real caching allocator simulation.",
                "No initialization/checkpoint peaks, exact alias detection, kernel-specific workspace or actual routing trace.",
                "CPU offload optimizer staging and chunk loss assume bounded staging and chunked head respectively; validate your implementation.",
            ],
        }
