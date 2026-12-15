"""Bounded token-row samples from the live Megatron and vLLM forwards."""

import json
import os
import re
import socket
from contextlib import contextmanager

import torch
from hy4_top64_full_taps import ENABLED, PREFIX_MODE, RolloutFullTaps, actor_capture, actor_finish
from hy4_top64_rl_gate import IDENTITY, output_root, publish

ANCHORS = (0,)
DEEP_LAYERS = {0, 1, 37, 40, 41, 76, 77}
if os.path.isfile(os.path.join(os.environ.get("HY4_TOP64_OUT", ""), "nine-prefix-boundaries")):
    DEEP_LAYERS.update(range(78))
REQUEST = re.compile(r"hy4tap(\d+)_")
HOST = socket.gethostname().split(".")[0]
_rollout = None
_actor = None


def request_case(request_id):
    match = REQUEST.search(request_id)
    return int(match[1]) if match else 0


def describe(value, axis, logical_shard):
    return {
        "dtype": str(value.dtype),
        "shape": list(value.shape),
        "stride": list(value.stride()),
        "token_axis": axis,
        "logical_shard": logical_shard,
    }


class RolloutTaps:
    """Copies from inside captured graphs to persistent, bounded destinations."""

    def __init__(self, device, dp_rank=0, tp_rank=0):
        self.tp_rank = tp_rank
        self.dp_rank = dp_rank
        self.full = RolloutFullTaps(tp_rank, dp_rank, HOST) if ENABLED else None
        self.indices = torch.zeros(2, dtype=torch.long, device=device)
        self.buffers = {}
        self.graph_members = {}
        self.rows = []
        self.first_kv_rows = {}
        self.sfa_prefixes = {}
        self.observed = set()
        self.graph = False
        self.width = 0
        self.moe = None

    def start(self, runner, request_ids, counts, graph_mode):
        if self.full is not None:
            self.full.start(runner, request_ids, counts, graph_mode, request_case)
        rows = []
        self.first_kv_rows = {}
        start = 0
        for row, (request_id, count) in enumerate(zip(request_ids, counts, strict=True)):
            case = request_case(request_id)
            if case and self.full.tp_rank == 0:
                state = runner.requests[request_id]
                prompt = state.num_prompt_tokens
                done = int(runner.input_batch.num_computed_tokens_cpu[row])
                selected = [p for p in FIRST_KV_POSITIONS if done <= p < min(done + count, prompt)]
                if selected and not graph_mode:
                    self.first_kv_rows[case, done] = selected, [start + p - done for p in selected]
                for anchor in ANCHORS:
                    offset = prompt - 1 + anchor - done
                    if offset == count - 1 and count > 0:
                        rows.append(
                            (
                                start + offset,
                                row,
                                case,
                                anchor,
                                str(request_id),
                                "prefill" if done < prompt else "decode",
                                done + offset,
                            )
                        )
            start += count
        if self.full is not None:
            rows = rows[: self.indices.numel()]
        if len(rows) > self.indices.numel():
            raise RuntimeError("The selected Top64 rollout case budget was exceeded")
        selected = [row[0] for row in rows]
        if rows:
            selected += [0] * (self.indices.numel() - len(selected))
            self.indices.copy_(torch.tensor(selected, dtype=torch.long))
        self.sfa_prefixes = {}
        self.observed.clear()
        self.graph = graph_mode
        self.rows = rows

    def log_position_spans(self, runner, request_ids, counts, positions):
        if positions is None or len(request_ids) == 0 or (self.full is not None and self.full.tp_rank):
            return
        if positions.ndim == 2 and runner.uses_mrope:
            if runner.use_async_spec_decode:
                raise RuntimeError("MRoPE position evidence needs device values for async speculative decode")
            axes = runner.mrope_positions.cpu
        elif positions.ndim == 1:
            axes = runner._positions_cpu_buf.unsqueeze(0)
        else:
            raise RuntimeError(f"Unsupported position evidence shape {tuple(positions.shape)}")
        ranges = {}
        start = 0
        for row, (request, count) in enumerate(zip(request_ids, counts, strict=True)):
            width = int(count)
            if width:
                done = int(runner.input_batch.num_computed_tokens_cpu[row])
                ranges[str(request)] = {
                    "token_offset": done,
                    "count": width,
                    "position_axes": axes[:, start : start + width].tolist(),
                    "device_shape": list(positions.shape),
                    "device_stride": list(positions.stride()),
                }
            start += width
        destination = output_root() / f"runner-positions-{HOST}-dp{self.dp_rank}.jsonl"
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("a") as stream:
            stream.write(json.dumps(ranges, separators=(",", ":")) + "\n")

    def capture(self, name, value):
        if not probe_field(name):
            return
        if not torch.is_tensor(value) or not value.ndim or value.shape[0] != self.width:
            return
        if self.full is not None:
            self.full.capture(name, value)
            if not self.rows:
                return
        # Index rows on device so replay follows indices written by this step.
        key = (name, value.dtype, tuple(value.shape[1:]))
        if key not in self.buffers:
            self.buffers[key] = torch.empty(
                (self.indices.numel(), *value.shape[1:]), dtype=value.dtype, device=value.device
            )
        self.buffers[key].copy_(value.detach().index_select(0, self.indices))
        descriptor = (key, tuple(value.shape), tuple(value.stride()))
        self.observed.add(descriptor)
        if self.graph and torch.npu.is_current_stream_capturing():
            self.graph_members.setdefault(self.width, set()).add(descriptor)

    def finish(self, sample_hidden_states, logits, graph_mode):
        if self.full is not None:
            self.full.finish(sample_hidden_states, logits)
        if not self.rows:
            return
        members = self.observed or (self.graph_members.get(self.width, set()) if graph_mode else set())
        saved = [{"values": {}, "descriptors": {}} for _ in self.rows]
        for key, shape, stride in sorted(members, key=lambda item: item[0][0]):
            name, dtype, _ = key
            values = self.buffers[key][: len(self.rows)].cpu()
            for index, frame in enumerate(saved):
                frame["values"][name] = values[index].clone()
                frame["descriptors"][name] = {
                    "dtype": str(dtype),
                    "shape": list(shape),
                    "stride": list(stride),
                    "token_axis": 0,
                    "logical_shard": "replica_tp0",
                }
        for frame, (_, row, case, anchor, request, phase, position) in zip(saved, self.rows, strict=True):
            for name, value in (("lm_head.input", sample_hidden_states), ("lm_head.raw_logits", logits)):
                if torch.is_tensor(value) and row < value.shape[0]:
                    frame["values"][name] = value[row].detach().cpu()
                    frame["descriptors"][name] = describe(value, 0, "post_tp_sample_rows")
            frame.update(
                case=case,
                response_position=anchor,
                input_position=position,
                phase=phase,
                full_graph=bool(graph_mode),
                request_id=request,
                host=HOST,
                model_tap_count=len(members),
            )
            if (case, anchor) in self.sfa_prefixes:
                frame["sfa_prefix"] = self.sfa_prefixes[case, anchor]
            path = output_root() / "taps" / f"rollout-{case}-{anchor:03}-{HOST}-dp{self.dp_rank}.pt"
            if not path.exists():
                publish(path, lambda stream, frame=frame: torch.save(frame, stream))
        self.rows = []


def runner_taps(runner):
    from vllm.distributed import get_dp_group, get_tensor_model_parallel_rank

    tp_rank = get_tensor_model_parallel_rank()
    if tp_rank and not ENABLED:
        return None
    global _rollout
    if _rollout is None:
        _rollout = RolloutTaps(runner.device, get_dp_group().rank_in_group, tp_rank)
    return _rollout


def rollout_tap(name, value):
    if _rollout is not None and (
        _rollout.graph or getattr(_rollout, "rows", []) or (_rollout.full is not None and _rollout.full.plan)
    ):
        _rollout.capture(name, value)


def rollout_layer_tap(layer_name, suffix, value):
    name = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", layer_name or "")
    if name is not None and int(name[1]) in DEEP_LAYERS:
        rollout_tap(f"layer{int(name[1]):02}.{suffix}", value)


@contextmanager
def rollout_moe(prefix):
    if _rollout is None:
        yield
        return
    previous = _rollout.moe
    _rollout.moe = prefix
    try:
        yield
    finally:
        _rollout.moe = previous


def mark_moe_row(prefix, hidden):
    if _rollout is None or _rollout.tp_rank != 0 or not prefix.endswith("layers.1.mlp"):
        return
    _rollout.moe_mark = None
    if _rollout.full is None:
        return
    for case, request, _, done, prompt, packed, count in _rollout.full.plan:
        if done <= prompt - 1 < done + count:
            row = packed + prompt - 1 - done
            _rollout.moe_mark = (case, request, prompt - 1, hidden[row].detach().clone())


def save_marked_dispatch(hidden, ids, weights):
    if (
        _rollout is None
        or _rollout.tp_rank != 0
        or not (_rollout.moe or "").endswith("layers.1.mlp")
        or not getattr(_rollout, "moe_mark", None)
    ):
        return
    case, request, position, ref = _rollout.moe_mark
    _rollout.moe_mark = None
    cols = [0, 7, 123, hidden.shape[1] - 1]
    possible = (hidden[:, cols] == ref[cols]).all(-1).nonzero().flatten()
    matches = possible[(hidden.index_select(0, possible) == ref).all(-1)]
    rec = dict(
        request=request,
        position=position,
        input=ref.cpu(),
        matched=matches.cpu(),
        ids=ids.index_select(0, matches).cpu(),
        weights=weights.index_select(0, matches).cpu(),
    )
    path = output_root() / "moe-prepared" / f"case{case}-dp{_rollout.dp_rank}.pt"
    publish(path, lambda stream: torch.save(rec, stream))


def rollout_moe_tap(suffix, value):
    if _rollout is not None:
        rollout_layer_tap(_rollout.moe, suffix, value)


SFA_PREFIX_ANCHORS = set()
FIRST_KV_POSITIONS = ()


def save_first_kv(path, values, positions, indices, shard):
    captured = {"positions": positions, "values": {}, "descriptors": {}}
    for name, value in values.items():
        select = torch.tensor(indices[name], dtype=torch.long, device=value.device)
        captured["values"][name] = value.detach().index_select(0, select).cpu()
        captured["descriptors"][name] = describe(value, 0, shard[name])
    publish(path, lambda stream: torch.save(captured, stream))


def rollout_first_kv(layer_name, hidden, q, kv, slots):
    if (
        _rollout is None
        or not re.search(r"(?:^|\.)layers\.0(?:\.|$)", layer_name or "")
        or not getattr(_rollout, "first_kv_rows", {})
    ):
        return
    values = {"input": hidden, "q_down": q, "kv_down": kv, "cache_slot": slots}
    if any(value.ndim < 1 for value in values.values()):
        return
    for (case, start), (positions, packed) in _rollout.first_kv_rows.items():
        path = output_root() / "first-kv" / f"rollout-{case}-offset{start}-{HOST}-dp{_rollout.dp_rank}.pt"
        aligned = {name: value for name, value in values.items() if max(packed) < value.shape[0]}
        save_first_kv(
            path,
            aligned,
            {name: positions for name in aligned},
            {name: packed for name in aligned},
            {name: "TP0 packed token rows" for name in aligned},
        )


def actor_first_kv(hidden, q, kv, norm_input, norm_output):
    if _actor is None or _actor.get("layer") != 0 or 0 not in _actor["positions"]:
        return
    case, rank, tp, width = (_actor[name] for name in ("case", "tp_rank", "tp", "width"))
    end = _actor["positions"][0]
    padded = (width + tp - 1) // tp * tp
    values, positions, indices, shard = {}, {}, {}, {}
    for name, source in (
        ("input", hidden),
        ("q_down", q),
        ("kv_down", kv),
        ("norm_input", norm_input),
        ("norm_output", norm_output),
    ):
        size = source.shape[0]
        if size in (width, padded):
            if rank != 0:
                continue
            offset, layout = 0, "full logical rows from TP0"
        elif size * tp == padded:
            offset, layout = rank * size, "sequence-parallel token rows"
        else:
            continue
        selected = [p for p in FIRST_KV_POSITIONS if offset <= p < min(offset + size, end + 1)]
        if selected:
            values[name], positions[name], shard[name] = source, selected, layout
            indices[name] = [p - offset for p in selected]
    if values:
        path = output_root() / "first-kv" / f"actor-{case}-tp{rank}.pt"
        save_first_kv(path, values, positions, indices, shard)


def rollout_sfa_prefix(layer_name, kv, rope, block_table, actual_lengths, scale):
    layer_match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", layer_name or "")
    layer = int(layer_match[1]) if layer_match else -1
    if (
        _rollout is None
        or _rollout.graph
        or layer != (1 if PREFIX_MODE else 0)
        or kv.ndim != 4
        or rope.ndim != 4
        or kv.shape[:2] != rope.shape[:2]
    ):
        return
    if _rollout.full is not None:
        _rollout.full.cache(kv, rope, block_table, layer)
    page_size = kv.shape[1]
    for _, request_row, case, anchor, _, _, position in _rollout.rows:
        if anchor not in SFA_PREFIX_ANCHORS:
            continue
        width = position + 1
        page_count = (width + page_size - 1) // page_size
        pages = block_table[request_row, :page_count].to(torch.long)
        record = {
            "scale": float(scale),
            "prefix_width": width,
            "layout": "PA_BSND",
            "page_size": page_size,
            "physical_pages": pages.cpu(),
            "request_kv_length": int(actual_lengths[request_row].item()),
        }
        for name, source in (("kv", kv), ("k_rope", rope)):
            record[name] = source.detach().index_select(0, pages).flatten(0, 1)[:width].cpu().clone()
            record[name + "_source"] = describe(source, 1, "TP-replicated KV pages")
        _rollout.sfa_prefixes[case, anchor] = record


def actor_sfa_prefix(kv, rope, scale, *, layout="TND"):
    if (
        _actor is None
        or _actor.get("expert_only")
        or _actor.get("layer") != (1 if PREFIX_MODE else 0)
        or _actor["tp_rank"] != 0
    ):
        return
    if ENABLED:
        actor_capture(_actor, f"layer{_actor['layer']:02}.sfa.cache_kv", kv, 0)
        actor_capture(_actor, f"layer{_actor['layer']:02}.sfa.cache_k_rope", rope, 0)
    for anchor, position in _actor["positions"].items():
        if anchor not in SFA_PREFIX_ANCHORS or position >= kv.shape[0]:
            continue
        width = position + 1
        record = {"scale": float(scale), "prefix_width": width, "layout": layout}
        for name, source in (("kv", kv), ("k_rope", rope)):
            record[name] = source.detach()[:width].cpu().clone()
            record[name + "_source"] = describe(source, 0, "TP-replicated KV")
        frame = _actor["frames"].setdefault(anchor, {"values": {}, "descriptors": {}})
        frame["sfa_prefix"] = record


def probe_field(name):
    from hy4_top64_full_taps import PROJECTION_FIELDS

    return name in PROJECTION_FIELDS or name in ("embedding", "lm_head.local_logits") or name.startswith("layer00.")


def align_packed_probe(packed, token_ids, attention_mask):
    if _actor is None:
        return
    offsets = packed.cu_seqlens_q_padded
    if offsets is None:
        offsets = packed.cu_seqlens_q
    row = _actor["row"]
    start = int(offsets[row])
    _actor["width"] = int(offsets[-1])
    _actor["positions"][0] += start
    _actor["packed_start"] = start


def actor_tap(name, value, token_axis=None):
    if not probe_field(name):
        return
    if _actor is None or not torch.is_tensor(value) or value.ndim == 0:
        return
    if _actor.get("expert_only") and name != "embedding" and not name.startswith(("layer00.", "layer01.")):
        return
    token_width = _actor["width"]
    tp, rank = _actor["tp"], _actor["tp_rank"]
    axis = token_axis
    if axis is None:
        axis = 1 if value.shape[0] == 1 and value.ndim >= 3 else 0
    if ENABLED:
        actor_capture(_actor, name, value, axis)
    size = value.shape[axis]
    padded = (token_width + tp - 1) // tp * tp
    if size in (token_width, padded):
        if rank != 0 and name != "lm_head.local_logits":
            return
        offset, shard = 0, "vocab_parallel" if name == "lm_head.local_logits" else "tp0_token_rows"
    elif size * tp == padded:
        offset, shard = size * rank, "sequence_parallel"
    else:
        return
    rows = {
        anchor: position - offset
        for anchor, position in _actor["positions"].items()
        if offset <= position < offset + size
    }
    if not rows:
        return
    ids = torch.tensor(list(rows.values()), device=value.device, dtype=torch.long)
    data = value.detach().index_select(axis, ids).movedim(axis, 0).cpu()
    for index, anchor in enumerate(rows):
        frame = _actor["frames"].setdefault(anchor, {"values": {}, "descriptors": {}})
        frame["values"][name] = data[index].clone()
        frame["descriptors"][name] = {**describe(value, axis, shard), "tp_rank": rank, "token_offset": offset}


def actor_submodule_tap(suffix, value, token_axis=None):
    if _actor is not None and _actor.get("layer") in DEEP_LAYERS:
        actor_tap(f"layer{_actor['layer']:02}.{suffix}", value, token_axis=token_axis)


def actor_rope_metadata(config, mscale):
    if _actor is not None and _actor.get("layer") in DEEP_LAYERS:
        _actor["rope_metadata"][_actor["layer"]] = {
            "mscale": float(mscale),
            "rotary_interleaved": bool(config.rotary_interleaved),
            "multi_latent_attention": bool(config.multi_latent_attention),
            "apply_rope_fusion": bool(config.apply_rope_fusion),
        }


def attach_actor_hooks(model):
    if getattr(model, "_hy4_live_taps_attached", False):
        return

    def layer_input(module, args, kwargs):
        if _actor is None:
            return
        layer = int(module.layer_number) - 1
        _actor["layer"] = layer
        value = kwargs.get("hidden_states", args[0] if args else None)
        actor_tap(f"layer{layer:02}.input", value)
        if layer == 0:
            actor_tap("embedding", value)

    def layer_output(module, args, output):
        if _actor is not None:
            layer = int(module.layer_number) - 1
            actor_tap(f"layer{layer:02}.output", output[0] if isinstance(output, tuple) else output)
            _actor["layer"] = None

    def moe_input(module, args, kwargs):
        value = kwargs.get("hidden_states", args[0] if args else None)
        actor_submodule_tap("moe.input", value)

    def expert_inputs(module, args, kwargs):
        if _actor is None or _actor.get("layer") != 1 or not _actor.get("expert_only"):
            return
        values = {f"arg_{index}": value for index, value in enumerate(args)}
        values.update(kwargs)
        for key, value in values.items():
            if torch.is_tensor(value):
                _actor["expert"][key] = (describe(value, 0, "local expert-major rows"), value.detach().cpu().clone())
            elif isinstance(value, (list, tuple)) and all(isinstance(t, int) for t in value):
                _actor["expert"][key] = list(value)

    def expert_outputs(module, args, output):
        if _actor is None or _actor.get("layer") != 1 or not _actor.get("expert_only"):
            return
        values = output if isinstance(output, tuple) else (output,)
        for index, value in enumerate(values):
            if torch.is_tensor(value):
                _actor["expert"][f"out_{index}"] = (
                    describe(value, 0, "local expert-major rows"),
                    value.detach().cpu().clone(),
                )

    def submodule(name):
        def record(module, args, output):
            actor_submodule_tap(name, output[0] if isinstance(output, tuple) else output)
            if name == "moe.router.output" and isinstance(output, tuple) and len(output) > 1:
                actor_submodule_tap("moe.router.aux", output[1])

        return record

    def projection_input(module, args):
        if args:
            actor_submodule_tap("o_proj.input", args[0])

    for name, module in model.named_modules():
        if re.search(r"\.layers\.\d+$", name) and hasattr(module, "layer_number"):
            module.register_forward_pre_hook(layer_input, with_kwargs=True)
            module.register_forward_hook(layer_output)
            if hasattr(module, "self_attention"):
                module.self_attention.register_forward_hook(submodule("attention.output"))
                projection = getattr(module.self_attention, "linear_proj", None)
                if projection is not None:
                    projection.register_forward_pre_hook(projection_input)
                    projection.register_forward_hook(submodule("o_proj.output"))
            if hasattr(module, "mlp"):
                if int(module.layer_number) == 1 and hasattr(module.mlp, "linear_fc2"):
                    module.mlp.register_forward_pre_hook(
                        lambda mod, args: actor_submodule_tap("dense.input", args[0]) if args else None
                    )
                    module.mlp.linear_fc2.register_forward_pre_hook(
                        lambda mod, args: actor_submodule_tap("fc2.input", args[0]) if args else None
                    )
                    module.mlp.linear_fc2.register_forward_hook(submodule("fc2.output"))
                module.mlp.register_forward_hook(submodule("mlp.output"))
                module.mlp.register_forward_pre_hook(moe_input, with_kwargs=True)
                if module.layer_number == 2 and hasattr(module.mlp, "experts"):
                    shared = getattr(module.mlp, "shared_experts", None)
                    if shared is not None:
                        shared.register_forward_hook(submodule("moe.combine.shared_out"))
                    module.mlp.experts.register_forward_pre_hook(expert_inputs, with_kwargs=True)
                    module.mlp.experts.register_forward_hook(expert_outputs)
                if hasattr(module.mlp, "router"):
                    module.mlp.router.register_forward_pre_hook(
                        lambda mod, args: actor_submodule_tap("moe.router.input", args[0]) if args else None
                    )
                    module.mlp.router.register_forward_hook(submodule("moe.router.output"))
        if name == "output_layer" or name.endswith(".output_layer"):
            module.register_forward_pre_hook(
                lambda _module, args: actor_tap("lm_head.input", args[0]) if args else None
            )
            module.register_forward_hook(
                lambda _module, _args, value: actor_tap(
                    "lm_head.local_logits", value[0] if isinstance(value, tuple) else value
                )
            )
    model._hy4_live_taps_attached = True


def assign_actor_cases(tensors, batch):
    width = batch.batch["prompts"].shape[1]
    cases, lengths = [], []
    for row, record in enumerate(batch.non_tensor_batch[IDENTITY]):
        cases.append(request_case(record["request_id"]) if record else 0)
        lengths.append(int(batch.batch["attention_mask"][row, :width].sum()))
    tensors["hy4_trace_case"] = torch.tensor(cases, dtype=torch.int64)
    tensors["hy4_trace_prompt_length"] = torch.tensor(lengths, dtype=torch.int64)


def actor_case(batch):
    case, prompt = batch.get("hy4_trace_case"), batch.get("hy4_trace_prompt_length")
    if case is None:
        return 0, 0
    selected = torch.nonzero(case.reshape(-1), as_tuple=False).flatten().tolist()
    if not selected:
        return 0, 0
    (row,) = selected
    return int(case.reshape(-1)[row]), (row, int(prompt.reshape(-1)[row]))


@contextmanager
def actor_forward(case, prompt, input_ids, model):
    if not case:
        yield
        return
    from megatron.core import parallel_state as mpu

    attach_actor_hooks(model)
    row, prompt = prompt
    sequence = input_ids.unbind()[row]
    width = sequence.numel()
    tp_rank = mpu.get_tensor_model_parallel_rank()
    pp_rank = mpu.get_pipeline_model_parallel_rank()
    global _actor
    _actor = {
        "case": case,
        "width": width,
        "tp": mpu.get_tensor_model_parallel_world_size(),
        "tp_rank": tp_rank,
        "positions": {pos: prompt - 1 + pos for pos in ANCHORS if prompt + pos <= width},
        "frames": {},
        "rope_metadata": {},
    }
    _actor["expert_only"] = case >= 100 and not ENABLED
    _actor["prompt_length"] = prompt
    _actor["row"] = row
    _actor["full_values"] = {}
    _actor["expert"] = {}
    try:
        yield
    finally:
        captured, _actor = _actor, None
    if ENABLED:
        actor_finish(captured, case, prompt, pp_rank, HOST)
    if captured["expert"]:
        rank = torch.distributed.get_rank()
        path = output_root() / "taps" / f"expert-{case}-rank{rank:02}.pt"
        publish(path, lambda stream: torch.save(captured["expert"], stream))
    for pos, frame in captured["frames"].items():
        frame.update(
            case=case,
            host=HOST,
            pp_rank=pp_rank,
            tp_rank=tp_rank,
            response_position=pos,
            input_position=captured["positions"][pos],
        )
        frame["rope_metadata"] = captured["rope_metadata"]
        folder = "ab-taps" if (output_root() / "same-batch-fused-qkv").exists() else "taps"
        path = output_root() / folder / f"actor-{case}-{pos:03}-pp{pp_rank}-tp{tp_rank}.pt"
        publish(path, lambda stream, frame=frame: torch.save(frame, stream))
