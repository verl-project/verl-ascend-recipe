"""Lossless forward data by logical token range, with each scheduled KV row written once."""

import os
import re
from collections import defaultdict
from pathlib import Path

import torch
from hy4_top64_rl_gate import output_root, publish

ENABLED = True
TAP = re.compile(r"^layer(\d+)\.(.*)$")
DEEP_LAYERS = {0, 1, 37, 40, 41, 76, 77}
FIELDS = {
    "input",
    "output",
    "qkv_a.input",
    "qkv_a.query",
    "qkv_a.kv",
    "q_up.input",
    "q_up.nope",
    "kv_norm.output",
    "rope.q_input",
    "rope.k_input",
    "rope.q_output",
    "rope.k_output",
    "rope.cos",
    "rope.sin",
    "rope.frequencies",
    "sfa.cache_slot",
    "sfa.indices",
    "sfa.query_latent",
    "sfa.q_rope",
    "sfa.latent_out",
    "sfa.softmax_max",
    "sfa.softmax_sum",
    "v_up.before_sink",
    "sfa.cache_kv",
    "sfa.cache_k_rope",
    "v_up.after_sink",
    "o_proj.input",
    "o_proj.output",
    "attention.output",
    "moe.input",
    "moe.router.output",
    "moe.router.aux",
    "moe.combine.routed_out",
    "moe.combine.shared_out",
    "mlp.output",
}
REPLICATED = {
    "input",
    "output",
    "qkv_a.input",
    "qkv_a.query",
    "qkv_a.kv",
    "kv_norm.output",
    "sfa.cache_slot",
    "sfa.indices",
    "rope.cos",
    "rope.sin",
    "attention.output",
    "moe.input",
    "moe.router.output",
    "moe.router.aux",
    "mlp.output",
}


PROJECT_ROW = os.path.isfile(os.path.join(os.environ.get("HY4_TOP64_OUT", ""), "projection-row"))
PROJECTION_FIELDS = {"layer00.o_proj.input", "layer00.o_proj.output"}
if os.path.isfile(os.path.join(os.environ.get("HY4_TOP64_OUT", ""), "dense-row")):
    PROJECTION_FIELDS.update({"layer00.dense.input", "layer00.fc2.input", "layer00.fc2.output"})


if os.path.isfile(os.path.join(os.environ.get("HY4_TOP64_OUT", ""), "dense-arithmetic")):
    PROJECTION_FIELDS.update(
        [
            "layer00.output",
            "layer01.input",
            "layer01.mlp.output",
            "layer01.mlp.pre_residual",
            "layer01.moe.final",
            "layer01.moe.input",
            "layer01.moe.routed.ids",
            "layer01.moe.routed.input",
            "layer01.moe.routed.weights",
            "layer01.moe.router.aux",
            "layer01.moe.router.logits",
            "layer01.moe.router.output",
            "layer01.o_proj.input",
            "layer01.o_proj.output",
            "layer01.output",
        ]
    )


PREFIX_MODE = os.path.isfile(os.path.join(os.environ.get("HY4_TOP64_OUT", ""), "layer1-prefix"))
PREFIX_FIELDS = {
    "layer00.o_proj.output",
    "layer00.dense.input",
    "layer00.fc2.output",
    "layer00.output",
    "layer01.qkv_a.input",
    "layer01.qkv_a.kv",
    "layer01.sfa.k_rope",
    "layer01.sfa.kv_latent",
    "layer01.sfa.cache_kv",
    "layer01.sfa.cache_k_rope",
}
if PREFIX_MODE:
    PROJECTION_FIELDS.update(PREFIX_FIELDS)
    PROJECTION_FIELDS.update(
        "layer01." + f
        for f in (
            "qkv_a.query",
            "q_up.input",
            "rope.q_input",
            "rope.q_output",
            "sfa.indices",
            "sfa.query_latent",
            "sfa.q_rope",
            "sfa.latent_out",
            "sfa.softmax_max",
            "sfa.softmax_sum",
            "sfa.sink_factor",
        )
    )


if os.path.isfile(os.path.join(os.environ.get("HY4_TOP64_OUT", ""), "ihc-eager-pre")):
    PREFIX_FIELDS.add("layer00.fc2.input")
    PROJECTION_FIELDS.update({"layer01.moe.input", "layer01.moe.router.input"})


if os.path.isfile(os.path.join(os.environ.get("HY4_TOP64_OUT", ""), "fp32-expert-combine")):
    PROJECTION_FIELDS.update(
        "layer01.moe.combine." + k for k in ("shared_out", "routed_out", "expert_ids", "contributions")
    )


if os.path.isfile(os.path.join(os.environ.get("HY4_TOP64_OUT", ""), "nine-prefix-boundaries")):
    DEEP_LAYERS.update(range(78))
    PREFIX_FIELDS.add("layer01.output")
    PROJECTION_FIELDS.update(f"layer{i:02}.output" for i in range(78))
    PREFIX_FIELDS.update(
        "layer01." + name
        for name in (
            "o_proj.output",
            "moe.router.input",
            "moe.input",
            "moe.combine.routed_out",
            "moe.combine.shared_out",
            "mlp.output",
            "mlp.pre_residual",
            "moe.router.output",
            "moe.router.aux",
        )
    )
    PROJECTION_FIELDS.update(PREFIX_FIELDS)
    PROJECTION_FIELDS.add("lm_head.input")
    for i in range(2, 9):
        PROJECTION_FIELDS.update(
            f"layer{i:02}." + name
            for name in (
                "qkv_a.input",
                "o_proj.output",
                "moe.input",
                "moe.router.input",
                "moe.combine.routed_out",
                "moe.combine.shared_out",
                "mlp.output",
                "mlp.pre_residual",
            )
        )


if os.path.isfile(os.path.join(os.environ.get("HY4_TOP64_OUT", ""), "observe-expert-parts")):
    PREFIX_FIELDS.update({"layer01.moe.combine.expert_ids", "layer01.moe.combine.contributions"})
    PROJECTION_FIELDS.update(PREFIX_FIELDS)


def record_name(name):
    if PROJECT_ROW:
        return name in PROJECTION_FIELDS
    if name in {
        "embedding",
        "layer00.qkv_a.input",
        "layer00.qkv_a.query",
        "layer00.qkv_a.kv",
        "layer00.q_up.input",
        "layer00.sfa.k_rope",
        "layer00.sfa.kv_latent",
    }:
        return True
    return False


def add(data, name, tensor, axis, start, count, scope, *, on_device=False):
    values = tensor.detach().narrow(axis, start, count).movedim(axis, 0).contiguous()
    values = values.clone() if on_device else values.cpu().clone()
    data[name] = {
        "value": values,
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "token_axis": axis,
        **scope,
    }


def transfer(values):
    by_dtype = defaultdict(list)
    for item in values.values():
        by_dtype[item["value"].dtype].append(item)
    for items in by_dtype.values():
        tensors = [item["value"] for item in items]
        packed = torch.cat([t.reshape(-1) for t in tensors]).cpu()
        for item, tensor, piece in zip(items, tensors, packed.split([t.numel() for t in tensors]), strict=True):
            item["value"] = piece.reshape(tensor.shape)
    return values


class RolloutFullTaps:
    def __init__(self, tp_rank, dp_rank, host):
        self.tp_rank, self.dp_rank, self.host = tp_rank, dp_rank, host
        self.plan = []
        self.frames = {}
        self.request_count = 0

    def start(self, runner, request_ids, counts, graph, get_case):
        if graph:
            raise RuntimeError("Lossless HY4 tap capture requires eager rollout")
        self.frames = defaultdict(dict)
        self.plan = []
        self.request_count = len(request_ids)
        packed = 0
        for row, (request, count) in enumerate(zip(request_ids, counts, strict=True)):
            count = int(count)
            case = get_case(request)
            if case and count:
                done = int(runner.input_batch.num_computed_tokens_cpu[row])
                prompt = int(runner.requests[request].num_prompt_tokens)
                if done >= prompt:
                    packed += count
                    continue
                self.plan.append((case, str(request), row, done, prompt, packed, count))
            packed += count

    def capture(self, name, tensor):
        if not self.plan or not record_name(name) or not torch.is_tensor(tensor) or not tensor.ndim:
            return
        if self.tp_rank and (name == "embedding" or name.split(".", 1)[-1] in REPLICATED):
            return
        if any(packed + count > tensor.shape[0] for _, _, _, _, _, packed, count in self.plan):
            return
        for case, _, _, done, prompt, packed, count in self.plan:
            frame = self.frames[case, done]
            if PROJECT_ROW and not (PREFIX_MODE and name in PREFIX_FIELDS):
                target = prompt - 1
                if not done <= target < done + count:
                    continue
                packed, done, count = packed + target - done, target, 1
            add(
                frame,
                name,
                tensor,
                0,
                packed,
                count,
                {"logical_start": done, "tp_rank": self.tp_rank, "dp_rank": self.dp_rank},
                on_device=True,
            )

    def cache(self, kv, rope, block_table, layer=0):
        if not (PREFIX_MODE and layer == 1 and self.tp_rank == 0 and self.plan):
            return
        for case, _, row, done, _, _, count in self.plan:
            logical = torch.arange(done, done + count, device=block_table.device, dtype=torch.long)
            pages = block_table[row].index_select(0, logical // kv.shape[1]).long()
            slots = logical % kv.shape[1]
            for suffix, source in (("kv", kv), ("k_rope", rope)):
                values = source.detach()[pages, slots]
                self.frames[case, done][f"layer{layer:02}.sfa.cache_" + suffix] = {
                    "value": values,
                    "dtype": str(source.dtype),
                    "shape": list(source.shape),
                    "stride": list(source.stride()),
                    "token_axis": 1,
                    "logical_start": done,
                    "tp_rank": self.tp_rank,
                    "dp_rank": self.dp_rank,
                    "layout": "PA_BSND",
                }

    def finish(self, sample_hidden, logits):
        for case, request, row, done, prompt, packed, count in self.plan:
            sample_values = {}
            if self.tp_rank == 0 and done + count >= prompt:
                for name, tensor in (("lm_head.input", sample_hidden), ("lm_head.raw_logits", logits)):
                    if torch.is_tensor(tensor) and tensor.ndim and tensor.shape[0] == self.request_count:
                        add(
                            sample_values,
                            name,
                            tensor,
                            0,
                            row,
                            1,
                            {"logical_start": done + count - 1, "tp_rank": 0, "layout": "sample rows"},
                        )
            data = {
                "case": case,
                "request_id": request,
                "request_row": row,
                "logical_start": done,
                "prompt_length": prompt,
                "packed_start": packed,
                "length": count,
                "phase": "prefill" if done < prompt else "decode",
                "host": self.host,
                "tp_rank": self.tp_rank,
                "dp_rank": self.dp_rank,
                "sample_values": sample_values,
                "values": transfer(self.frames[case, done]),
            }
            path = (
                Path("/hy4-first-step-dump")
                / "full-rollout"
                / f"{case}-{done:04d}-{self.host}-dp{self.dp_rank}-tp{self.tp_rank}.pt"
            )
            publish(path, lambda stream, data=data: torch.save(data, stream))
        self.plan, self.frames = [], {}


def actor_capture(state, name, tensor, axis):
    if not record_name(name):
        return
    width, tp, rank = (state[key] for key in ("width", "tp", "tp_rank"))
    size = tensor.shape[axis]
    padded = (width + tp - 1) // tp * tp
    if size in (width, padded):
        replicated = REPLICATED - {"qkv_a.query", "qkv_a.kv"}
        if rank and (name == "embedding" or name.split(".", 1)[-1] in replicated):
            return
        offset, layout = 0, "full token axis"
    elif size * tp == padded:
        offset, layout = size * rank, "sequence-parallel token axis"
    else:
        return
    begin = state["packed_start"]
    start = max(offset, begin)
    end = min(offset + size, begin + state["prompt_length"])
    if PROJECT_ROW and not (PREFIX_MODE and name in PREFIX_FIELDS):
        start = max(start, begin + state["prompt_length"] - 1)
    count = end - start
    if count > 0:
        add(
            state["full_values"],
            name,
            tensor,
            axis,
            start - offset,
            count,
            {"logical_start": start - begin, "tp_rank": rank, "layout": layout},
        )


def actor_finish(state, case, prompt, pp, host):
    data = {
        "case": case,
        "prompt_length": prompt,
        "token_width": state["width"],
        "values": state["full_values"],
        "host": host,
        "pp_rank": pp,
        "tp_rank": state["tp_rank"],
    }
    folder = "ab-full-actor" if (output_root() / "same-batch-fused-qkv").exists() else "full-actor"
    path = Path("/hy4-first-step-dump") / folder / f"{case}-{host}-pp{pp}-tp{state['tp_rank']}.pt"
    publish(path, lambda stream, data=data: torch.save(data, stream))
