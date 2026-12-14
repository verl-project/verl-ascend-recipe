"""Describe destination TP slices and reassemble versioned IPC tensor fragments."""

import re
from time import perf_counter

import torch
from hy4_top64_ep_ipc import key_for


def name_key(name):
    return name.removeprefix("language_model.")


LINEAR = re.compile(
    r"model\.layers\.\d+\.(?:self_attn\.(?:q_b_proj|kv_b_proj|o_proj|linear_gate|indexer\.wq_b)"
    r"|mlp\.(?:shared_experts\.)?(?:gate_up_proj|down_proj))$"
)


def rollout_cuts(model, tp_rank, tp_size):
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        MergedColumnParallelLinear,
        RowParallelLinear,
    )

    cuts = {}
    for name, module in model.named_modules():
        name = name_key(name)
        if name in ("model.embed_tokens", "lm_head") and hasattr(module, "shard_indices"):
            start = module.shard_indices.org_vocab_start_index
            stop = module.shard_indices.org_vocab_end_index
            cuts[name + ".weight"] = [0, start, stop - start, module.org_vocab_size]
        if re.fullmatch(r"model\.layers\.\d+\.self_attn", name):
            sink = getattr(module, "learnable_sink_param", None)
            if sink is not None:
                size = sink.numel()
                cuts[name + ".learnable_sink_param"] = [0, tp_rank * size, size, tp_size * size]
        if not LINEAR.fullmatch(name) or getattr(module, "tp_size", 1) == 1:
            continue
        # ReplicatedLinear can report the topology's tp_size while owning all rows.
        if isinstance(module, MergedColumnParallelLinear) and name.endswith(".gate_up_proj"):
            for suffix, full in zip(("gate_proj", "up_proj"), module.output_sizes, strict=True):
                size = full // module.tp_size
                cuts[name.removesuffix("gate_up_proj") + suffix + ".weight"] = [0, module.tp_rank * size, size, full]
        elif isinstance(module, RowParallelLinear):
            size = module.input_size_per_partition
            cuts[name + ".weight"] = [1, module.tp_rank * size, size, module.input_size]
        elif isinstance(module, ColumnParallelLinear):
            size = module.output_size_per_partition
            cuts[name + ".weight"] = [0, module.tp_rank * size, size, module.output_size]
    for required in ("model.embed_tokens.weight", "lm_head.weight"):
        if required not in cuts:
            raise RuntimeError(f"Top64 rollout vocabulary placement is missing for {required}")
    if len(cuts) < 100:
        raise RuntimeError(f"Unexpected Top64 TP slice inventory: {len(cuts)}")
    return cuts


def select_target(name, weight, plan):
    cut = plan.get("tp_cuts", {}).get(name_key(name))
    if cut is None:
        return weight, None
    axis, start, size, total = cut
    if key_for(name) is not None or weight.shape[axis] != total or not 0 <= start < start + size <= total:
        raise RuntimeError(f"Invalid source extent for {name}, shape={tuple(weight.shape)}, cut={cut}")
    return weight.narrow(axis, start, size), cut


def loader_slice(weight, axis, start, size):
    marker = getattr(weight, "_hy4_ipc_tp_cut", None)
    if marker is None:
        return weight.narrow(axis, start, size)
    if marker[:3] != [axis, start, size] or weight.shape[axis] != size:
        raise RuntimeError(f"Native loader expects {(axis, start, size)}, got IPC slice {marker}")
    return weight


def is_tp_slice(weight):
    return getattr(weight, "_hy4_ipc_tp_cut", None) is not None


def packets(name, value, cut, capacity, target, version):
    if capacity <= 0:
        raise ValueError("IPC packet capacity must be positive")
    if value.nbytes <= capacity:
        yield name, value, {"tp_cut": cut} if cut is not None else {}
        return
    shape = list(value.shape)
    flat = value.contiguous().view(-1)
    width = capacity // value.element_size()
    if width <= 0:
        raise ValueError(f"IPC capacity cannot hold one element of {value.dtype}")
    for offset in range(0, flat.numel(), width):
        yield (
            name,
            flat[offset : offset + width],
            {
                "fragment": {
                    "name": name,
                    "offset": offset,
                    "shape": shape,
                    "dtype": str(value.dtype),
                    "target_ep": target,
                    "version": version,
                },
                "tp_cut": cut,
            },
        )


class TensorAssembly:
    def __init__(self, plan, version):
        self.plan = plan
        self.version = version
        self.inflight = None
        self.copy_seconds = 0.0
        self.fragments = 0

    def accept(self, name, value, wire):
        fragment = wire.get("fragment")
        cut = wire.get("tp_cut")
        expected_cut = self.plan.get("tp_cuts", {}).get(name_key(name))
        if cut != expected_cut:
            raise RuntimeError(f"IPC TP transport slice differs from the advertised layout for {name}")
        if fragment is None:
            if self.inflight is not None:
                raise RuntimeError(f"Received {name} before finishing fragmented IPC tensor")
            return value
        if (
            fragment["name"] != name
            or fragment["target_ep"] != self.plan["ep_rank"]
            or fragment["version"] != self.version
            or fragment["dtype"] != str(value.dtype)
        ):
            raise RuntimeError(f"IPC fragment identity or version mismatch for {name}")
        meta = (name, tuple(fragment["shape"]), value.dtype)
        offset = fragment["offset"]
        if self.inflight is None:
            if offset != 0:
                raise RuntimeError(f"First fragment for {name} has nonzero offset {offset}")
            self.inflight = meta, torch.empty(meta[1], dtype=meta[2], device="cpu"), 0
        received_meta, output, start = self.inflight
        stop = offset + value.numel()
        if meta != received_meta or offset != start or stop > output.numel():
            raise RuntimeError(f"Missing, overlapping or corrupt fragment for {name} at {offset}")
        begin = perf_counter()
        output.view(-1)[offset:stop].copy_(value)
        self.copy_seconds += perf_counter() - begin
        self.fragments += 1
        if stop != output.numel():
            self.inflight = meta, output, stop
            return None
        self.inflight = None
        return output

    def finish(self):
        if self.inflight is not None:
            raise RuntimeError(f"IPC ended before completing {self.inflight[0][0]}")


def compare_initial_resident(directory):
    raise RuntimeError("Cold comparison requires the separate diagnostic harness")
