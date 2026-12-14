"""Destination expert plans and weight-integrity checks for Top64 SHM IPC."""

import json
import os
import re
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from pathlib import Path

import torch

ROUTED = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)(?:\.weight)?$")
MODULE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.routed_experts$")
CHECK_LAYERS = {1, 2, 37, 40, 41, 76, 77}
_local_plan = ContextVar("hy4_local_ep_ipc_plan", default=None)


def enabled():
    return os.getenv("HY4_TOP64_EP_SCOPED_IPC") == "1"


def expected_tp_size():
    return 4 if os.getenv("HY4_TOP64_LONG_REWARD") == "1" else 2


def expected_ep_size():
    if os.getenv("HY4_TOP64_FOUR_NODE") == "1":
        return 32
    return 16 if os.getenv("HY4_TOP64_DUAL_GRAPH") == "1" else 32


def key_for(name):
    match = ROUTED.search(name)
    return f"{int(match[1])}:{match[2]}" if match else None


def weight_class(name):
    if key_for(name) is not None:
        return "routed_ep"
    if ".shared_experts." in name:
        return "shared_tp"
    if re.search(r"\.mlp\.(?:router\.)?gate\.(?:weight|e_score_correction_bias)$", name):
        return "router_replicated"
    return "native_layout"


def validate_plan(plan):
    if not isinstance(plan, dict) or plan.get("protocol") != 1:
        raise RuntimeError("Missing HY4 expert routing plan from the IPC receiver")
    count, world, rank = plan["experts"], plan["ep_size"], plan["ep_rank"]
    if (count, world) != (64, expected_ep_size()) or not 0 <= rank < world:
        raise RuntimeError(f"Invalid Top64 EP topology: {(count, world, rank)}")
    tp_size = expected_tp_size()
    dp_size = world // tp_size
    if plan["tp_size"] != tp_size or not 0 <= plan["tp_rank"] < tp_size or not 0 <= plan["dp_rank"] < dp_size:
        raise RuntimeError(f"Invalid Top64 rollout TP/DP topology, expected TP{tp_size}/DP{dp_size}")
    layers = plan["layers"]
    if set(layers) != {str(layer) for layer in range(1, 78)}:
        raise RuntimeError(f"Expected Top64 MoE layers 1 through 77, got {sorted(layers)}")
    local_experts = count // world
    for expert_ids in layers.values():
        if (
            len(expert_ids) != local_experts
            or len(set(expert_ids)) != local_experts
            or any(not 0 <= i < count for i in expert_ids)
        ):
            raise RuntimeError(f"Invalid expert ownership for rank {rank}: {expert_ids}")
    return plan


def rollout_plan(model, ep, tp, dp):
    if dp.world_size * tp.world_size != ep.world_size:
        raise RuntimeError("Top64 rollout TP and DP do not cover the EP world")
    if ep.world_size != expected_ep_size():
        raise RuntimeError("Unexpected Top64 rollout EP world")
    local_experts = 64 // ep.world_size
    layers = {}
    for name, module in model.named_modules():
        match = MODULE.search(name)
        if not match:
            continue
        manager = module.expert_map_manager
        lease = manager.expert_map
        if (
            lease is None
            or lease.numel() != 64
            or module.local_num_experts != local_experts
            or getattr(module, "dynamic_eplb", False)
        ):
            raise RuntimeError(f"Unsupported routed expert placement at {name}")
        owned = sorted((int(slot), index) for index, slot in enumerate(lease.tolist()) if slot >= 0)
        if [slot for slot, _ in owned] != list(range(local_experts)):
            raise RuntimeError(f"Expert map does not cover every local slot at {name}: {owned}")
        layers[str(int(match[1]))] = [index for _, index in owned]
    return validate_plan(
        {
            "protocol": 1,
            "experts": 64,
            "layers": layers,
            "ep_rank": ep.rank_in_group,
            "ep_size": ep.world_size,
            "tp_rank": tp.rank_in_group,
            "tp_size": tp.world_size,
            "dp_rank": dp.rank_in_group,
        }
    )


@contextmanager
def load_for_destination(plan):
    token = _local_plan.set(plan)
    try:
        yield
    finally:
        _local_plan.reset(token)


def loader_experts(name, weight, full_count):
    plan = _local_plan.get()
    if plan is None:
        if weight.size(0) != full_count:
            raise RuntimeError(f"Full expert tensor shape mismatch for {name}: {tuple(weight.shape)}")
        return range(full_count)
    match = MODULE.search(name.rsplit(".", 1)[0])
    if match is None:
        # The mapped target can contain a base_layer component.
        match = MODULE.search(name.rsplit(".base_layer.", 1)[0])
    if match is None or full_count != plan["experts"]:
        raise RuntimeError(f"Missing destination expert mapping for {name}")
    ids = plan["layers"][str(int(match[1]))]
    if weight.size(0) != len(ids):
        raise RuntimeError(f"Unexpected destination expert slice for {name}: {tuple(weight.shape)}")
    return ids


def destination_weight(plan, name, weight):
    kind = key_for(name)
    if kind is None:
        if re.search(r"\.mlp\.experts\.\d+\.", name):
            raise RuntimeError(f"Unexpected split-expert checkpoint key {name}")
        return weight
    ids = plan["layers"][kind.split(":", 1)[0]]
    if weight.ndim != 3 or weight.size(0) != plan["experts"] or weight.device.type != "cpu":
        raise RuntimeError(f"Invalid CPU expert source {name}: {weight.device}, {tuple(weight.shape)}")
    if ids == list(range(ids[0], ids[0] + len(ids))):
        return weight.narrow(0, ids[0], len(ids))
    return weight.index_select(0, torch.tensor(ids, dtype=torch.long))


def sample(weight):
    # Take per-expert samples so a swapped or missing local slot is visible.
    rows, cols = weight.shape[-2:]
    flat = [(rows * cols - 1) * i // 16 for i in range(17)]
    values = weight[:, [i // cols for i in flat], [i % cols for i in flat]].detach().cpu().contiguous()
    signature = sha256(memoryview(values.view(torch.uint8).numpy())).hexdigest()
    return {"shape": list(weight.shape), "dtype": str(weight.dtype), "sample_sha256": signature}


class DeliveryWitness:
    def __init__(self, plan, side):
        self.plan = validate_plan(plan)
        self.side = side
        self.bytes = Counter()
        self.tensors = Counter()
        self.routed = {}
        self.source_routed_bytes = 0
        self.source_nonrouted_bytes = 0
        self.timing = {}

    def record(self, name, value, source_bytes=None):
        category = weight_class(name)
        self.tensors[category] += 1
        self.bytes[category] += value.nbytes
        expert_key = key_for(name)
        if expert_key is not None:
            layer, _ = expert_key.split(":")
            if expert_key in self.routed or value.size(0) != len(self.plan["layers"][layer]):
                raise RuntimeError(f"Duplicate or malformed routed transfer {expert_key}")
            self.routed[expert_key] = sample(value)
            if source_bytes is not None:
                self.source_routed_bytes += source_bytes
        elif source_bytes is not None:
            self.source_nonrouted_bytes += source_bytes

    def _expected(self):
        return {f"{layer}:{kind}" for layer in self.plan["layers"] for kind in ("gate_up_proj", "down_proj")}

    def resident(self, model):
        checked = {}
        for name, module in model.named_modules():
            match = MODULE.search(name)
            if not match or int(match[1]) not in CHECK_LAYERS:
                continue
            for kind, param_name in (("gate_up_proj", "w13_weight"), ("down_proj", "w2_weight")):
                key = f"{int(match[1])}:{kind}"
                expected = self.routed[key]
                n, m, k = expected["shape"]
                # Ascend's unquantized fused MoE stores the two matrix axes transposed.
                weight = getattr(module, param_name).transpose(1, 2)
                if weight.shape[0] != n or weight.shape[1] < m or weight.shape[2] < k:
                    raise RuntimeError(f"Loaded expert tensor {name}.{param_name} has shape {tuple(weight.shape)}")
                observed = sample(weight[:, :m, :k])
                if observed != expected:
                    raise RuntimeError(f"Loaded expert signature differs for EP{self.plan['ep_rank']} {key}")
                checked[key] = observed
        if not checked:
            raise RuntimeError("No resident routed expert signature was collected")
        return checked

    def save(self, version, directory, resident=None):
        from hy4_top64_rl_gate import save_json

        if set(self.routed) != self._expected():
            raise RuntimeError(
                f"Incomplete expert transfer on EP{self.plan['ep_rank']}: "
                f"{sorted(self._expected().difference(self.routed))}"
            )
        target = Path(directory) / f"ep-{self.side}-{self.plan['ep_rank']:02}.json"
        save_json(
            target,
            {
                "version": version,
                "plan": self.plan,
                "bytes": dict(self.bytes),
                "tensors": dict(self.tensors),
                "routed": self.routed,
                "source_routed_bytes": self.source_routed_bytes,
                "resident": resident,
                "source_nonrouted_bytes": self.source_nonrouted_bytes,
                "timing": self.timing,
            },
        )


def verify_delivery(directory, version):
    plans = {}
    totals = Counter()
    physical_tp = set()
    ep_size = expected_ep_size()
    for rank in range(ep_size):
        locator = f"{rank:02}.json"
        sent = json.loads((directory / ("ep-sent-" + locator)).read_text())
        received = json.loads((directory / ("ep-received-" + locator)).read_text())
        plan = validate_plan(sent["plan"])
        if (
            plan["ep_rank"] != rank
            or sent["version"] != version
            or received["version"] != version
            or any(sent[key] != received[key] for key in ("plan", "bytes", "tensors", "routed"))
        ):
            raise RuntimeError(f"Expert IPC sender and receiver differ on EP{rank} version {version}")
        if sent["bytes"]["routed_ep"] * ep_size != sent["source_routed_bytes"]:
            raise RuntimeError(f"Expected 1/{ep_size} of the routed payload on EP{rank}")
        resident = received["resident"]
        if not resident or any(value != sent["routed"].get(key) for key, value in resident.items()):
            raise RuntimeError(f"Expert IPC resident signature does not match on EP{rank}")
        plans[rank] = plan["layers"]
        physical_tp.add((plan["dp_rank"], plan["tp_rank"]))
        totals.update(sent["bytes"])
        totals["unsliced_nonrouted_bytes"] += sent.get("source_nonrouted_bytes", 0)
        totals["ipc_buckets"] += sent.get("timing", {}).get("buckets", 0)
        totals["resident_samples"] += len(resident)
    tp_size = expected_tp_size()
    if physical_tp != {(dp, tp) for dp in range(ep_size // tp_size) for tp in range(tp_size)}:
        raise RuntimeError("Incomplete Top64 rollout DP/TP coverage")
    for layer in plans[0]:
        if sorted(expert for plan in plans.values() for expert in plan[layer]) != list(range(64)):
            raise RuntimeError(f"EP targets do not cover each routed expert exactly once at layer {layer}")
    report = {"version": version, "ranks": len(plans), "bytes_and_samples": dict(totals)}
    from hy4_top64_direct_expert_export import enabled as direct_enabled

    if direct_enabled():
        exports = [
            json.loads((directory / f"actor-direct-expert-{rank:02}.json").read_text()) for rank in range(ep_size)
        ]
        if any(row["version"] != version or row["actor_rank"] != rank for rank, row in enumerate(exports)):
            raise RuntimeError("Actor directed export mixed ranks or versions")
        sent = sum(row["gloo_sent_bytes"] for row in exports)
        received = sum(row["gloo_received_bytes"] for row in exports)
        colocated = sum(row["same_rank_bytes"] for row in exports)
        if sent != received or received + colocated != totals["routed_ep"]:
            raise RuntimeError("Actor directed Gloo payload accounting does not balance")
        report["actor_direct"] = {
            "gloo_bytes": sent,
            "same_rank_bytes": colocated,
            "cross_host_bytes": sum(row["gloo_cross_host_bytes"] for row in exports),
            "max_ordinary_export_s": max(row["ordinary_export_seconds"] for row in exports),
            "max_planning_s": max(row["planning_seconds"] for row in exports),
            "max_exchange_s": max(row["projection_seconds"] for row in exports),
        }
    return report
