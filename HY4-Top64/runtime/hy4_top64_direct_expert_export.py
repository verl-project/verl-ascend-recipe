"""Export the two experts needed by a destination from current Actor CPU views."""

import os
import socket
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

import torch
import torch.distributed as dist
from hy4_top64_ep_ipc import expected_ep_size, key_for, validate_plan

SHAPES = {"gate_up_proj": (4096, 6144), "down_proj": (6144, 2048)}
LAYERS = range(1, 78)
_destination = ContextVar("hy4_direct_expert_destination", default=None)


def enabled():
    return os.environ.get("HY4_TOP64_DIRECT_ACTOR_EXPORT") == "1"


@contextmanager
def destination(plan):
    token = _destination.set(plan)
    try:
        yield
    finally:
        _destination.reset(token)


async def with_destination(weights, plan):
    iterator = aiter(weights)
    while True:
        with destination(plan):
            try:
                item = await anext(iterator)
            except StopAsyncIteration:
                return
        yield item


def split_conversion_tasks(tasks, expert_number):
    ordinary = []
    local = {}
    names = {}
    for task in tasks:
        name = task.mapping.hf_param
        key = key_for(name) if isinstance(name, str) else None
        if key is None:
            if ".mlp.experts." in task.global_param_name:
                raise RuntimeError(f"Unrecognized routed conversion {task.global_param_name}")
            ordinary.append(task)
            continue
        layer, kind = key.split(":")
        slot = int(layer), kind
        previous = names.setdefault(slot, name)
        if previous != name:
            raise RuntimeError(f"Multiple HF keys for {slot}: {previous}, {name}")
        if task.param_weight is None:
            continue
        expert = expert_number(task.global_param_name)
        source = task.param_weight.detach()
        source_key = (*slot, expert)
        if source_key in local or not 0 <= expert < 64:
            raise RuntimeError(f"Duplicate or invalid local expert task {source_key}")
        if (
            source.device.type != "cpu"
            or source.dtype != torch.bfloat16
            or tuple(source.shape) != SHAPES[kind]
            or task.mapping.tp_size != 1
            or getattr(task.mapping, "transpose_on_export", True)
            or getattr(task.mapping, "permute_dims", None) not in (None, ())
        ):
            raise RuntimeError(f"Unsupported Actor layout for {source_key}: {tuple(source.shape)}, {source.dtype}")
        local[source_key] = source
    expected = {(layer, kind) for layer in LAYERS for kind in SHAPES}
    if set(names) != expected:
        raise RuntimeError(f"Actor task inventory differs from the Top64 checkpoint: {set(names) ^ expected}")
    return ordinary, local, names


def assemble_plan(advertisements):
    if len(advertisements) != expected_ep_size():
        raise RuntimeError(f"Expected {expected_ep_size()} actor/rollout IPC peers, got {len(advertisements)}")
    sources, targets, layouts = {}, {}, {}
    rollout_ranks = set()
    for actor_rank, advert in enumerate(advertisements):
        plan = validate_plan(advert["rollout"])
        ep_rank = plan["ep_rank"]
        if ep_rank in rollout_ranks:
            raise RuntimeError(f"Duplicate destination EP rank {ep_rank}")
        rollout_ranks.add(ep_rank)
        layouts[actor_rank] = advert["actor_parallel"]
        for layer, ids in plan["layers"].items():
            for slot, expert in enumerate(ids):
                key = int(layer), expert
                if key in targets:
                    raise RuntimeError(f"Expert {key} has multiple rollout consumers")
                targets[key] = actor_rank, slot
        for source in advert["owned"]:
            key = tuple(source)
            if key in sources:
                raise RuntimeError(f"Expert {key} has multiple Actor owners")
            sources[key] = actor_rank
    keys = {(layer, kind, expert) for layer in LAYERS for kind in SHAPES for expert in range(64)}
    if set(sources) != keys or set(targets) != {(layer, expert) for layer in LAYERS for expert in range(64)}:
        raise RuntimeError("Incomplete Actor ownership or rollout placement for the Top64 experts")
    for layer in LAYERS:
        pp_stages = {layouts[sources[(layer, kind, expert)]]["pp_rank"] for kind in SHAPES for expert in range(64)}
        if len(pp_stages) != 1:
            raise RuntimeError(f"Actor PP ownership differs within layer {layer}")
    return sources, targets


def transfer_projection(local, layer, kind, ids, sources, targets, rank, world, stats, nodes):
    started = perf_counter()
    output = torch.empty((len(ids), *SHAPES[kind]), dtype=torch.bfloat16, device="cpu")
    work = []
    send_buffers = []
    tag_base = (layer * len(SHAPES) + int(kind == "down_proj")) * 64
    for slot, expert in enumerate(ids):
        key = layer, kind, expert
        source = sources[key]
        if source == rank:
            output[slot].copy_(local[key])
            stats["same_rank_bytes"] += output[slot].nbytes
        else:
            work.append(dist.irecv(output[slot], src=source, group=world, tag=tag_base + expert))
            stats["gloo_received_bytes"] += output[slot].nbytes
    for expert in range(64):
        key = layer, kind, expert
        if sources[key] != rank:
            continue
        consumer, _slot = targets[layer, expert]
        if consumer == rank:
            continue
        source = local[key].contiguous()
        send_buffers.append(source)
        work.append(dist.isend(source, dst=consumer, group=world, tag=tag_base + expert))
        stats["gloo_sent_bytes"] += source.nbytes
        if nodes[consumer] != nodes[rank]:
            stats["gloo_cross_host_bytes"] += source.nbytes
    for request in work:
        request.wait()
    stats["projection_seconds"] += perf_counter() - started
    return output


def export(bridge, models, conversion_tasks, world, expected_version):
    from hy4_top64_rl_gate import save_json, sync_directory
    from megatron.bridge.utils.common_utils import extract_expert_number_from_param
    from megatron.core import parallel_state as mpu

    if world is None or mpu.get_expert_tensor_parallel_world_size() != 1:
        raise RuntimeError("Direct expert export currently requires the Top64 ETP1 CPU group")
    rank = dist.get_rank()
    plan = validate_plan(_destination.get())
    started = perf_counter()
    ordinary, local, names = split_conversion_tasks(conversion_tasks, extract_expert_number_from_param)
    adverts = [None] * dist.get_world_size(world)
    advert = {
        "rollout": plan,
        "owned": sorted(local),
        "node": socket.gethostname(),
        "actor_parallel": {
            "pp_rank": mpu.get_pipeline_model_parallel_rank(),
            "tp_rank": mpu.get_tensor_model_parallel_rank(),
            "ep_rank": mpu.get_expert_model_parallel_rank(),
        },
    }
    dist.all_gather_object(adverts, advert, group=world)
    sources, targets = assemble_plan(adverts)
    nodes = [item["node"] for item in adverts]
    version, audit = sync_directory(expected_version)
    stats = {
        "version": version,
        "actor_rank": rank,
        "actor_parallel": advert["actor_parallel"],
        "target_ep_rank": plan["ep_rank"],
        "planning_seconds": perf_counter() - started,
        "projection_seconds": 0.0,
        "same_rank_bytes": 0,
        "gloo_sent_bytes": 0,
        "gloo_received_bytes": 0,
        "gloo_cross_host_bytes": 0,
        "ordinary_export_seconds": 0.0,
    }
    for layer in LAYERS:
        ids = plan["layers"][str(layer)]
        for kind in SHAPES:
            yield (
                names[layer, kind],
                transfer_projection(local, layer, kind, ids, sources, targets, rank, world, stats, nodes),
            )
    other = iter(bridge.export_hf_weights(models, conversion_tasks=ordinary))
    while True:
        started = perf_counter()
        weight = next(other, None)
        stats["ordinary_export_seconds"] += perf_counter() - started
        if weight is None:
            break
        yield weight
    save_json(audit / f"actor-direct-expert-{rank:02}.json", stats)
