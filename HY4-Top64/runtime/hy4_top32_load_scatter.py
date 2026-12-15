"""Byte-preserving CPU transport for this run's cold-load TP scatter."""

from datetime import timedelta

import torch
import torch.distributed as dist

_load_groups = {}


def initialize_tp_load_groups():
    from megatron.core.parallel_state import get_tensor_model_parallel_group

    if _load_groups:
        return
    rank = dist.get_rank()
    tp_ranks = tuple(dist.get_process_group_ranks(get_tensor_model_parallel_group()))
    groups = [tuple(range(start, start + 8)) for start in range(0, 32, 8)]
    if dist.get_world_size() != 32 or tp_ranks != groups[rank // 8]:
        raise RuntimeError(f"Unexpected cold-load TP topology on rank {rank}: {tp_ranks}")

    # All world ranks create the same groups in the same order.
    for ranks in groups:
        group = dist.new_group(ranks=list(ranks), backend="gloo", timeout=timedelta(minutes=10))
        if rank in ranks:
            _load_groups[ranks] = group
            if rank == ranks[0]:
                print(f"HY4 cold-load Gloo scatter ready: TP ranks={ranks}", flush=True)


def scatter_cpu_shards(splits, output_shape, dtype, device, src_rank, tp_group):
    ranks = tuple(dist.get_process_group_ranks(tp_group))
    group = _load_groups[ranks]
    output = torch.empty(output_shape, dtype=dtype, device="cpu")
    scatter_list = None
    if dist.get_group_rank(tp_group, dist.get_rank()) == src_rank and splits:
        scatter_list = [shard.to(device="cpu", dtype=dtype).reshape(-1).view(torch.uint8) for shard in splits]
    dist.scatter(output.reshape(-1).view(torch.uint8), scatter_list, src=ranks[src_rank], group=group)
    return output.to(device=device)
