"""Use the same four BF16 partial sums on all ranks independently of HCCL's message partition."""

import os
from pathlib import Path

import torch

ENABLED = (Path(os.environ.get("HY4_TOP64_OUT", ".")) / "ordered-rollout-tp").is_file()


def sum_four(parts):
    p0, p1, p2, p3 = parts
    return ((p0 + p1) + p2) + p3


def ordered_sum(local):
    from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather

    if local.dtype != torch.bfloat16 or local.ndim != 2 or local.size(-1) != 6144 or get_tp_group().world_size != 4:
        raise RuntimeError(f"Unexpected HY4 four-part layout {local.shape}/{local.dtype}")
    gathered = tensor_model_parallel_all_gather(local.contiguous(), dim=0)
    return sum_four(gathered.view(4, *local.shape).unbind(0))


def row_projection(module, x):
    if not ENABLED:
        return module(x)[0]
    if not (
        module.input_is_parallel
        and module.reduce_results
        and module.tp_size == 4
        and module.bias is None
        and module.weight.dtype == x.dtype == torch.bfloat16
        and x.shape[-1] == module.weight.shape[-1]
    ):
        raise RuntimeError(
            f"Unexpected HY4 projection {type(module).__name__}, input={x.shape}, weight={module.weight.shape}"
        )
    # Same row-local gemm and unquantized BF16 weights as RowParallelLinear.forward.
    local = module.quant_method.apply(module, x, None)
    return ordered_sum(local)
