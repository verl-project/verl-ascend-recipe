"""Reuse the archived Top32 QKV-A result on the actor's old-logp forward."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch.nn.functional import linear

_scoring = ContextVar("hy4_fused_qkv_old_logp", default=False)


@contextmanager
def old_logp_fused(enabled):
    token = _scoring.set(enabled)
    try:
        yield
    finally:
        _scoring.reset(token)


def down_projection(module, hidden, rows):
    if not _scoring.get():
        return module._qkv_down_projection(hidden)

    q_proj, kv_proj = module.linear_q_down_proj, module.linear_kv_down_proj
    q_weight, kv_weight = q_proj.weight, kv_proj.weight
    biases = tuple(getattr(projection, "bias", None) for projection in (q_proj, kv_proj))
    if (
        q_weight.shape != (rows[0], hidden.shape[-1])
        or kv_weight.shape != (rows[1], hidden.shape[-1])
        or any(bias is not None and bias.numel() for bias in biases)
        or hidden.dtype != torch.bfloat16
        or q_weight.dtype != hidden.dtype
        or kv_weight.dtype != hidden.dtype
    ):
        raise RuntimeError(
            "Fused QKV-A scoring requires the complete BF16 Q/KV weights, identical input width and empty bias"
        )
    with torch.no_grad():
        from hy4_fixed_qkv import ENABLED, project, witnessed

        weight = torch.cat((q_weight, kv_weight), dim=0)
        if ENABLED:
            witnessed(weight, module)
            merged = project(hidden, weight)
        else:
            merged = linear(hidden, weight)
    if not getattr(module, "_hy4_qkv_a_scoring_logged", False):
        if torch.distributed.is_initialized() and getattr(module, "layer_number", None) in (1, 22, 46, 70):
            print(
                f"HY4 Top32 QKV-A scoring rank={torch.distributed.get_rank()} layer={module.layer_number}", flush=True
            )
        module._hy4_qkv_a_scoring_logged = True
    return merged.split(rows, dim=-1)
