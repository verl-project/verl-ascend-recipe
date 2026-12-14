import os
from contextlib import contextmanager
from contextvars import ContextVar

import torch

DEFAULT_WEIGHT_STAGE = os.environ.get("HY4_TOP64_ROUTING_WEIGHT_STAGE", "early")
if DEFAULT_WEIGHT_STAGE not in ("early", "late-bf16", "late-fp32"):
    raise ValueError(f"Unsupported HY4 routing weight stage {DEFAULT_WEIGHT_STAGE}")
_routing_weight_stage = ContextVar("hy4_routing_weight_stage", default=DEFAULT_WEIGHT_STAGE)


@contextmanager
def routing_weight_stage(mode):
    if mode not in ("early", "late-bf16", "late-fp32"):
        raise ValueError(f"Unexpected HY4 MoE weight stage {mode}")
    token = _routing_weight_stage.set(mode)
    try:
        yield
    finally:
        _routing_weight_stage.reset(token)


def current_weight_stage():
    return _routing_weight_stage.get()


def restore_in_expert_order(permuted, route_map, top_k, probs=None, *, expected_rows=None):
    """Invert an expert-major permutation and reduce each token's experts in ID order."""
    row_count, expert_count = route_map.shape
    expert_major = route_map.transpose(0, 1).contiguous()
    slots = expert_major.reshape(-1).cumsum(0, dtype=torch.int32).sub_(1)
    expert_ids = torch.arange(expert_count, device=route_map.device, dtype=torch.int32)
    expert_ids = expert_ids.expand(row_count, -1).masked_fill(~route_map, expert_count)
    expert_ids = expert_ids.sort(dim=1).values[:, :top_k].long()
    valid = expert_ids < expert_count

    if expected_rows is not None:
        source_rows = torch.arange(row_count, device=route_map.device).expand(expert_count, -1)
        if torch.any(route_map.sum(dim=1) > top_k) or not torch.equal(
            source_rows.masked_select(expert_major), expected_rows.long()
        ):
            raise RuntimeError("HY4 ordered MoE combine requires at most top-k expert-major rows per token")

    slots = slots.view(expert_count, row_count).transpose(0, 1)
    if permuted.shape[0] == 0:
        return permuted.new_zeros((row_count, permuted.shape[-1])) + permuted.sum()
    safe_ids = expert_ids.clamp_max(expert_count - 1)
    per_token = slots.gather(1, safe_ids).masked_fill(~valid, 0).reshape(-1).long()
    contributions = permuted.index_select(0, per_token).reshape(row_count, top_k, permuted.shape[-1])
    contributions = contributions.masked_fill(~valid.unsqueeze(-1), 0)
    from hy4_top64_live_taps import actor_submodule_tap

    actor_submodule_tap("moe.combine.expert_ids", expert_ids, token_axis=0)
    actor_submodule_tap("moe.combine.contributions", contributions, token_axis=0)
    contributions = contributions.float()
    if probs is not None:
        weights = probs.gather(1, safe_ids)
        if current_weight_stage() == "late-bf16":
            weights = weights.to(permuted.dtype)
        weights = weights.float()
        contributions = contributions * weights.unsqueeze(-1)
    return contributions.sum(dim=1).to(permuted.dtype)
