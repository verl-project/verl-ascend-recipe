"""Independent, pre-optimizer audit of the two score archives for one real batch."""

import math
import socket

import torch
from hy4_top64_rl_gate import output_root, save_json


def keys(batch):
    return [
        (str(uid), int(candidate), item["request_id"])
        for uid, candidate, item in zip(
            batch.non_tensor_batch["uid"],
            batch.non_tensor_batch["hy4_candidate_id"],
            batch.non_tensor_batch["hy4_rollout_observation"],
            strict=True,
        )
    ]


def record_consumption(model, request_ids):
    version = getattr(model, "_hy4_loaded_version", None)
    if not request_ids or version is None or getattr(model, "_hy4_consumed_version", None) == version:
        return
    from hy4_top64_weight_witness import describe
    from vllm.distributed import get_dp_group, get_tp_group

    dp, tp = get_dp_group().rank_in_group, get_tp_group().rank_in_group
    name, parameter = next((n, p) for n, p in model.named_parameters() if n.endswith("lm_head.weight"))
    sample = describe(parameter)
    save_json(
        output_root() / f"weights-{version:06}/consumed-{socket.gethostname().split(chr(46))[0]}-dp{dp}-tp{tp}.json",
        {"version": version, "request": str(request_ids[0]), "dp": dp, "tp": tp, "parameter": name, "sample": sample},
    )
    model._hy4_consumed_version = version


def metrics(actor, rollout):
    count = actor.numel()
    result = dict(
        valid_response_tokens=count,
        nonfinite_tokens=0,
        probability_pearson=None,
        signed_logp_mean=None,
        logp_mae=None,
        max_abs_error=None,
        nonzero_tokens=None,
    )
    x, y = actor.double(), rollout.double()
    result["nonfinite_tokens"] = int((~(x.isfinite() & y.isfinite())).sum())
    if not count or result["nonfinite_tokens"]:
        return result, ["empty or nonfinite scores"]
    delta = x - y
    result.update(
        signed_logp_mean=delta.mean().item(),
        logp_mae=delta.abs().mean().item(),
        max_abs_error=delta.abs().max().item(),
        nonzero_tokens=int(torch.count_nonzero(delta)),
    )
    a, b = x.exp(), y.exp()
    if not (a.isfinite().all() and b.isfinite().all()) or a.min() == a.max() or b.min() == b.max():
        return result, ["nonfinite or zero-variance probability distribution"]
    corr = float(torch.corrcoef(torch.stack((a, b)))[0, 1])
    if not math.isfinite(corr):
        return result, ["nonfinite Pearson correlation"]
    result["probability_pearson"] = corr
    return result, []
