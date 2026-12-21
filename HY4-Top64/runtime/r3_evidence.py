import hashlib
import json

import numpy as np
import torch
from hy4_top64_rl_gate import output_root, save_json


def digest_ids(routes, useful):
    rows = torch.as_tensor(np.asarray(routes) if not torch.is_tensor(routes) else routes)
    if rows.ndim != 3 or rows.shape[0] < useful or tuple(rows.shape[1:]) != (78, 8):
        raise ValueError(f"R3 expects 78 decoder slots and top8 at every causal position: {rows.shape}, {useful}")
    # Slot zero is the dense layer, whose buffer has no expert IDs.
    values = rows[:useful, 1:].to(torch.int16).cpu().contiguous().numpy()
    if values.min() < 0 or values.max() >= 64 or np.any(np.diff(np.sort(values, axis=-1), axis=-1) == 0):
        raise ValueError("Missing, repeated or out-of-range expert IDs on a causal MoE row")
    return hashlib.sha256(values.tobytes()).hexdigest()


def archive_routes(batch, evidence):
    routes = batch.batch["routed_experts"].detach().cpu()
    mask = batch.batch["attention_mask"].bool().cpu()
    for row, obs in enumerate(evidence["rollout_observations"]):
        selected = routes[row][mask[row]]
        if digest_ids(selected, len(selected) - 1) != obs["r3_sha256"]:
            raise ValueError(f"Rollout and Actor R3 target differ: {obs['request_id']}")
    evidence["routed_experts"] = routes


def v2_forward(runner, batch, model_inputs):
    from strict24 import record_consumption

    reqs = list(batch.req_ids)
    if not reqs or not any(batch.num_scheduled_tokens[: len(reqs)]):
        return
    record_consumption(runner.model, reqs)


_scope = None
_seen = set()
_pending = {}


def begin_scope(forward_only):
    global _scope
    directory = max((output_root() / "reward-batches").glob("step-*/rollout.pt"))
    step = int(directory.parent.name.split("-")[-1])
    _scope = (step, "rescore" if forward_only else "update")


def consumption(router, indices, mask):
    if _scope is None:
        raise RuntimeError("R3 router executed outside the declared scoring/update scope")
    number = router._hy4_layer_number
    key = (*_scope, number)
    if key in _seen or mask is None:
        return
    valid = mask.reshape(-1).bool().nonzero().flatten()
    if not valid.numel():
        return
    selected = valid[:3].to(indices.device)
    used = indices.index_select(0, selected).cpu()
    target = router.target_topk_idx.index_select(0, selected.to(router.target_topk_idx.device)).cpu()
    if not torch.equal(used, target):
        raise ValueError("actual R3 selection differs from the installed rollout IDs")
    from megatron.core import parallel_state as mpu

    rank = torch.distributed.get_rank()
    pp = mpu.get_pipeline_model_parallel_rank()
    tp = mpu.get_tensor_model_parallel_rank()
    step, phase = _scope
    _pending[number] = dict(
        step=step,
        phase=phase,
        rank=rank,
        pp=pp,
        tp=tp,
        megatron_layer_number=number,
        local_rows=valid[:3].tolist(),
        actual_ids=used.tolist(),
        target_ids=target.tolist(),
        action=str(router.router_replay_action),
    )
    _seen.add(key)
    if len(_pending) == (20, 20, 20, 17)[pp]:
        save_json(output_root() / f"r3-step-{step:06}" / f"{phase}-rank{rank}.json", list(_pending.values()))
        _pending.clear()


def verify_consumption(step, phase):
    actual = set()
    ranks = set()
    files = sorted((output_root() / f"r3-step-{step:06}").glob(f"{phase}-rank*.json"))
    rows = [(path, row) for path in files for row in json.loads(path.read_text())]
    if len(files) != 32 or len(rows) != 616:
        raise ValueError(f"Incomplete R3 rank/layer evidence: {len(files)}/{len(rows)}")
    for path, row in rows:
        if row["actual_ids"] != row["target_ids"] or not row["actual_ids"]:
            raise ValueError(f"Invalid R3 consumption: {path}")
        actual.add((row["pp"], row["tp"], row["megatron_layer_number"]))
        ranks.add(row["rank"])
    expected = {
        (pp, tp, layer)
        for pp in range(4)
        for tp in range(4)
        for layer in range((2, 22, 42, 62)[pp], (22, 42, 62, 79)[pp])
    }
    if actual != expected or ranks != set(range(32)):
        raise ValueError(
            f"Incomplete R3 {phase} witness: missing={sorted(expected - actual)} extra={sorted(actual - expected)}"
        )
