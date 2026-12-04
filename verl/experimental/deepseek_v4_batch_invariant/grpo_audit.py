"""Opt-in raw-probability receipts for the native synchronous GRPO path."""

import hashlib
import json
import os
import uuid
from pathlib import Path

import torch


def save_recompute_inputs(data, metadata, step):
    """Keep the complete ordered rollout batch for diagnosing strict audit failures."""
    root = os.environ.get("VERL_GRPO_DIFF0_DIR")
    if not root:
        return
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    tensors = {key: [row.detach().cpu() for row in data[key]] for key in data.keys()}
    torch.save(
        dict(tensors=tensors, temperature=metadata["temperature"], step=step),
        path / f"recompute-inputs-step{step}-{uuid.uuid4().hex}.pt",
    )


def audit_logprobs(actual, reference, mask, phase, step=None):
    root = os.environ.get("VERL_GRPO_DIFF0_DIR")
    if not root:
        return
    if actual.shape != reference.shape or actual.shape != mask.shape:
        raise ValueError(f"{phase}: logprob/mask shape mismatch")
    if actual.dtype != torch.float32 or reference.dtype != torch.float32:
        raise ValueError(f"{phase}: raw FP32 logprobs required")
    selected = mask.bool()
    left = actual.detach()[selected].cpu().contiguous()
    right = reference.detach()[selected].cpu().contiguous()
    finite = bool(torch.isfinite(left).all() and torch.isfinite(right).all())
    mismatch = int((left.view(torch.int32) != right.view(torch.int32)).sum())
    report = dict(phase=phase, step=step, valid=left.numel(), finite=finite, mismatch=mismatch)
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    name = f"{phase}-{os.getpid()}-{uuid.uuid4().hex}"
    torch.save(dict(actual=left, reference=right), path / f"{name}.pt")
    (path / f"{name}.json").write_text(json.dumps(report, indent=2))
    if not finite or mismatch or left.numel() == 0:
        raise RuntimeError(f"GRPO diff0 failed: {report}")


def write_receipt(phase, **report):
    root = os.environ.get("VERL_GRPO_DIFF0_DIR")
    if not root:
        return
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    report.update(phase=phase, pid=os.getpid())
    (path / f"{phase}-{os.getpid()}-{uuid.uuid4().hex}.json").write_text(json.dumps(report, indent=2))


def optimizer_fingerprint(optimizer):
    """Hash deterministic samples of actual optimizer parameters, not gradients."""
    digest = hashlib.sha256()
    count = 0
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            from torch.distributed.tensor import DTensor

            local = parameter.detach()
            if isinstance(local, DTensor):
                local = local.to_local()
            if local.numel() == 0:
                continue
            flat = local.reshape(-1)
            sample = flat[:: max(1, flat.numel() // 64)][:64].cpu().contiguous()
            digest.update(sample.view(torch.uint8).numpy().tobytes())
            count += sample.numel()
    if not count:
        raise RuntimeError("No optimizer parameters available to audit")
    return dict(sha256=digest.hexdigest(), sampled_elements=count)


def verify_final_policy(trainer):
    """Audit the last synchronized policy without taking an additional optimizer step."""
    import transfer_queue as tq

    if trainer.global_steps != trainer.total_training_steps + 1:
        raise RuntimeError("GRPO audit ended before the requested update count")
    trainer._diff0_verify_only = True
    trainer.timing_raw = {}
    metrics = {}
    try:
        trainer.on_step_begin()
        batch = trainer.step(metrics, trainer.timing_raw)
        tq.kv_clear(keys=batch.keys, partition_id=batch.partition_id)
        write_receipt("final_policy", step=trainer.global_steps, optimizer_updates=trainer.total_training_steps)
    finally:
        trainer._diff0_verify_only = False
