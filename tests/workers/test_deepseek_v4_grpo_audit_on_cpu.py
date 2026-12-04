import json

import pytest
import torch

from verl.experimental.deepseek_v4_batch_invariant.grpo_audit import audit_logprobs


def test_audit_preserves_gradient_and_masks_padding(tmp_path, monkeypatch):
    monkeypatch.setenv("VERL_GRPO_DIFF0_DIR", str(tmp_path))
    actual = torch.tensor([[-1.0, -2.0]], requires_grad=True)
    audit_logprobs(actual, torch.tensor([[-1.0, 0.0]]), torch.tensor([[1, 0]]), "gradient_forward")
    actual.sum().backward()
    assert torch.equal(actual.grad, torch.ones_like(actual))
    assert json.loads(next(tmp_path.glob("*.json")).read_text())["valid"] == 1


@pytest.mark.parametrize("value", [-0.0, float("nan"), float("inf"), 1.0])
def test_bad_receipts_fail_and_are_saved(tmp_path, monkeypatch, value):
    monkeypatch.setenv("VERL_GRPO_DIFF0_DIR", str(tmp_path))
    with pytest.raises(RuntimeError):
        audit_logprobs(torch.tensor([value]), torch.tensor([0.0]), torch.tensor([True]), "recompute")
    assert len(list(tmp_path.glob("*.pt"))) == 1


def test_disabled_has_no_side_effects(tmp_path, monkeypatch):
    monkeypatch.delenv("VERL_GRPO_DIFF0_DIR", raising=False)
    audit_logprobs(None, None, None, "recompute")
    assert not list(tmp_path.iterdir())


def test_receipt_keeps_step(tmp_path, monkeypatch):
    monkeypatch.setenv("VERL_GRPO_DIFF0_DIR", str(tmp_path))
    value = torch.tensor([-1.0])
    audit_logprobs(value, value.clone(), torch.ones(1), "recompute", step=20)
    assert json.loads(next(tmp_path.glob("*.json")).read_text())["step"] == 20


def test_optimizer_fingerprint_tracks_real_update():
    from verl.experimental.deepseek_v4_batch_invariant.grpo_audit import optimizer_fingerprint

    parameter = torch.nn.Parameter(torch.ones(256))
    optimizer = torch.optim.AdamW([parameter], lr=0.01)
    before = optimizer_fingerprint(optimizer)
    parameter.square().sum().backward()
    assert optimizer_fingerprint(optimizer) == before
    optimizer.step()
    assert optimizer_fingerprint(optimizer)["sha256"] != before["sha256"]


def test_fingerprint_uses_local_dtensor_shard(tmp_path):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    from verl.experimental.deepseek_v4_batch_invariant.grpo_audit import optimizer_fingerprint

    torch.distributed.init_process_group("gloo", init_method=f"file://{tmp_path / 'dist'}", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        parameter = torch.nn.Parameter(distribute_tensor(torch.ones(256), mesh, [Shard(0)]))
        optimizer = torch.optim.AdamW([parameter], lr=0.01)
        before = optimizer_fingerprint(optimizer)
        parameter.square().sum().backward()
        optimizer.step()
        assert optimizer_fingerprint(optimizer)["sha256"] != before["sha256"]
    finally:
        torch.distributed.destroy_process_group()
