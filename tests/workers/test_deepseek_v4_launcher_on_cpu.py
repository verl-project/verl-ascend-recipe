# Copyright 2026 The verl contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

import importlib.util
import subprocess
import sys
from pathlib import Path

import psutil
import pytest


def test_failed_worker_stops_peer_and_does_not_run_acceptance(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "examples/ascend_extras/deepseek_v4_diff0"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("deepseek_v4_test_launcher", scripts / "run.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    proxy = tmp_path / "proxy4"
    proxy.mkdir()
    for name in ("config.json", "model.safetensors.index.json"):
        (proxy / name).write_text("{}")
    monkeypatch.setenv("DIFF0_ROOT", str(tmp_path))
    monkeypatch.setenv("DIFF0_RUN", "worker-failure")
    monkeypatch.setenv("FSDPTURBO_ROOT", str(tmp_path))
    monkeypatch.delenv("TRAIN_DEVICES", raising=False)
    monkeypatch.delenv("ROLLOUT_DEVICE", raising=False)
    monkeypatch.setattr(
        launcher.subprocess, "check_output", lambda args, **kw: "fixture-head" if kw.get("text") else b""
    )
    original_popen = subprocess.Popen
    children = []
    grandchild_pid = tmp_path / "detached.pid"

    def start_fixture(command, **kwargs):
        # Real OS child processes, without loading a model or occupying an NPU.
        is_rollout = command[-1].endswith("rollout.py")
        code = (
            "import time; time.sleep(0.1); raise SystemExit(7)"
            if is_rollout
            else (
                "import subprocess,sys,time; "
                "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],start_new_session=True); "
                f"open({str(grandchild_pid)!r},'w').write(str(p.pid)); time.sleep(60)"
            )
        )
        child = original_popen([sys.executable, "-c", code], **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(launcher.subprocess, "Popen", start_fixture)
    monkeypatch.setattr(launcher, "verify", lambda _: pytest.fail("A failed worker must not reach acceptance"))
    with pytest.raises(RuntimeError, match="inference failed"):
        launcher.main()
    assert len(children) == 2
    assert all(child.poll() is not None for child in children)
    assert grandchild_pid.exists()
    pid = int(grandchild_pid.read_text())
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    assert (tmp_path / "runs/worker-failure/inference-exit-code").read_text().strip() == "7"
    assert not (tmp_path / "runs/worker-failure/acceptance.json").exists()


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ([1.0], [1.0], True),
        ([1.0], [1.0000001192092896], False),
        ([0.0], [-0.0], False),
        ([float("nan")], [float("nan")], False),
        ([float("inf")], [float("inf")], False),
        ([], [], False),
        ([1.0], [1.0, 1.0], False),
    ],
)
def test_receipt_comparison_preserves_bits_and_rejects_empty_or_nonfinite(left, right, expected, monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "examples/ascend_extras/deepseek_v4_diff0"
    monkeypatch.syspath_prepend(str(scripts))
    from verify import bitwise_equal_f32

    assert bitwise_equal_f32(left, right) is expected
