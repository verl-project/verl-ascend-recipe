import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "mopd" / "run_qwen3_06b_mopd_fsdp_npu.sh"
pytestmark = pytest.mark.skipif(not shutil.which("bash"), reason="the launcher requires Bash")


def launch(tmp_path, **overrides):
    # Capture the actual trainer arguments without starting a model or requiring NPUs.
    python = tmp_path / "python3"
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    python.chmod(0o755)
    return subprocess.run(
        [shutil.which("bash"), SCRIPT],
        env={"HOME": str(tmp_path), "PATH": str(tmp_path), **overrides},
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("overrides", "nodes", "per_node"),
    [
        ({}, 1, 2),
        ({"TEACHER_NNODES": "2"}, 2, 1),
        ({"TEACHER_NNODES": "2", "TEACHER_TP": "2", "TEACHER_NUM_REPLICAS_MATH": "3"}, 2, 4),
    ],
)
def test_teacher_pool(tmp_path, overrides, nodes, per_node):
    result = launch(tmp_path, **overrides)
    assert result.returncode == 0, result.stderr
    args = result.stdout.splitlines()
    assert args[:2] == ["-m", "verl.trainer.main_ppo"]
    assert f"distillation.nnodes={nodes}" in args
    assert f"distillation.n_gpus_per_node={per_node}" in args
    assert "+distillation.teacher_models.gsm8k.num_replicas=1" in args
    assert f"+distillation.teacher_models.math.num_replicas={overrides.get('TEACHER_NUM_REPLICAS_MATH', '1')}" in args
    total = nodes * per_node
    assert f"Student NPUs=2; teacher NPUs={total}; total={2 + total}" in result.stderr.splitlines()


def test_uneven_teacher_pool_fails_before_launch(tmp_path):
    result = launch(tmp_path, TEACHER_NNODES="3")
    assert result.returncode == 2
    assert "TEACHER_NNODES must divide" in result.stderr
    assert not result.stdout
