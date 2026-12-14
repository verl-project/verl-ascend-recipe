import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "dapo_predictor" / "run_ews.sh"
REQUIRED_PATHS = ("MODEL_PATH", "TRAIN_FILE", "TEST_FILE", "OUTPUT_DIR")


def run_launcher(tmp_path, overrides=None, missing=()):
    capture = tmp_path / "called"
    python = tmp_path / "mock-python"
    checkout = tmp_path / "checkout"
    config = checkout / "recipe" / "dapo" / "config" / "dapo_trainer.yaml"
    config.parent.mkdir(parents=True)
    config.touch()
    python.write_text(f"#!/bin/sh\nprintf called > {capture}\n", encoding="utf-8")
    python.chmod(0o755)
    env = os.environ.copy()
    for key in REQUIRED_PATHS:
        env.pop(key, None)
    env.update(
        {
            "MODEL_PATH": "/models/test-model",
            "TRAIN_FILE": "/data/train.parquet",
            "TEST_FILE": "/data/test.parquet",
            "OUTPUT_DIR": "/output/checkpoints",
            "PYTHON": str(python),
        }
    )
    for key in missing:
        env.pop(key, None)
    if overrides:
        env.update(overrides)
    result = subprocess.run(["bash", str(SCRIPT)], cwd=checkout, env=env, text=True, capture_output=True)
    return result, capture


@pytest.mark.parametrize("missing", REQUIRED_PATHS)
def test_missing_required_path_stops_before_training(tmp_path, missing):
    result, capture = run_launcher(tmp_path, missing=(missing,))

    assert result.returncode != 0
    assert f"Set {missing}" in result.stderr
    assert not capture.exists()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"NPU_COUNT": "0", "TP_SIZE": "1"}, "NPU_COUNT and TP_SIZE must be positive"),
        ({"NPU_COUNT": "4", "TP_SIZE": "0"}, "NPU_COUNT and TP_SIZE must be positive"),
        ({"NPU_COUNT": "6", "TP_SIZE": "4"}, "TP_SIZE must divide NPU_COUNT"),
        ({"NPU_COUNT": "two", "TP_SIZE": "1"}, "NPU_COUNT and TP_SIZE must be positive"),
    ],
)
def test_invalid_device_and_parallel_sizes_stop_before_training(tmp_path, overrides, message):
    result, capture = run_launcher(tmp_path, overrides=overrides)

    assert result.returncode == 2
    assert message in result.stderr
    assert not capture.exists()


def test_unknown_backend_stops_before_training(tmp_path):
    result, capture = run_launcher(tmp_path, overrides={"BACKEND": "unknown"})

    assert result.returncode == 2
    assert "BACKEND must be linear_listmle or censored_lognormal" in result.stderr
    assert not capture.exists()
