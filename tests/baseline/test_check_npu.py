"""Exercise the command that checks Ascend nightly training logs against a recipe baseline."""

import subprocess
import sys
from pathlib import Path

import pytest

CHECKER = Path(__file__).resolve().parents[2] / "baseline" / "check_npu.py"
MEMORY = "actor/perf/max_memory_allocated_gb"
THROUGHPUT = "perf/throughput"
STEP_TIME = "timing_s/step"
REWARD = "critic/rewards/mean"
ROLLOUT_DIFF = "training/rollout_probs_diff_mean"
BASELINE = {MEMORY: 10, THROUGHPUT: 100, STEP_TIME: 20, REWARD: 0.5, ROLLOUT_DIFF: 0.004}


def step_line(step, metrics):
    return f"step:{step} - " + " - ".join(f"{key}:{value}" for key, value in metrics.items())


def run_checker(tmp_path, lines, baseline=BASELINE):
    log = tmp_path / "train.log"
    log.write_text("\n".join(lines), encoding="utf-8")
    base = tmp_path / "baseline.txt"
    base.write_text("\n".join(f"{key}: {value}" for key, value in baseline.items()), encoding="utf-8")
    return subprocess.run([sys.executable, CHECKER, "--log", log, "--base", base], capture_output=True, text=True)


def test_averages_steps_5_through_14_and_reads_memory_at_last_step(tmp_path):
    # The ten rewards inside the window average to 0.5. Dropping either endpoint
    # or including either outside step pushes the average beyond the tolerance.
    rewards = [2, 1, *([0.375] * 8), 1, 2]
    lines = [step_line(step, BASELINE | {REWARD: value, MEMORY: 20}) for step, value in enumerate(rewards, start=4)]
    lines[-1] = step_line(15, BASELINE | {REWARD: 2})
    result = run_checker(tmp_path, lines)
    assert result.returncode == 0, result.stderr

    lines[-1] = step_line(15, BASELINE | {REWARD: 2, MEMORY: 12})
    result = run_checker(tmp_path, lines)
    assert result.returncode != 0
    assert MEMORY in result.stderr


def test_accepts_legacy_memory_key_and_scientific_notation(tmp_path):
    baseline = BASELINE.copy()
    baseline["perf/max_memory_allocated_gb"] = baseline.pop(MEMORY)
    baseline[ROLLOUT_DIFF] = "np.float64(4e-3)"
    metrics = BASELINE | {THROUGHPUT: "1E+2", ROLLOUT_DIFF: "np.float64(4.1e-3)"}
    result = run_checker(tmp_path, [step_line(5, metrics)], baseline)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({MEMORY: 11, THROUGHPUT: 95, STEP_TIME: 21}, id="at-regression-limits"),
        pytest.param({MEMORY: 8, THROUGHPUT: 110, STEP_TIME: 18}, id="improved-performance"),
        pytest.param({REWARD: 0.54, ROLLOUT_DIFF: 0.00384}, id="within-accuracy-tolerances"),
    ],
)
def test_accepts_metrics_within_tolerance(tmp_path, changes):
    result = run_checker(tmp_path, [step_line(5, BASELINE | changes)])
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({MEMORY: 11.1, THROUGHPUT: 94, STEP_TIME: 21.1}, id="multiple-performance-regressions"),
        pytest.param({REWARD: 0.44, ROLLOUT_DIFF: 0.00376}, id="accuracy-below-baseline"),
        pytest.param({REWARD: 0.56, ROLLOUT_DIFF: 0.00424}, id="accuracy-above-baseline"),
    ],
)
def test_reports_each_out_of_tolerance_metric(tmp_path, changes):
    result = run_checker(tmp_path, [step_line(5, BASELINE | changes)])
    assert result.returncode != 0
    for metric in changes:
        assert metric in result.stderr
    for metric in BASELINE.keys() - changes.keys():
        assert metric not in result.stderr


@pytest.mark.parametrize(
    ("lines", "expected_error"),
    [
        (["training started"], "无有效step"),
        ([step_line(4, BASELINE)], "无5~14步数据"),
        ([step_line(5, {k: v for k, v in BASELINE.items() if k != REWARD})], REWARD),
        ([step_line(5, BASELINE), step_line(15, {THROUGHPUT: 100})], MEMORY),
    ],
    ids=["no-steps", "outside-window", "missing-window-metric", "missing-final-memory"],
)
def test_rejects_incomplete_logs(tmp_path, lines, expected_error):
    result = run_checker(tmp_path, lines)
    assert result.returncode != 0
    assert expected_error in result.stderr


def test_rejects_baseline_missing_a_required_metric(tmp_path):
    baseline = BASELINE.copy()
    del baseline[ROLLOUT_DIFF]
    result = run_checker(tmp_path, [step_line(5, BASELINE)], baseline)
    assert result.returncode != 0
    assert ROLLOUT_DIFF in result.stderr
