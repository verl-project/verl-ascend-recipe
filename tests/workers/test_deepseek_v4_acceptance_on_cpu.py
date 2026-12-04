# Copyright 2026 The verl contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

import json
from pathlib import Path

import pytest


def receipts(run, steps=2, tokens=1):
    def save(name, value):
        (run / name).write_text(json.dumps(value))

    for kind in ("training", "inference"):
        (run / f"{kind}-exit-code").write_text("0")
    save("training-complete.json", {"steps": steps})
    for version in range(steps + 1):
        sample = {"tokens": [42] * tokens, "logprobs": [-1.0] * tokens}
        save(
            f"rollout-v{version}.json",
            {
                "checks": [
                    {"valid": tokens, "finite": True, "same_tokens": True, "batch_mismatch": 0, "pd_mismatch": 0}
                ],
                "single": [sample],
                "mixed": [sample],
                "prefill": [[-1.0] * tokens],
            },
        )
        save(f"sync-v{version}.json", [{"version": version, "tensors": 3176, "hc_head_sha256": str(version)}])
    for rank in range(8):
        rows = [
            {
                "version": v,
                "case": 0,
                "phase": phase,
                "finite": True,
                "mismatch": 0,
                "max_abs": 0,
                "valid": tokens,
                "logprobs": [-1.0] * tokens,
            }
            for v in range(steps + 1)
            for phase in ("recompute", "gradient_forward")
        ]
        rows += [
            {
                "version": v,
                "phase": "optimizer_step",
                "grad_norm": 1.0,
                "hc_head_elements_changed": 1 if rank < 4 else 0,
            }
            for v in range(1, steps + 1)
        ]
        save(f"result-rank{rank}.json", rows)


@pytest.mark.parametrize(
    "corruption", [None, "empty", "rank_grad", "rank_weight", "raw_bits", "missing_phase", "failed_exit"]
)
def test_acceptance_rechecks_receipts(tmp_path, monkeypatch, corruption):
    scripts = Path(__file__).resolve().parents[2] / "examples/ascend_extras/deepseek_v4_diff0"
    monkeypatch.syspath_prepend(str(scripts))
    from verify import verify

    receipts(tmp_path)
    if corruption == "empty":
        for version in range(3):
            p = tmp_path / f"rollout-v{version}.json"
            p.write_text(json.dumps({k: [] for k in ("checks", "single", "mixed", "prefill")}))
        for rank in range(8):
            p = tmp_path / f"result-rank{rank}.json"
            p.write_text(json.dumps([r for r in json.loads(p.read_text()) if r["phase"] == "optimizer_step"]))
    elif corruption in ("rank_grad", "rank_weight", "raw_bits", "missing_phase"):
        p = tmp_path / "result-rank2.json"
        rows = json.loads(p.read_text())
        if corruption == "rank_grad":
            rows[-1]["grad_norm"] = 0
        elif corruption == "rank_weight":
            rows[-1]["hc_head_elements_changed"] = 0
        elif corruption == "raw_bits":
            rows[0]["logprobs"] = [-1.0000001192092896]
        else:
            rows.pop(0)
        p.write_text(json.dumps(rows))
    elif corruption == "failed_exit":
        (tmp_path / "training-exit-code").write_text("1")
    if corruption:
        with pytest.raises(AssertionError):
            verify(tmp_path)
    else:
        verify(tmp_path)
    assert json.loads((tmp_path / "acceptance.json").read_text())["passed"] is (corruption is None)


@pytest.mark.parametrize("corruption", [None, "short_response", "missing_last_update"])
def test_twenty_step_receipts(tmp_path, monkeypatch, corruption):
    scripts = Path(__file__).resolve().parents[2] / "examples/ascend_extras/deepseek_v4_diff0"
    monkeypatch.syspath_prepend(str(scripts))
    from verify import verify

    receipts(tmp_path, steps=20, tokens=8192)
    config = {"steps": 20, "response_tokens": 8192}
    if corruption == "short_response":
        config["response_tokens"] = 8193
    elif corruption == "missing_last_update":
        p = tmp_path / "result-rank7.json"
        rows = json.loads(p.read_text())
        rows.pop()
        p.write_text(json.dumps(rows))
    (tmp_path / "experiment-config.json").write_text(json.dumps(config))
    if corruption:
        with pytest.raises(AssertionError):
            verify(tmp_path)
    else:
        verify(tmp_path)
        result = json.loads((tmp_path / "acceptance.json").read_text())
        assert result["versions"] == 21
        assert result["valid_tokens_per_path"] == 21 * 8192


def test_long_run_configuration(monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "examples/ascend_extras/deepseek_v4_diff0"
    monkeypatch.syspath_prepend(str(scripts))
    from support import experiment_config

    monkeypatch.setenv("DIFF0_STEPS", "20")
    monkeypatch.setenv("DIFF0_RESPONSE_TOKENS", "8192")
    monkeypatch.setenv("DIFF0_LENGTHS", "129,65")
    assert experiment_config() == {"steps": 20, "response_tokens": 8192, "lengths": [129, 65]}
    monkeypatch.setenv("DIFF0_STEPS", "0")
    with pytest.raises(ValueError):
        experiment_config()
