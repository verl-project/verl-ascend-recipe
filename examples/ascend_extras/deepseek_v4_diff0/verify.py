"""Fail-closed acceptance for the real-engine two-update run."""

import argparse
import json
import math
import struct
from pathlib import Path


def bitwise_equal_f32(left, right):
    if not left or len(left) != len(right):
        return False
    if not all(math.isfinite(x) for x in [*left, *right]):
        return False
    return all(struct.pack("!f", a) == struct.pack("!f", b) for a, b in zip(left, right, strict=True))


def verify(run):
    config_path = run / "experiment-config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {"steps": 2}
    steps_expected = config["steps"]
    errors = []
    valid = 0
    digests = []
    updates = []
    references = {}
    for kind in ("training", "inference"):
        f = run / f"{kind}-exit-code"
        if not f.exists() or f.read_text().strip() != "0":
            errors.append(f"{kind} did not exit successfully")
    complete = run / "training-complete.json"
    if not complete.exists() or json.loads(complete.read_text()).get("steps") != steps_expected:
        errors.append("missing expected optimizer-step completion")
    for version in range(steps_expected + 1):
        rollout = json.loads((run / f"rollout-v{version}.json").read_text())
        references[version] = rollout
        if "lengths" in config and [row["length"] for row in rollout["checks"]] != config["lengths"]:
            errors.append(f"inference v{version}: unexpected prompt matrix")
        if not rollout["checks"]:
            errors.append(f"inference v{version}: empty case matrix")
        for case, (row, single, mixed, prefill) in enumerate(
            zip(rollout["checks"], rollout["single"], rollout["mixed"], rollout["prefill"], strict=True)
        ):
            count = len(single["tokens"])
            valid += count
            if "response_tokens" in config and count != config["response_tokens"]:
                errors.append(f"inference v{version} case {case}: truncated response")
            if (
                count <= 0
                or count != row["valid"]
                or count != len(single["logprobs"])
                or single["tokens"] != mixed["tokens"]
                or not bitwise_equal_f32(single["logprobs"], mixed["logprobs"])
                or not bitwise_equal_f32(single["logprobs"], prefill)
                or not row["finite"]
                or not row["same_tokens"]
                or row["batch_mismatch"]
                or row["pd_mismatch"]
            ):
                errors.append(f"inference v{version} case {case}: invalid raw receipt")
        sync = json.loads((run / f"sync-v{version}.json").read_text())[0]
        if sync["version"] != version or sync["tensors"] != 3176:
            errors.append(f"incomplete sync v{version}")
        digests.append(sync["hc_head_sha256"])
    if len(set(digests)) != steps_expected + 1:
        errors.append("weight digests did not change at every update")
    for rank in range(8):
        rows = json.loads((run / f"result-rank{rank}.json").read_text())
        checks = [x for x in rows if x["phase"] in ("recompute", "gradient_forward")]
        expected = {
            (v, c, p)
            for v in range(steps_expected + 1)
            for c in range(len(json.loads((run / f"rollout-v{v}.json").read_text())["checks"]))
            for p in ("recompute", "gradient_forward")
        }
        if len(checks) != len(expected) or {(x["version"], x["case"], x["phase"]) for x in checks} != expected:
            errors.append(f"rank {rank}: missing phases")
        for x in checks:
            ref = references[x["version"]]["single"][x["case"]]["logprobs"]
            if (
                not x["finite"]
                or x["mismatch"]
                or x["max_abs"] != 0
                or x["valid"] != len(ref)
                or not bitwise_equal_f32(x["logprobs"], ref)
            ):
                errors.append(f"rank {rank}: invalid raw logprob comparison")
        steps = [x for x in rows if x["phase"] == "optimizer_step"]
        if [x["version"] for x in steps] != list(range(1, steps_expected + 1)):
            errors.append(f"rank {rank}: missing updates")
        for step in steps:
            if not 0 < step["grad_norm"] < float("inf") or (rank < 4 and step["hc_head_elements_changed"] <= 0):
                errors.append(f"rank {rank}: invalid optimizer update")
        if rank == 0:
            updates = steps
    if any(x["hc_head_elements_changed"] <= 0 or not 0 < x["grad_norm"] < float("inf") for x in updates):
        errors.append("invalid optimizer update")
    result = dict(
        passed=not errors,
        errors=errors,
        valid_tokens_per_path=valid,
        training_ranks=8,
        versions=steps_expected + 1,
        optimizer_steps=updates,
        weight_digests=digests,
        scope="4-layer BF16 TP1/EP1/SP1; controlled NLL numerical fixture; no quality/performance claim",
    )
    (run / "acceptance.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    assert not errors, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    verify(parser.parse_args().run)
