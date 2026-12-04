"""Fail-closed acceptance of native GRPO receipts, including the final policy."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def verify(root, updates=20, ranks=16):
    receipts = [json.loads(path.read_text()) for path in Path(root).glob("*.json")]
    expected_steps = set(range(1, updates + 2))
    phases = {}
    for receipt in receipts:
        phases.setdefault(receipt["phase"], []).append(receipt)
    recompute = phases.get("recompute", [])
    gradients = phases.get("gradient_forward", [])
    assert Counter(row["step"] for row in recompute) == Counter({step: 1 for step in expected_steps}), (
        "Missing or duplicate policy recomputation"
    )
    assert set(row["step"] for row in gradients) == expected_steps, "Missing gradient forward policy version"
    for row in recompute + gradients:
        assert row["finite"] and row["mismatch"] == 0 and row["valid"] > 0, f"Nonzero or invalid diff: {row}"
    per_step = []
    for step in sorted(expected_steps):
        ref = next(row for row in recompute if row["step"] == step)
        grad = [row for row in gradients if row["step"] == step]
        assert sum(row["valid"] for row in grad) == ref["valid"], f"Gradient token coverage mismatch at {step}"
        per_step.append(dict(step=step, policy_version=step - 1, valid_tokens=ref["valid"], mismatch=0))
    optimizer = phases.get("optimizer", [])
    expected_updates = Counter({(step, rank): 1 for step in range(1, updates + 1) for rank in range(ranks)})
    assert Counter((row["step"], row["rank"]) for row in optimizer) == expected_updates, (
        "Optimizer step/rank coverage mismatch"
    )
    for row in optimizer:
        assert math.isfinite(row["grad_norm"]) and row["grad_norm"] > 0 and row["changed"], (
            f"Invalid optimizer update: {row}"
        )
        assert row["before"]["sha256"] != row["after"]["sha256"], "Unchanged sampled parameters"
    final = phases.get("final_backward", [])
    assert Counter((row["step"], row["rank"]) for row in final) == Counter(
        {(updates + 1, rank): 1 for rank in range(ranks)}
    ), "Missing final backward verification"
    assert all(row["optimizer_update"] is False for row in final), "Final verification updated weights"
    completed = phases.get("final_policy", [])
    assert len(completed) == 1 and completed[0]["optimizer_updates"] == updates, "Final policy verification incomplete"
    advantages = phases.get("advantages", [])
    assert Counter(row["step"] for row in advantages) == Counter({step: 1 for step in expected_steps}), (
        "Missing reward/advantage receipts"
    )
    lengths = [length for row in advantages for length in row["response_lengths"]]
    assert lengths and min(lengths) > 0 and max(lengths) <= 4096
    assert all(row["nonzero_advantages"] > 0 for row in advantages)
    return dict(
        passed=True,
        optimizer_updates=updates,
        ranks=ranks,
        policies=len(per_step),
        per_step=per_step,
        response_limit=4096,
        actual_response_min=min(lengths),
        actual_response_max=max(lengths),
        responses_at_limit=sum(length == 4096 for length in lengths),
        reward_batches=advantages,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audit_dir", type=Path)
    args = parser.parse_args()
    report = verify(args.audit_dir)
    (args.audit_dir.parent / "acceptance.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps({key: value for key, value in report.items() if key not in ("per_step", "reward_batches")}, indent=2)
    )
