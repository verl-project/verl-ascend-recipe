# SPDX-License-Identifier: Apache-2.0
"""Recount raw FP32 differences in a single trusted, local 6645 evidence directory."""

import argparse
import json
from pathlib import Path

import torch


def summarize(directory: Path, steps: int) -> dict:
    if steps < 1:
        raise ValueError("Expected a positive training step count")
    summary = {}
    old_steps = set()
    for phase in ("old", "update"):
        total = bad = count = 0
        peak = 0.0
        for path in sorted(directory.glob(f"{phase}-*.pt")):
            item = torch.load(path, weights_only=True, map_location="cpu")
            if item["phase"] != phase:
                raise ValueError(f"Incorrect phase in {path}")
            local_total = local_bad = 0
            for row in item["rows"]:
                a, b = row["base"], row["independent"]
                if a.dtype != torch.float32 or b.dtype != torch.float32 or a.shape != b.shape or a.ndim != 1:
                    raise ValueError(f"Invalid FP32 pair in {path}")
                if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
                    raise ValueError(f"Non-finite values in {path}")
                local_total += a.numel()
                local_bad += int((a.view(torch.int32) != b.view(torch.int32)).sum())
                if a.numel():
                    peak = max(peak, float((a - b).abs().max()))
            if (local_total, local_bad) != (item["total"], item["bad"]):
                raise ValueError(f"Inconsistent counts in {path}")
            if phase == "old" and local_total:
                old_steps.add(item["step"])
            count += 1
            total += local_total
            bad += local_bad
        if not total:
            raise ValueError(f"No valid {phase} tokens in {directory}")
        summary[phase] = {"files": count, "tokens": total, "bad": bad, "ratio": bad / total, "max_abs_diff": peak}
    if old_steps != set(range(1, steps + 1)):
        raise ValueError(f"Expected old steps 1..{steps}, got {sorted(old_steps)}")
    if summary["old"]["tokens"] != summary["update"]["tokens"]:
        raise ValueError(f"Different old/update token counts for the single-epoch example: {summary}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    result = summarize(args.directory, args.steps)
    report = json.dumps(result, indent=2)
    print(report)
    (args.directory / "summary.json").write_text(report + "\n")
    if any(row["bad"] for row in result.values()):
        raise SystemExit("FP32 mismatches detected")
