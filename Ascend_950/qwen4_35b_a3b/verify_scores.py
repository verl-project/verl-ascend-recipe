"""Check both Qwen4 log-probability comparisons on CPU using the pinned verl evidence format."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch


def verify(directory: Path, steps: int, responses_per_step: int = 80) -> int:
    """Require full old-policy step coverage and matching update score sequences."""
    if steps < 1 or responses_per_step < 1:
        raise ValueError("Expected positive step and response counts")
    coverage = Counter()
    scores = Counter()
    tokens = Counter()
    for phase in ("old", "update"):
        for path in sorted(directory.glob(f"{phase}-*.pt")):
            record = torch.load(path, map_location="cpu", weights_only=True)
            if record["phase"] != phase or not record["rows"]:
                raise ValueError(f"Unexpected phase or empty record in {path}")
            total = 0
            for row in record["rows"]:
                base, independent = row["base"], row["independent"]
                if base.shape != independent.shape or base.ndim != 1 or not base.numel():
                    raise ValueError(f"Invalid response shape in {path}")
                for tensor in (base, independent):
                    if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                        raise ValueError(f"Expected finite FP32 scores in {path}")
                if not torch.equal(base.contiguous().view(torch.int32), independent.contiguous().view(torch.int32)):
                    raise ValueError(f"Bitwise log-probability mismatch in {path}")
                total += base.numel()
                # Update shards can be reordered and carry no step or token IDs.
                # Match the old-policy score sequences, preserving duplicate counts.
                old = independent if phase == "old" else base
                positions = row["positions"]
                if positions.shape != old.shape or positions.dtype != torch.int64:
                    raise ValueError(f"Invalid mask positions in {path}")
                if positions[0] < 0 or not (positions[1:] > positions[:-1]).all():
                    raise ValueError(f"Unordered mask positions in {path}")
                digest = sha256(positions.contiguous().numpy().tobytes())
                digest.update(old.contiguous().numpy().tobytes())
                key = digest.digest()
                scores[key] += 1 if phase == "old" else -1
            if total != record["total"] or record["bad"] != 0:
                raise ValueError(f"Inconsistent capture counters in {path}")
            tokens[phase] += total
            if phase == "old":
                coverage[record["step"]] += len(record["rows"])

    if coverage != Counter(dict.fromkeys(range(1, steps + 1), responses_per_step)):
        raise ValueError(f"Expected {responses_per_step} old-policy responses per step, got {dict(coverage)}")
    if tokens["update"] != tokens["old"] or any(scores.values()):
        raise ValueError("Update records do not cover the same old-policy score sequences")
    return tokens["old"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    count = verify(args.directory, args.steps)
    print(f"rollout vs old policy: 0/{count} mismatches")
    print(f"old policy vs actor forward: 0/{count} mismatches")
