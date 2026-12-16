"""Match fixed workloads on the same TP groups, crossing over the execution order."""

import json
import statistics
import sys
from pathlib import Path


def read(root, arm):
    data = {}
    for group in (0, 4):
        path = root / f"{arm}-{group}" / "measurements.jsonl"
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["warmup"]:
                continue
            k = (group, row["requests"], row["repeat"])
            if k in data or row["input_length"] != 1024 or row["output_length"] != 2048:
                raise ValueError((path, k))
            data[k] = row
    return data


def main(root):
    base, alternative = [read(root, arm) for arm in ("native", "aligned")]
    expected = {(g, b, i) for g in (0, 4) for b in (32, 40, 64) for i in range(1, 4)}
    if set(base) != expected or set(alternative) != expected:
        raise ValueError("Incomplete comparison")
    for k in expected:
        if base[k]["prompt_sha256"] != alternative[k]["prompt_sha256"]:
            raise ValueError(f"Mismatched prompts {k}")
    rows = []
    for batch in [40, 32, 64]:
        keys = sorted(k for k in expected if k[1] == batch)
        a, b = [[arm[k]["duration_s"] for k in keys] for arm in (base, alternative)]
        ratios = [y / x for x, y in zip(a, b, strict=True)]
        rows.append(
            dict(
                requests=batch,
                native_s=statistics.mean(a),
                aligned_s=statistics.mean(b),
                delta_pct=100 * (sum(b) / sum(a) - 1),
                median_pair_delta_pct=100 * (statistics.median(ratios) - 1),
                per_group_delta_pct=[100 * (sum(b[j : j + 3]) / sum(a[j : j + 3]) - 1) for j in (0, 3)],
                native_tokens_s=batch * 2048 / statistics.mean(a),
                aligned_tokens_s=batch * 2048 / statistics.mean(b),
            )
        )
    report = dict(
        warmup_excluded=True,
        paired_replicas=2,
        repeats=3,
        results=rows,
        no_mean_regression=all(row["delta_pct"] <= 0 for row in rows),
    )
    (root / "fixed.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
