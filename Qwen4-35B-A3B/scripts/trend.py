"""Summarize DAPO rewards across complete training windows."""

import argparse
import json
import math
import statistics
from pathlib import Path


def summarize(root, steps=100, every=10):
    data = json.loads((root / "steps.json").read_text())
    if steps < 2 or every < 1 or steps % every:
        raise ValueError("Use complete reward windows and at least two steps")
    train = [data[str(i)]["critic/rewards/mean"] for i in range(1, steps + 1)]
    if not all(math.isfinite(x) for x in train):
        raise ValueError("Non-finite training reward")
    bins = [statistics.mean(train[i : i + every]) for i in range(0, steps, every)]
    report = dict(
        training_steps=steps,
        window=every,
        dapo_window_means=bins,
        dapo_last_minus_first=bins[-1] - bins[0],
        dapo_slope_per_step=statistics.linear_regression(range(1, steps + 1), train).slope,
    )
    (root / "reward_trend.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--steps", type=int, default=80)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run, steps=args.steps), indent=2))
