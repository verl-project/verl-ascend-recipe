#!/usr/bin/env python3
"""Plot training curves from verl metrics.jsonl for the Qwen3-8B PrefixGrouper run."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_metrics(path: Path):
    rows = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            data = rec.get("data", rec)
            if "step" in rec:
                step = rec["step"]
            elif "training/global_step" in data:
                step = data["training/global_step"]
            else:
                continue
            rows.append((int(step), data))
    return rows


def series(rows, key):
    out = [(s, d[key]) for s, d in rows if key in d]
    return sorted(out)


def smooth_series(data, window):
    if window <= 1 or len(data) <= window:
        return data
    smoothed = []
    for i in range(len(data)):
        lo = max(0, i - window + 1)
        values = data[lo : i + 1]
        smoothed.append((data[i][0], sum(v for _, v in values) / len(values)))
    return smoothed


def plot_panel(ax, data, title, ylabel, color="tab:blue", baseline_data=None, hline=None):
    if not data and not baseline_data:
        ax.set_title(title + " (no data)")
        return
    if data:
        steps, values = zip(*data)
        ax.plot(steps, values, marker="o", markersize=3, linewidth=1.5, color=color, label="prefix grouper")
    if baseline_data:
        steps, values = zip(*baseline_data)
        ax.plot(steps, values, linestyle="--", linewidth=1.3, color=color, alpha=0.65, label="baseline")
    if hline is not None:
        ax.axhline(hline, linestyle=":", color="gray", linewidth=1.0)
        ax.text(0.01, 0.03, f"{hline:g} target", transform=ax.transAxes, color="gray", fontsize=8)
    ax.set_title(title)
    ax.set_xlabel("step")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if data and baseline_data:
        ax.legend(fontsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("metrics", type=Path, help="Path to metrics.jsonl")
    ap.add_argument("--baseline", type=Path, default=None, help="Optional baseline metrics.jsonl to overlay")
    ap.add_argument("--out", type=Path, default=None, help="Output PNG path")
    ap.add_argument("--smooth", type=int, default=1, help="Moving average window")
    args = ap.parse_args()

    rows = load_metrics(args.metrics)
    if not rows:
        raise SystemExit(f"No metrics found in {args.metrics}")
    baseline_rows = load_metrics(args.baseline) if args.baseline else []

    panels = [
        ("critic/rewards/mean", "Mean reward", "reward", "tab:green", None),
        ("val-core/openai/gsm8k/acc/mean@1", "GSM8K validation accuracy", "accuracy", "tab:blue", None),
        ("perf/throughput", "Throughput (tokens/s)", "tokens/s", "tab:orange", 100),
        ("actor/loss", "Actor loss", "loss", "tab:red", None),
        ("actor/entropy", "Actor entropy", "entropy", "tab:purple", None),
        ("actor/kl_loss", "KL loss", "loss", "tab:pink", None),
        ("response_length/mean", "Mean response length", "tokens", "tab:cyan", None),
        ("actor/grad_norm", "Actor grad norm", "norm", "tab:brown", None),
    ]

    fig, axes = plt.subplots(4, 2, figsize=(14, 16))
    for ax, (key, title, ylabel, color, hline) in zip(axes.flat, panels):
        data = smooth_series(series(rows, key), args.smooth)
        baseline_data = smooth_series(series(baseline_rows, key), args.smooth)
        plot_panel(ax, data, title, ylabel, color, baseline_data=baseline_data, hline=hline)

    fig.suptitle("Qwen3-8B PrefixGrouper (Ascend Megatron) training curves", fontsize=14)
    fig.tight_layout()
    out = args.out or args.metrics.with_name("training_curves.png")
    fig.savefig(out, dpi=150)
    print(f"Saved {out} ({len(rows)} steps)")


if __name__ == "__main__":
    main()
