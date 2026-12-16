"""Extract time boundaries and sample counts from verl console metrics."""

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path


def read_log(path):
    result = {}
    for line in path.open(errors="replace"):
        if "timing_s/step" not in line and "val-core/" not in line:
            continue
        line = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", line)
        pairs = re.findall(r"(?:^|[\s,])([\w./@-]+):\s*([-+.0-9eE]+)(?=$|[\s,])", line)
        data = {k: float(v) for k, v in pairs}
        step = data.get("step", data.get("training/global_step"))
        if step is not None:
            result.setdefault(int(step), {}).update(data)
    return result


def summarize(path):
    steps = read_log(path / "stdout.log")
    rows = []
    for i, data in sorted(steps.items()):
        row = dict(step=i)
        keys = [
            "timing_s/" + k
            for k in ("step", "gen", "rollout", "old_log_prob", "ref", "update_actor", "update_weights", "testing")
        ]
        keys += [
            "critic/rewards/mean",
            "critic/score/mean",
            "actor/grad_norm",
            "perf/throughput",
            "response_length/mean",
            "response_length/clip_ratio",
            "prompt_length/mean",
        ]
        keys += [k for k in data if k.startswith("val-core/") or "logprob" in k or "log_prob_diff" in k]
        row.update({k: data[k] for k in keys if k in data})
        if "timing_s/gen" in data and data["timing_s/gen"] > 0:
            if "response_length/mean" in data:
                row["output_tokens_s"] = data["response_length/mean"] * 80 / data["timing_s/gen"]
            if "timing_s/update_actor" in data:
                row["actor_gen_ratio"] = data["timing_s/update_actor"] / data["timing_s/gen"]
        rows.append(row)
    if not rows:
        print(path.name, "no complete steps")
        return
    with (path / "metrics.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    (path / "steps.json").write_text(json.dumps(steps, indent=2))
    warm = [row for row in rows if row["step"] > 1 and "timing_s/step" in row and not row.get("timing_s/testing")]
    print(path.name, "last", rows[-1])
    if warm:
        stats = {}
        for key in warm[-1]:
            series = [row[key] for row in warm if key in row and math.isfinite(row[key])]
            if key != "step" and series:
                stats[key] = dict(
                    mean=statistics.mean(series),
                    median=statistics.median(series),
                    stdev=statistics.stdev(series) if len(series) > 1 else None,
                )
        summary = dict(steps=[row["step"] for row in warm], metrics=stats)
        (path / "steady.json").write_text(json.dumps(summary, indent=2))
        print("steady means", {k: round(v["mean"], 4) for k, v in stats.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    for run in parser.parse_args().runs:
        summarize(run)
