import argparse
import csv
import json
from pathlib import Path

from ..config import GIB
from . import RLMemoryEstimator, load_rl_config


def main():
    p = argparse.ArgumentParser(description="verl RL workflow memory simulator")
    p.add_argument("config")
    p.add_argument("--output", default="rl_report.json")
    p.add_argument("--timeline")
    p.add_argument("--stages")
    a = p.parse_args()
    r = RLMemoryEstimator(load_rl_config(a.config)).estimate()
    Path(a.output).write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    if a.timeline:
        rows = [{"device": d, **row} for d, x in r["device_results"].items() for row in x["timeline"]]
        with open(a.timeline, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            w.writeheader()
            w.writerows(rows)
    if a.stages:
        rows = [{**s, **r["stage_peaks"].get(f"{s['step']}:{s['name']}", {})} for s in r["stages"]]
        with open(a.stages, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            w.writeheader()
            w.writerows(rows)
    print(
        f"worst device {r['worst_device']}: {r['peak_device_estimate_bytes'] / GIB:.3f} GiB; fits={r['fits_capacity']}; rollout_cache_fits={r['rollout_cache_fits']}; controller host={r['controller_host_peak_bytes'] / GIB:.3f} GiB"
    )


if __name__ == "__main__":
    main()
