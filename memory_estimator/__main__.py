import argparse
import csv
import json
import sys
from pathlib import Path
from dataclasses import replace
from .config import load_config, GIB
from .estimator import MemoryEstimator


def main():
    if any(arg.startswith(("+estimator.", "++estimator.")) for arg in sys.argv[1:]):
        from .kimi_k3.__main__ import main as estimate_k3

        return estimate_k3()
    parser = argparse.ArgumentParser(description="FSDPTurbo analytical memory estimator")
    parser.add_argument("config")
    parser.add_argument("--rank", type=int, action="append", help="repeat for selected ranks; default all")
    parser.add_argument("--output", default="report.json")
    parser.add_argument("--timeline", default=None, help="optional CSV timeline")
    parser.add_argument("--compare", action="store_true", help="compare native/custom using same configuration")
    a = parser.parse_args()
    c = load_config(a.config)
    if a.compare:
        report = {
            name: MemoryEstimator(replace(c, parallel=replace(c.parallel, implementation=name))).estimate(a.rank)
            for name in ("native", "custom")
        }
        for name, result in report.items():
            show(name, result)
    else:
        report = MemoryEstimator(c).estimate(a.rank)
        show(c.parallel.implementation, report)
    Path(a.output).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if a.timeline:
        results = report if a.compare else {c.parallel.implementation: report}
        rows = [{"implementation": name, **row} for name, r in results.items() for row in r["worst_rank"]["timeline"]]
        with open(a.timeline, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)


def show(name, result):
    p = result["worst_rank"]
    print(
        f"{name}: worst rank {p['rank']}; allocated {p['peak_allocated_bytes'] / GIB:.3f} GiB; device estimate {p['peak_device_estimate_bytes'] / GIB:.3f} GiB; host {p['peak_host_bytes'] / GIB:.3f} GiB; tick {p['peak_tick']}; fits={p['fits_estimated_capacity']}"
    )


if __name__ == "__main__":
    main()
