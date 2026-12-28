import argparse
import csv
import json
from pathlib import Path

from ..core.config import GIB, read_config_mapping
from ..utils.calibration import apply_rl_calibration, fit_rl_calibration, validate_rl_calibration
from ..utils.profiler.verl_trace import load_trace_measurements
from .config import load_rl_config
from .estimator import RLMemoryEstimator
from .strategy import search_splits


def main():
    p = argparse.ArgumentParser(description="verl RL workflow memory simulator")
    p.add_argument("config")
    p.add_argument("--output", default="rl_report.json")
    p.add_argument("--timeline")
    p.add_argument("--stages")
    p.add_argument("--search", help="JSON with actor/rollout throughput inputs")
    p.add_argument("--measurements", help="JSON array with measured stage/device peaks")
    p.add_argument("--trace-manifest", help="JSON array mapping verl traces to TorchNPU snapshots")
    p.add_argument("--calibration", help="JSON stage factors fitted on a separate workload")
    a = p.parse_args()
    cfg = load_rl_config(a.config)
    r = RLMemoryEstimator(cfg).estimate()
    measurements = []
    if a.measurements:
        measurements.extend(json.loads(Path(a.measurements).read_text(encoding="utf-8-sig")))
    if a.trace_manifest:
        measurements.extend(load_trace_measurements(a.trace_manifest))
    if a.calibration:
        r["calibration"] = read_config_mapping(a.calibration)
    elif a.measurements or a.trace_manifest:
        r["calibration"] = fit_rl_calibration(r, measurements)
    if "calibration" in r:
        r["calibrated"] = apply_rl_calibration(r, r["calibration"])
        if a.calibration and measurements:
            r["calibration_validation"] = validate_rl_calibration(r["calibrated"], measurements)
    if a.search:
        r["strategy_search"] = search_splits(cfg, **read_config_mapping(a.search))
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
