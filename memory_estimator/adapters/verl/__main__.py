"""Run source inspection, native estimation, runtime comparison, and search."""

import argparse
import json
from pathlib import Path

from ...core.config import GIB, read_config_mapping
from ...rl.estimator import RLMemoryEstimator
from ...rl.strategy import search_splits
from ...utils.calibration import apply_rl_calibration, fit_rl_calibration, validate_rl_calibration
from .config import adapt_config
from .execution import diagnose, event_dag
from .observe import ledger, summarize_observations
from .performance import summarize_timing, timed_config
from .source import TURBO_ANCHORS, scan_source
from .storage import replay_storage
from .tuning import search_native


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def run(
    native,
    deployment,
    *,
    source=None,
    turbo_source=None,
    events=None,
    observations=None,
    calibration=None,
    search=None,
    storage_events=None,
):
    config, metadata = adapt_config(native, deployment)
    rates = deployment.get("performance_rates")
    config = timed_config(config, rates)
    memory = RLMemoryEstimator(config).estimate()
    result = {"adapter": metadata, "memory": memory}
    if rates:
        result["workflow_performance"] = summarize_timing(memory, rates)
    if source is not None:
        anchors = scan_source(source)
        result["source_mapping"] = anchors
        for stage in memory["stages"]:
            stage["source_candidates"] = anchors.get(stage["name"], [])
            stage["confidence"] = "UNVERIFIED"
    if turbo_source is not None:
        result["turbo_source_mapping"] = scan_source(turbo_source, TURBO_ANCHORS)
    if storage_events is not None:
        result["storage_lifetimes"] = replay_storage(storage_events)
    if events is not None:
        result["execution"] = event_dag(events, deployment.get("hardware"))
    if observations is not None:
        result["observed_performance"] = summarize_observations(observations)
        result["observed_ledger"] = ledger(
            observations, {str(d): int(config.cluster.capacity_gib * GIB) for d in range(config.cluster.devices)}
        )
        peaks = [
            {
                "step": row["step"],
                "name": row["stage"],
                "device": row["device"],
                "allocated_bytes": row["after"]["peak_allocated_bytes"],
                "reserved_bytes": row["after"].get("peak_reserved_bytes"),
            }
            for row in observations
            if row.get("allocator_window_exclusive")
            and not row["failed"]
            and row["after"].get("peak_allocated_bytes", 0) > 0
        ]
        if peaks and calibration is None:
            result["calibration"] = fit_rl_calibration(memory, peaks)
        if peaks and calibration is not None:
            result["validation"] = validate_rl_calibration(apply_rl_calibration(memory, calibration), peaks)
    calibration = calibration or result.get("calibration")
    if calibration:
        result["calibrated_memory"] = apply_rl_calibration(memory, calibration)
    result["diagnosis"] = diagnose(memory, result.get("execution"))
    if search is not None:
        if "grid" in search:
            result["strategy_search"] = search_native(native, deployment, search)
        else:
            result["strategy_search"] = search_splits(config, **search)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="resolved verl Hydra JSON or YAML")
    parser.add_argument("deployment", help="model paths, capacity, and physical placements")
    parser.add_argument("--source", help="path to the verl source checkout")
    parser.add_argument("--turbo-source", help="path to the FSDPTurbo checkout")
    parser.add_argument("--events", help="JSON operation spans with dependencies and work or duration")
    parser.add_argument("--observations", help="JSON list of sampled worker spans")
    parser.add_argument("--storage-events", help="JSON allocator and alias lifecycle events")
    parser.add_argument("--calibration", help="previously fitted stage factors")
    parser.add_argument("--search", help="JSON native search grid or actor/rollout service rates")
    parser.add_argument("--output", default="verl_execution_report.json")
    args = parser.parse_args()
    optional = {
        name: _json(getattr(args, name))
        for name in ("events", "observations", "calibration", "search", "storage_events")
        if getattr(args, name)
    }
    deployment = read_config_mapping(args.deployment)
    config_directory = Path(args.deployment).resolve().parent
    if "model_paths" in deployment:
        deployment["model_paths"] = {
            identifier: str(config_directory / path) for identifier, path in deployment["model_paths"].items()
        }
    report = run(
        read_config_mapping(args.config), deployment, source=args.source, turbo_source=args.turbo_source, **optional
    )
    Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Peak {report['memory']['peak_device_estimate_bytes'] / GIB:.3f} GiB. See {args.output}.")


if __name__ == "__main__":
    main()
