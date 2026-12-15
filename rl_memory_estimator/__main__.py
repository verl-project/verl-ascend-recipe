"""Run a static estimate, Native FSDP2 schedule, or explicit event replay."""

import argparse
import json
from pathlib import Path

from .model import Model
from .native import Group, Schedule, native_events
from .timeline import Allocation, Event, compare_bytes, replay


def estimate(manifest: dict, rank: int, mode: str) -> dict:
    """Produce a per-rank report from a parsed JSON manifest."""
    model = Model.from_manifest(manifest)
    persistent, gradients = model.allocations(rank)
    persistent.extend(Allocation(**record) for record in manifest.get("persistent", []))
    static = replay([*persistent, *gradients.values()], [])["peaks"]
    report = {"rank": rank, "mode": mode, "static": static}
    if mode == "native":
        config = manifest["native"]
        groups = [Group(**record) for record in config["groups"]]
        events = native_events(model, rank, groups, Schedule(**config.get("schedule", {})), gradients)
    elif mode == "trace":
        events = []
        for record in manifest["events"]:
            fields = record.copy()
            if "allocate" in fields:
                fields["allocate"] = Allocation(**fields["allocate"])
            events.append(Event(**fields))
    elif mode == "static":
        events = []
    else:
        raise ValueError(f"unknown mode: {mode}")

    if mode != "static":
        report["timeline"] = replay(persistent, events)
    observed = manifest.get("observed", {}).get(str(rank), {})
    validation = {}
    if "static_hbm_bytes" in observed:
        validation["static_hbm"] = compare_bytes(static["hbm"]["bytes"], observed["static_hbm_bytes"], 0.01)
    if mode != "static" and mode in observed:
        measurement = observed[mode]
        validation["peak_allocated_hbm"] = compare_bytes(
            report["timeline"]["peaks"]["hbm"]["bytes"],
            measurement["peak_allocated_hbm_bytes"],
            measurement.get("tolerance", 0.05),
        )
    if validation:
        report["validation"] = validation
    return report


def main() -> None:
    """Parse command-line options and write the report as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--mode", choices=("static", "native", "trace"), default="static")
    args = parser.parse_args()
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
        report = estimate(manifest, args.rank, args.mode)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
