"""Per-device stage totals. Never infer missing costs from a safety reserve."""

import json
from pathlib import Path

from ..core.memory import GIB
from ..core.timeline import Timeline


class Report(dict):
    def export_json(self, path):
        Path(path).write_text(json.dumps(self, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def print_summary(self):
        print(f"Rank {self['rank']} ({self['scope']}), GiB per device")
        mesh, load = self["mesh"], self["load"]
        print(f"FSDP {mesh['fsdp']}, EP {mesh['ep']}, eFSDP {mesh['efsdp']}, rollout replicas {load['replicas']}")
        for role, batch in load["micro"].items():
            print(
                f"{role}: {batch['count']} microbatches, up to {batch['max_tokens']} tokens ({batch['source']}={batch['value']})"
            )
        c = self["cache"]
        print(
            f"Planning: {load['batch_source']}, {self['sources']['turbo']}, {self['transfer_source']}, KV {c['planner_source']}"
        )
        print(
            f"Cache blocks: minimum {c['minimum_blocks']}, planned {c['blocks']} ({c['basis']}), budget cap {c['budget_cap_blocks']}"
        )
        print("Stage                Base   Remaining   Scenario   Peak operation")
        for name, row in self["stages"].items():
            value = row["scenario"]
            formatted = "unknown" if value is None else f"{value:.4f}"
            print(
                f"{name:18} {row['base']:7.4f} {row['remaining_for_unlisted']:10.4f} {formatted:>10}   {row['operation']}"
            )
        if c["blocks"] is None:
            print("KV-dependent bases assume only the minimum pool. Engine allocation is unknown.")
        print("Missing:", self["missing"])
        print("Failed conditions:", self["failed_conditions"])
        print("Over budget:", self["over_budget_stages"])
        print(
            "Conditional peak, event and margin:",
            self["scenario_peak"],
            self["scenario_event"],
            self["scenario_margin"],
        )


def summarize(report, events, extras, limit, missing, failures):
    """Coalesce consecutive uses of the same physical storage into intervals."""
    unknown = extras.keys() - events.keys()
    if unknown:
        raise ValueError(f"extra costs for unknown stages: {sorted(unknown)}")
    timeline = Timeline(alignment=1)
    live = {}
    snapshots = [terms for _, terms in events.values()]
    for tick, terms in enumerate([*snapshots, {}]):
        for key, (start, size) in list(live.items()):
            if terms.get(key) != size:
                timeline.interval(f"{key}@{start}", size, key, key, start, tick)
                del live[key]
        for key, size in terms.items():
            if size:
                live.setdefault(key, (tick, size))
    sweep = timeline.sweep()
    totals = {row["tick"]: row["hbm_bytes"] for row in sweep["timeline"]}
    report["base_peak_storages"] = sweep["live_storages_at_peak"]
    stages = {}
    cap = None
    subtotal = 0
    for tick, (name, (operation, parts)) in enumerate(events.items()):
        subtotal = totals.get(tick, subtotal)
        extra = extras.get(name)
        if extra is None:
            missing.append(f"extras.{name}")
        unresolved = ("kv_cache" in parts and report["cache"]["blocks"] is None) or (
            name == "profile" and report["profile_extra_bytes"] is None
        )
        scenario = None if extra is None or unresolved else subtotal + extra
        if "kv_cache" in parts and extra is not None:
            free = limit - subtotal + parts["kv_cache"] - extra
            cap = free if cap is None else min(cap, free)
        stages[name] = dict(
            operation=operation,
            breakdown_bytes=parts,
            base=subtotal / GIB,
            remaining_for_unlisted=(limit - subtotal) / GIB,
            offset=None if extra is None else extra / GIB,
            scenario=None if scenario is None else scenario / GIB,
        )
    cache = report["cache"]
    cap_known = all(name in extras for name, (_, parts) in events.items() if "kv_cache" in parts)
    cache["budget_cap_blocks"] = max(0, cap // cache["stride_bytes"]) if cap_known and cap is not None else None
    report.update(
        stages=stages,
        missing=missing,
        failed_conditions=failures,
        scenario_peak=None,
        scenario_event=None,
        scenario_margin=None,
        peak_rank=None,
        max_base_event=max(stages, key=lambda name: stages[name]["base"]),
    )
    report["over_budget_stages"] = [
        name
        for name, row in stages.items()
        if (row["scenario"] if row["scenario"] is not None else row["base"]) > limit / GIB
    ]
    if not missing and not failures:
        name = max(stages, key=lambda name: stages[name]["scenario"])
        peak = stages[name]["scenario"]
        report.update(
            scenario_peak=peak, scenario_event=name, scenario_margin=limit / GIB - peak, peak_rank=report["rank"]
        )
    return report
