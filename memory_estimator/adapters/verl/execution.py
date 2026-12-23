"""Explicit stream dependencies, overlap, and bottleneck evidence."""

from collections import defaultdict, deque
from math import isfinite


def event_dag(events, hardware=None):
    """Schedule an ordered set of spans. Only observed dependencies are implied across streams."""
    hardware = hardware or {}
    pending = {}
    edges = defaultdict(list)
    by_stream = {}
    by_id = {}
    for event in events:
        event = dict(event)
        key = event["id"]
        if key in by_id:
            raise ValueError(f"duplicate event {key}")
        dependencies = list(event.get("dependencies", ()))
        if event.get("stream") is not None:
            stream = (event["device"], event["stream"])
            if stream in by_stream:
                dependencies.append(by_stream[stream])
            by_stream[stream] = key
        unique = tuple(dict.fromkeys(dependencies))
        event["dependencies"] = unique
        by_id[key] = event
        pending[key] = len(unique)
        for previous in unique:
            edges[previous].append(key)
    if set(edges) - set(by_id):
        raise ValueError("event dependencies reference missing events")
    ready = deque(key for key, count in pending.items() if not count)
    scheduled = {}
    while ready:
        key = ready.popleft()
        event = by_id[key]
        parents = event["dependencies"]
        parent = max(parents, key=lambda identifier: scheduled[identifier]["end_us"], default=None)
        dependency_end = scheduled[parent]["end_us"] if parent is not None else 0
        release = event.get("release_us", 0)
        start = max(release, dependency_end)
        duration, costs = _cost(event, hardware)
        critical_parent = parent if dependency_end >= release else None
        scheduled[key] = {
            **event,
            "start_us": start,
            "end_us": start + duration,
            "critical_parent": critical_parent,
            "duration_us": duration,
            "component_us": costs,
            "confidence": "OBSERVED" if "duration_us" in event else "UNVERIFIED",
        }
        for child in edges[key]:
            pending[child] -= 1
            if not pending[child]:
                ready.append(child)
    if len(scheduled) != len(by_id):
        raise ValueError("cyclic event dependencies")
    last = max(scheduled, key=lambda key: scheduled[key]["end_us"], default=None)
    elapsed = scheduled[last]["end_us"] if last is not None else 0
    critical = []
    while last is not None:
        critical.append(last)
        last = scheduled[last]["critical_parent"]
    return {"events": list(scheduled.values()), "wall_us": elapsed, "critical_path": critical[::-1]}


def _cost(event, hardware):
    costs = {}
    for tag, amount_key, rate_key in (
        ("compute", "flops", "compute_flops_per_second"),
        ("hbm_bandwidth", "hbm_bytes", "hbm_bytes_per_second"),
        ("communication", "communication_bytes", "link_bytes_per_second"),
    ):
        amount = event.get(amount_key, 0)
        if amount:
            rate = hardware.get(rate_key)
            if not rate or not isfinite(rate) or rate <= 0 or amount < 0:
                raise ValueError(f"positive {rate_key} is required for {event['id']}")
            costs[tag] = 1e6 * amount / rate
    observed = "duration_us" in event
    duration = event["duration_us"] if observed else max(costs.values(), default=0) + hardware.get("launch_us", 0)
    if not isfinite(duration) or duration < 0 or not observed and not costs:
        raise ValueError(f"no valid duration or work model for {event['id']}")
    return duration, costs


def diagnose(memory, graph=None):
    findings = []
    if not memory["fits_capacity"]:
        rank = memory["worst_device"]
        breakdown = memory["device_results"][rank]["breakdown"]
        largest = max(breakdown, key=breakdown.get, default=None)
        findings.append(
            {
                "kind": "hbm_capacity",
                "device": rank,
                "largest_allocation": largest,
                "bytes": breakdown.get(largest),
                "peak_bytes": memory["peak_device_estimate_bytes"],
                "peak_stages": memory["device_results"][rank]["active_stages_at_peak"],
            }
        )
    if not memory["rollout_cache_fits"]:
        findings.append(
            {
                "kind": "kv_cache",
                "devices": [
                    rank
                    for rank, entry in memory["rollout_ranks"].items()
                    if not entry["cache_demand_fits"] or not entry["engine_budget_fits"]
                ],
            }
        )
    if memory.get("ready_queue_peak_batches", 0):
        findings.append(
            {"kind": "queue_backlog", "observed_in": "simulation", "ready_batches": memory["ready_queue_peak_batches"]}
        )
    if graph and graph["critical_path"]:
        critical = set(graph["critical_path"])
        node = max(
            (event for event in graph["events"] if event["id"] in critical), key=lambda event: event["duration_us"]
        )
        diagnosis = max(node["component_us"], key=node["component_us"].get, default=node.get("stage", "critical_path"))
        findings.append(
            {
                "kind": diagnosis,
                "critical_event": node["id"],
                "duration_us": node["duration_us"],
                "confidence": node["confidence"],
                "component_us": node["component_us"],
            }
        )
    return findings
