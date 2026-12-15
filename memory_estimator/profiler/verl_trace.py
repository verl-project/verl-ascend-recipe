"""Align Chrome/verl stage spans with TorchNPU allocator history."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
import gzip
import json
from pathlib import Path


def read_trace(path, *, stage_names=None, clock_offset_us=0, device=None, first_step=None, pid=None):
    """Select complete Chrome trace events and normalize them to allocator time.

    Use a shared clock (or a measured offset) from the same worker. Unlabelled
    events need explicit device and step assignments at the caller.
    """
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8-sig") as file:
            content = json.load(file)
    else:
        content = json.loads(path.read_text(encoding="utf-8-sig"))
    events = content["traceEvents"] if isinstance(content, dict) else content
    names = stage_names or {}
    windows = []
    for event in events:
        if event.get("ph") != "X" or event.get("dur", 0) <= 0 or pid is not None and event.get("pid") != pid:
            continue
        name = event["name"]
        if names and name not in names:
            continue
        args = event.get("args", {})
        start = event["ts"] + clock_offset_us
        windows.append(
            {
                "name": names.get(name, name),
                "step": args.get("step"),
                "device": device if device is not None else args.get("device"),
                "pid": event.get("pid"),
                "start_us": start,
                "end_us": start + event["dur"],
            }
        )
    windows.sort(key=lambda span: span["start_us"])
    if first_step is not None:
        steps = defaultdict(lambda: first_step)
        for span in windows:
            name = span["name"]
            if span["step"] is None:
                span["step"] = steps[name]
            steps[name] = span["step"] + 1
    return windows


def allocator_timeline(snapshot, device):
    """Reconstruct allocator allocated/reserved counters backwards from a snapshot."""
    segments = [s for s in snapshot["segments"] if s["device"] == device]
    allocated = sum(segment["allocated_size"] for segment in segments)
    reserved = sum(segment["total_size"] for segment in segments)
    traces = snapshot["device_traces"]
    if not 0 <= device < len(traces):
        raise ValueError(f"snapshot has no trace for device {device}")
    history = traces[device]
    if not history or any("time_us" not in event for event in history):
        raise ValueError("TorchNPU snapshot needs nonempty, timestamped allocator history")
    changes = {
        "alloc": (1, 0),
        "free_requested": (-1, 0),
        "segment_alloc": (0, 1),
        "segment_free": (0, -1),
        "segment_map": (0, 1),
        "segment_unmap": (0, -1),
    }
    rows = []
    for event in reversed(history):
        tick = event["time_us"]
        rows.append((tick, allocated, reserved))
        a, r = changes.get(event["action"], (0, 0))
        if a or r:
            allocated -= a * event["size"]
            reserved -= r * event["size"]
        if allocated < 0 or reserved < 0 or allocated > reserved:
            raise ValueError("allocator history and final snapshot counters are inconsistent")
    rows.reverse()
    if any(b[0] < a[0] for a, b in zip(rows, rows[1:])):
        raise ValueError("allocator history timestamps must be chronological")
    return rows


def match_snapshot(windows, snapshot, device, *, snapshot_device=None):
    """Get measured peaks for windows fully covered by the available history."""
    rows = allocator_timeline(snapshot, device if snapshot_device is None else snapshot_device)
    times = [row[0] for row in rows]
    matched = []
    for span in windows:
        if span["device"] != device:
            continue
        if type(span["step"]) is not int:
            raise ValueError(f"missing training step for trace event {span['name']}")
        start, stop = span["start_us"], span["end_us"]
        if not rows[0][0] <= start < stop <= rows[-1][0]:
            raise ValueError(f"allocator history does not cover {span['name']} on device {device}")
        left = bisect_right(times, start) - 1
        right = bisect_left(times, stop)
        points = rows[left:right]
        matched.append(
            {
                **span,
                "allocated_bytes": max(row[1] for row in points),
                "reserved_bytes": max(row[2] for row in points),
            }
        )
    return matched


def load_trace_measurements(manifest):
    path = Path(manifest)
    specs = json.loads(path.read_text(encoding="utf-8-sig"))
    samples = []
    for spec in specs:
        kwargs = dict(spec)
        trace = path.parent / kwargs.pop("trace")
        snapshot = path.parent / kwargs.pop("snapshot")
        snapshot_device = kwargs.pop("snapshot_device", None)
        windows = read_trace(trace, **kwargs)
        content = json.loads(snapshot.read_text(encoding="utf-8-sig"))
        samples.extend(match_snapshot(windows, content, kwargs["device"], snapshot_device=snapshot_device))
    return samples
