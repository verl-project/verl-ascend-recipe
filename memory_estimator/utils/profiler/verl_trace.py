"""Align Chrome/verl stage spans with TorchNPU allocator history."""

import gzip
import json
from bisect import bisect_left
from pathlib import Path


def read_trace(path, *, rank, layout, device, stage_names=None, clock_offset_us=0, step=None, pid=None, run_id=None):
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
        if args.get("rank", rank) != rank:
            continue
        if args.get("layout", layout) != layout:
            raise ValueError("trace layout differs from the measurement manifest")
        start = event["ts"] + clock_offset_us
        windows.append(
            {
                "stage": names.get(name, name),
                "step": args.get("step", step),
                "device": device,
                "rank": rank,
                "layout": layout,
                "run_id": run_id,
                "pid": event.get("pid"),
                "start_us": start,
                "end_us": start + event["dur"],
            }
        )
    windows.sort(key=lambda span: span["start_us"])
    if len({span["pid"] for span in windows}) > 1:
        raise ValueError("select one worker pid per allocator trace")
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
    if not 0 <= allocated <= reserved:
        raise ValueError("invalid final snapshot counters")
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
            raise ValueError(f"missing training step for trace event {span['stage']}")
        start, stop = span["start_us"], span["end_us"]
        if not rows[0][0] <= start < stop <= rows[-1][0]:
            raise ValueError(f"allocator history does not cover {span['stage']} on device {device}")
        # Include the entry state unless the first change is exactly at start.
        # Multiple events may share that timestamp. Exclude the next window.
        left = bisect_left(times, start)
        if times[left] != start:
            left -= 1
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
    """Read a list of trace/snapshot pairs with rank, layout, device and optional local snapshot_device."""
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
