"""Track storage intervals and evaluate peaks by memory tier."""

from collections import defaultdict
from dataclasses import asdict

from .event import Event, Storage
from .memory_pool import aligned_bytes


class Timeline:
    def __init__(self, alignment=512):
        self.events = []
        self.alignment = alignment
        self._ids = set()

    def interval(self, id, size, category, module, start, end, device="HBM", source="", stream="compute"):
        if size < 0 or end < start:
            raise ValueError("invalid interval")
        if not size or start == end:
            return
        if id in self._ids:
            raise ValueError(f"duplicate storage id: {id}")
        self._ids.add(id)
        s = Storage(id, aligned_bytes(size, self.alignment), category, module, device, source, stream)
        self.events.extend([Event(start, "ALLOC", s), Event(end, "REUSABLE", s)])

    def sweep(self, include_timeline=True):
        live = {}
        totals = defaultdict(int)
        cats = defaultdict(int)
        peak = 0
        peak_host = 0
        peak_at = 0
        snapshot = []
        breakdown = {}
        rows = []
        # End-exclusive intervals; evaluate all events at each tick simultaneously.
        by_tick = defaultdict(list)
        for e in self.events:
            by_tick[e.tick].append(e)
        for tick, ev in sorted(by_tick.items()):
            for e in sorted(ev, key=lambda e: e.action != "REUSABLE"):
                s = e.storage
                sign = 1 if e.action == "ALLOC" else -1
                if sign == 1:
                    live[s.id] = s
                else:
                    live.pop(s.id)
                totals[s.device] += sign * s.bytes
                if s.device == "HBM":
                    cats[s.category] += sign * s.bytes
            if totals["HBM"] > peak:
                peak = totals["HBM"]
                peak_at = tick
                snapshot = [asdict(s) for s in sorted(live.values(), key=lambda x: -x.bytes) if s.device == "HBM"]
                breakdown = {k: v for k, v in cats.items() if v}
            peak_host = max(peak_host, totals["HOST"])
            if include_timeline:
                rows.append(
                    {
                        "tick": tick,
                        "hbm_bytes": totals["HBM"],
                        "host_bytes": totals["HOST"],
                        **{k: v for k, v in cats.items() if v},
                    }
                )
        assert not live and not any(totals.values())
        return {
            "peak_allocated_bytes": peak,
            "peak_host_bytes": peak_host,
            "peak_tick": peak_at,
            "breakdown": breakdown,
            "live_storages_at_peak": snapshot,
            "timeline": rows,
        }
