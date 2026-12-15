"""Replay allocator lifetime events separately from tensor alias events."""

from collections import defaultdict


def replay_storage(events):
    live = {}
    aliases = {}
    totals = defaultdict(int)
    peaks = defaultdict(int)
    completed = []
    previous_time = -float("inf")
    for event in events:
        time, action = event["time_us"], event["action"]
        if time < previous_time:
            raise ValueError("storage events must be in time order")
        previous_time = time
        device = (event["device"], event.get("tier", "HBM"))
        key = (*device, event["worker"], event["storage_id"])
        if action == "allocate":
            if key in live or type(event["bytes"]) is not int or event["bytes"] < 0:
                raise ValueError(f"invalid allocation {key}")
            live[key] = {"allocation": event, "view_ids": set(), "free_requested": None}
            totals[device] += event["bytes"]
            peaks[device] = max(peaks[device], totals[device])
            continue
        if key not in live:
            raise ValueError(f"{action} references unknown storage {key}")
        state = live[key]
        if action in ("bind", "unbind"):
            tensor = (*key[:3], event["tensor_id"])
            if action == "bind":
                if tensor in aliases or state["free_requested"] is not None:
                    raise ValueError(f"cannot bind {tensor}")
                aliases[tensor] = key
                state["view_ids"].add(tensor)
            else:
                if aliases.get(tensor) != key:
                    raise ValueError(f"unknown view {tensor}")
                del aliases[tensor]
                state["view_ids"].remove(tensor)
        elif action == "free_requested":
            if state["view_ids"] or state["free_requested"] is not None:
                raise ValueError(f"storage still referenced or already being freed {key}")
            state["free_requested"] = event
        elif action == "reusable":
            if state["view_ids"]:
                raise ValueError(f"storage has live views {key}")
            allocation = state["allocation"]
            totals[device] -= allocation["bytes"]
            completed.append({"allocation": allocation, "free_requested": state["free_requested"], "reusable": event})
            del live[key]
        else:
            raise ValueError(f"unknown storage event {action}")
    return {
        "peaks": [{"device": rank, "tier": tier, "bytes": size} for (rank, tier), size in peaks.items()],
        "completed": completed,
        "open_allocations": [entry["allocation"] for entry in live.values()],
    }
