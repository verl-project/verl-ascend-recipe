"""Read-only samples of HY4 rollout parameters around a full static sync."""

import json
import re
import socket
from hashlib import sha256
from pathlib import Path

import torch

_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_BOUNDARIES = {0, 1, 12, 36, 37, 77}


def _select(name):
    if any(part in name for part in ("learnable_sink_param", ".hc_pre.", ".hc_head.")):
        return True
    layer = _LAYER.search(name)
    if layer:
        return int(layer[1]) in _BOUNDARIES and any(part in name for part in (".self_attn.", ".mlp.", "norm", ".attn."))
    return any(part in name for part in ("visual.", "vision_", "lm_head.", "embed_tokens."))


def _sample(value):
    if value.numel() <= 128:
        return value.reshape(-1).clone()
    positions = [(value.numel() - 1) * index // 16 for index in range(17)]
    axes = []
    for size in reversed(value.shape):
        axes.append(torch.tensor([position % size for position in positions], device=value.device))
        positions = [position // size for position in positions]
    return value[tuple(reversed(axes))]


@torch.no_grad()
def snapshot(model):
    rows = {}
    samples = {}
    tensors = [*model.named_parameters(), *model.named_buffers()]
    for name, tensor in tensors:
        if tensor.is_meta or not tensor.numel() or not _select(name):
            continue
        key = (tensor.device, tensor.dtype)
        value = _sample(tensor.detach())
        batch = samples.setdefault(key, [])
        batch.append((name, value))
        rows[name] = {
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "pointer": tensor.data_ptr(),
            "samples": value.numel(),
        }
    if not rows or not any(name.endswith("learnable_sink_param") for name in rows):
        raise RuntimeError("No HY4 rollout sink tensors found in the raw graph model")
    for batch in samples.values():
        values = torch.cat([value for _, value in batch]).cpu()
        cursor = 0
        for name, value in batch:
            next_cursor = cursor + value.numel()
            raw = values[cursor:next_cursor].contiguous().view(torch.uint8).numpy().tobytes()
            rows[name]["sample_sha256"] = sha256(raw).hexdigest()
            cursor = next_cursor
    return rows


def write_comparison(directory, before, after, rank):
    common = before.keys() & after.keys()
    changed = sorted(name for name in common if before[name]["sample_sha256"] != after[name]["sample_sha256"])
    moved = sorted(name for name in common if before[name]["pointer"] != after[name]["pointer"])
    report = {
        "rank": rank,
        "before": before,
        "after": after,
        "added": sorted(after.keys() - before.keys()),
        "removed": sorted(before.keys() - after.keys()),
        "changed_samples": changed,
        "changed_addresses": moved,
    }
    from vllm.distributed import get_dp_group

    dp_rank = get_dp_group().rank_in_group
    report["dp_rank"] = dp_rank
    path = Path(directory) / f"rollout-reload-{socket.gethostname()}-dp{dp_rank}-tp{rank}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    return len(common), len(changed), len(moved)
