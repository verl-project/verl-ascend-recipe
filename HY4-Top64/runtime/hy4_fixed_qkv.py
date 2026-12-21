"""Use the same 128-row BF16 QKV-A GEMM on the Actor scorer and rollout."""

import os
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(os.environ.get("HY4_TOP64_OUT", "."))
ENABLED = (ROOT / "fixed-qkv-rows").is_file()
ROWS = 128
_recorded = False


def project(x, weight):
    if x.shape[-1] != 6144 or weight.shape != (2624, 6144) or x.dtype != torch.bfloat16 or weight.dtype != x.dtype:
        raise ValueError("Expected replicated BF16 QKV-A, [2624,6144]")
    flat = x.reshape(-1, 6144)
    if len(flat) == 0:
        return F.linear(x, weight)
    ys = []
    for v in flat.split(ROWS):
        n = len(v)
        if n < ROWS:
            v = F.pad(v, (0, 0, 0, ROWS - n))
        ys.append(F.linear(v.contiguous(), weight)[:n])
    y = ys[0] if len(ys) == 1 else torch.cat(ys)
    return y.reshape(*x.shape[:-1], 2624)


def witnessed(weight, module):
    global _recorded
    if _recorded or getattr(module, "layer_number", None) != 2 or not (ROOT / "qkv-ab-reference.pt").exists():
        return
    import hy4_top64_live_taps as taps

    t = taps._actor
    if t is None or t["case"] != 11 or t["tp_rank"] != 0:
        return
    _recorded = True
    from hy4_top64_rl_gate import save_json

    ref = torch.load(ROOT / "qkv-ab-reference.pt", map_location="cpu", weights_only=False)
    actual = ref["x"].to(weight.device)

    def delta(a, b):
        d = (a.float() - b.float()).abs()
        return dict(nonzero=int(d.count_nonzero()), max_abs=float(d.max()))

    records = {}
    for side in ("actor", "rollout"):
        n, idx = ref[side + "_geometry"]
        rows = actual.new_zeros(n, 6144)
        rows[idx] = actual
        shape = rows[:, None, :] if side == "actor" else rows
        old = F.linear(shape, weight).reshape(n, -1)[idx].cpu()
        new = project(shape, weight).reshape(n, -1)[idx].cpu()
        records[side] = (old, new)
    save_json(
        ROOT / "evidence/qkv-row-ab.json",
        dict(
            archived=delta(ref["actor"], ref["rollout"]),
            native_vs_actor=delta(records["actor"][0], ref["actor"]),
            native_vs_rollout=delta(records["rollout"][0], ref["rollout"]),
            native_widths=delta(records["actor"][0], records["rollout"][0]),
            fixed_widths=delta(records["actor"][1], records["rollout"][1]),
            actor_geometry=ref["actor_geometry"],
            rollout_geometry=ref["rollout_geometry"],
        ),
    )
