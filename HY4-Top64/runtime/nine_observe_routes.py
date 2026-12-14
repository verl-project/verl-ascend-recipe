"""Observe the selected first-MoE rows before expert-weight reduction, once per EP rank."""

import os
from pathlib import Path

import torch

out = Path(os.environ.get("HY4_TOP64_OUT", "."))
enabled = (out / "observe-expert-parts").exists()
ref = None
done = False
active = None


def matches(rows, anchors):
    cols = [0, 17, 249, 1177, 5101, 6143]
    short = rows[:, cols]
    result = []
    for x in anchors:
        idx = (short == x[cols]).all(-1).nonzero().flatten()
        result.append(idx[(rows.index_select(0, idx) == x).all(-1)])
    return result


def begin(hidden, ids, weights, sorted_hidden, counts, offset):
    global ref, active
    if not enabled or done or hidden.shape[0] < 177:
        return
    import hy4_top64_live_taps as taps

    if not (getattr(taps._rollout, "moe", "") or "").endswith("layers.1.mlp"):
        return
    if ref is None:
        r = torch.load(out / "expert-anchor.pt", weights_only=False, map_location="cpu")
        ref = r["hidden"].to(hidden.device)
    m = matches(hidden, ref)
    if any(x.numel() == 0 for x in m):
        return
    sizes = counts.long().reshape(-1)
    if sizes.numel() != 8:
        raise RuntimeError(f"HY4 observed expert counts {sizes.shape}")
    idx = matches(sorted_hidden[: int(sizes.sum())], ref)
    edges = sizes.cumsum(0)
    expanded = [torch.bucketize(x, edges, right=True).add(offset) for x in idx]
    active = (
        m,
        idx,
        expanded,
        dict(
            offset=offset,
            counts=sizes.cpu(),
            ids=[ids.index_select(0, x).cpu() for x in m],
            weights=[weights.index_select(0, x).cpu() for x in m],
            input_indices=[x.cpu() for x in m],
            expert_ids=[x.cpu() for x in expanded],
            sorted_indices=[x.cpu() for x in idx],
        ),
    )


def end(expert_out, fp32_local):
    global done, active
    if active is None:
        return
    m, idx, _, rec = active
    active = None
    assert expert_out.dtype == torch.bfloat16 and fp32_local.dtype == torch.float32
    rec["raw"] = [expert_out.index_select(0, x).cpu() for x in idx]
    rec["local"] = [fp32_local.index_select(0, x).cpu() for x in m]
    from hy4_top64_rl_gate import publish

    path = out / "evidence/expert-parts" / f"ep{rec['offset'] // 8}.pt"
    publish(path, lambda f: torch.save(rec, f))
    done = True
