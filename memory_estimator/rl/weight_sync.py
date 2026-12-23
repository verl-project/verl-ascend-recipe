"""BF16 packed expert transfer between training and rollout meshes."""

from math import ceil

from ..core.validation import require


def transfer(h, mesh, target, rank, planner=None):
    """Direct export, matrix reconstruction, or bounded expert All-to-All.

    For nested EP partitions all peers have equal tiles. Use the patched
    planner for a live verl config and the same closed form for CPU snapshots.
    """
    ep, ef = mesh.ep, mesh.efsdp
    require(max(ep, target) % min(ep, target) == 0, "requires nested EP partitions")
    mode = "exchange" if ep != target else "gather" if ef > 1 else "direct"
    e, z, i = h["num_experts"], h["routed_expert_hidden_size"], h["moe_intermediate_size"]
    result = {}
    for name, rows, cols, axis in (("gate_up_proj", z, 2 * i, 2), ("down_proj", i, z, 1)):
        size = 2 * (e // target) * rows * cols
        rounds = []
        if mode == "exchange":
            budget = 64 * 2**20
            degree = ef * max(1, ep // target)
            tile = size // degree
            chunk = 2 * max(1, budget // (2 * degree))
            if planner is not None:
                sends, receives, width, count = planner(
                    (e, rows, cols), (ef, ep), tuple(range(mesh.world)), (axis, 0), target, rank, 2, budget
                )
                require(
                    width * 2 == chunk
                    and len(sends) == len(receives) == degree
                    and count == ceil(tile / chunk)
                    and all(2 * x[-1] == tile for _, x in (*sends, *receives)),
                    "unexpected verl expert transfer plan",
                )
            for offset in range(0, tile, chunk):
                volume = degree * min(tile - offset, chunk)
                rounds.append(dict(send=volume, receive=volume))
        result[name] = dict(
            mode=mode, target_bytes=size, additional_bytes=0 if mode == "direct" else size, rounds=rounds
        )
    return result
