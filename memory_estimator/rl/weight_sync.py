"""BF16 packed expert transfer between training and rollout meshes."""

from ..core.validation import require


def _exchange_rounds(shape, mesh, target, axis, rank, planner, budget):
    """Use peer counts in elements from verl, reporting bytes per All-to-All."""
    if planner is None:
        # Resolved snapshots only support evenly sized, nested EP partitions.
        experts, rows, cols = shape
        degree = mesh.efsdp * max(1, mesh.ep // target)
        tile = experts // target * rows * cols // degree
        chunk = max(1, (budget or 64 * 2**20) // (2 * degree))
        for offset in range(0, tile, chunk):
            volume = 2 * degree * min(tile - offset, chunk)
            yield dict(send=volume, receive=volume)
        return

    sends, receives, chunk, count = planner(
        shape, (mesh.efsdp, mesh.ep), tuple(range(mesh.world)), (axis, 0), target, rank, 2, budget
    )

    def volume(peers, begin):
        return 2 * sum(max(0, min(chunk, tile[-1] - begin)) for _, tile in peers)

    for step in range(count):
        yield dict(send=volume(sends, step * chunk), receive=volume(receives, step * chunk))


def transfer(h, mesh, target, rank, planner=None, buffer_bytes=None):
    """Direct export, matrix reconstruction, or bounded expert All-to-All."""
    ep, ef = mesh.ep, mesh.efsdp
    require(max(ep, target) % min(ep, target) == 0, "requires nested EP partitions")
    mode = "exchange" if ep != target else "gather" if ef > 1 else "direct"
    e, z, i = h["num_experts"], h["routed_expert_hidden_size"], h["moe_intermediate_size"]
    result = {}
    for name, rows, cols, axis in (("gate_up_proj", z, 2 * i, 2), ("down_proj", i, z, 1)):
        size = 2 * (e // target) * rows * cols
        rounds = []
        if mode == "exchange":
            rounds = list(_exchange_rounds((e, rows, cols), mesh, target, axis, rank, planner, buffer_bytes))
        result[name] = dict(
            mode=mode, target_bytes=size, additional_bytes=0 if mode == "direct" else size, rounds=rounds
        )
    return result


def sync_peak(embedding_bytes, transfers):
    """Compare the exchange and layerwise reload, which do not run together."""
    # Large weights bypass the bucket. The sender waits for the receiver's
    # acknowledgement, so its export is still live during the receiver clone.
    candidates = [("embedding", dict(export=embedding_bytes, receiver_clone=embedding_bytes))]
    for name, plan in transfers.items():
        export = plan["additional_bytes"]
        candidates.append((name, dict(export=export, receiver_clone=plan["target_bytes"])))
        previous = dict(send=0, receive=0)
        for buffers in plan["rounds"]:
            # Python rebinds send_buffer first, then recv_buffer. Each new
            # allocation temporarily overlaps the old value of that variable.
            candidates.append((name, dict(export=export, **previous, new_send=buffers["send"])))
            candidates.append((name, dict(export=export, **buffers, previous_receive=previous["receive"])))
            previous = buffers
    return max(candidates, key=lambda item: sum(item[1].values()))
