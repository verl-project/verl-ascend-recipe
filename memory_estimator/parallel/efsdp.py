"""Expert parameter sharding over the independent EFSDP mesh."""


def expert_shard(mesh, coordinates, shape, low_precision_ag):
    """Return EFSDP shard metadata after the expert-axis partition."""
    axis = 0 if low_precision_ag or len(shape) == 1 else 1
    return mesh.efsdp, coordinates["efsdp"], axis, mesh.world // (mesh.ep * mesh.efsdp)


def collective_widths(expert, compute_width, reduce_width):
    """Use the modeled EFSDP BF16 compute and FP32 reduction formats."""
    return (2, 4) if expert else (compute_width, reduce_width)
