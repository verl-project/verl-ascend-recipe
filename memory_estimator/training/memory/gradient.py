"""Full, accumulated, and sharded gradient lifetimes."""


def schedule_full(put, prefix, run, elements, width):
    """Register the autograd gradient until reduction can consume it."""
    put(
        prefix + ":fullgrad",
        elements * width,
        "unsharded_gradient",
        run.name,
        run.end - 2,
        run.end + 0.25,
        source="autograd gradient",
    )


def schedule_accumulated(put, run, elements, width, end):
    """Register the first unsynchronized full gradient until final synchronization."""
    put(
        "accum:" + run.name,
        elements * width,
        "accumulated_full_gradient",
        run.name,
        run.end - 2,
        end,
        source="no_sync gradient retention",
    )


def schedule_shard(put, name, elements, width, start, end, cpu_offload):
    """Register the gradient shard through the optimizer update."""
    put(
        "grad:" + name,
        elements * width,
        "gradient",
        name,
        start,
        end,
        "HOST" if cpu_offload else "HBM",
        source="sharded gradient",
    )
