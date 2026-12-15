"""Configured collective and optimizer workspace intervals."""

from ..simulator.stream import collective_stream


def schedule_collective(put, prefix, run, size):
    """Register the configured AG workspace for one FSDP group."""
    put(
        prefix + ":collective_ws",
        size,
        "workspace",
        run.name,
        run.prefetch_at,
        run.start + 0.5,
        stream=collective_stream("ag", run.ctx),
    )


def schedule_optimizer(put, size, start):
    """Register the configured optimizer workspace window."""
    put("optimizer:workspace", size, "workspace", "optimizer", start, start + 10)
