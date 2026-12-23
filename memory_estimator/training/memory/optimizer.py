"""Persistent optimizer state and master weights."""


def state_bytes(elements, state_count, width, master_weight):
    """Count optimizer moments and an optional FP32 master weight."""
    return elements * (state_count * width + (4 if master_weight else 0))


def schedule_optimizer(put, name, size, start, end, host):
    """Register resident optimizer state on the configured memory tier."""
    put("optim:" + name, size, "optimizer", name, start, end, "HOST" if host else "HBM", "AdamW state assumption")
