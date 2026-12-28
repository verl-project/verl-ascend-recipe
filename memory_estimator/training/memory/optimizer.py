"""Persistent optimizer state and master weights."""


def state_bytes(elements, state_count, width, master_weight):
    """Count optimizer moments and an optional FP32 master weight."""
    return elements * (state_count * width + (4 if master_weight else 0))
