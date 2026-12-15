"""Checkpoint boundary retention and recompute storage."""


def activation_sizes(layer_memory, recompute):
    """Return the retained and regenerated activation bytes."""
    if recompute:
        return layer_memory.boundary, max(0, layer_memory.saved - layer_memory.boundary)
    return layer_memory.saved, 0
