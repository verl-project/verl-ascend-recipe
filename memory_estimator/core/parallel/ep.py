"""Expert partitions, routed-token estimates, and dispatcher buffers."""

from math import ceil

from .fsdp import shard_size

DISPATCHER_MULTIPLIER = {"eager": 2.0, "fused": 1.0, "mc2": 1.5, "domino": 1.5, "mx": 1.25}


def local_experts(experts, degree, rank):
    """Return the experts owned by the EP coordinate."""
    return shard_size(experts, degree, rank)


def routed_tokens(tokens, chunk_tokens, top_k, parallel, rank):
    """Model the worst EP receiver as coordinate zero while balancing the rest."""
    degree = parallel.ep
    factor = parallel.expert_imbalance
    if rank % degree != 0:
        factor = (degree - factor) / (degree - 1)
    return ceil(tokens * top_k * factor), ceil(chunk_tokens * top_k * factor)


def buffer_bytes(tokens, received, hidden, width, parallel):
    """Estimate resident dispatcher buffers for the modeled backend."""
    if parallel.ep == 1:
        return 0
    return ceil(DISPATCHER_MULTIPLIER[parallel.dispatcher] * (tokens + received) * hidden * width)
