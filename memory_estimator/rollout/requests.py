"""Logical KV pages touched by a request and their unpadded GQA payload."""

from ..core.validation import positive, require


def page_count(length, block_size, *, window=None):
    """Count pages intersecting the last window tokens at their original offsets."""
    positive(block_size=block_size)
    require(type(length) is int and length >= 0, "length must be a nonnegative integer")
    first_page = 0
    if window is not None:
        positive(window=window)
        first_page = max(0, length - window) // block_size
    return (length + block_size - 1) // block_size - first_page


def gqa_page_bytes(block_size, kv_heads, head_dim, tp, *, element_size=2):
    """KV bytes per layer and rank, including head replication when TP exceeds KV heads."""
    positive(block_size=block_size, kv_heads=kv_heads, head_dim=head_dim, tp=tp, element_size=element_size)
    require(max(kv_heads, tp) % min(kv_heads, tp) == 0, "KV heads must shard or replicate evenly across TP ranks")
    local_heads = max(1, kv_heads // tp)
    return 2 * block_size * local_heads * head_dim * element_size
