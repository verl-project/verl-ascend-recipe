"""Rank-local sequence shapes from the microbatch assignment made by verl."""

from ..core.validation import positive, require


def batch_profiles(lengths, partitions, *, max_tokens=None):
    """Return each microbatch's unpadded lengths in execution order."""
    lengths = tuple(lengths)
    require(lengths, "expected at least one sequence")
    for length in lengths:
        positive(length=length)
    if max_tokens is not None:
        positive(max_tokens=max_tokens)

    profiles = []
    seen = set()
    for indices in partitions:
        group = []
        for index in indices:
            require(type(index) is int and 0 <= index < len(lengths), "invalid sequence index")
            require(index not in seen, "sequence assigned to multiple microbatches")
            seen.add(index)
            group.append(lengths[index])
        require(group, "empty microbatch")
        require(max_tokens is None or sum(group) <= max_tokens, "microbatch exceeds token budget")
        profiles.append(tuple(group))
    require(len(seen) == len(lengths), "microbatch assignment is incomplete")
    return tuple(profiles)
