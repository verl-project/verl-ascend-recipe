"""Microbatch chunking helpers used by activation sizing."""


def effective_batch(batch, chunk_batch):
    """Return the number of examples active in one forward chunk."""
    return min(batch, chunk_batch or batch)
