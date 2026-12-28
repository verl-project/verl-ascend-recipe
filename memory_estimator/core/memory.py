"""Device memory units and allocator alignment."""

GIB = 1 << 30


def aligned_bytes(size, alignment):
    """Round a storage request up to the configured allocator granularity."""
    return (size + alignment - 1) // alignment * alignment
