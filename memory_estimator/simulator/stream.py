"""Logical communication stream names."""


def collective_stream(operation, context):
    """Return a deterministic identifier for an operation and context."""
    return f"{operation}{context}"
