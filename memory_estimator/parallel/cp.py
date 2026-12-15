"""Context-parallel sequence and collective memory estimates."""


def local_tokens(batch, seq, degree):
    """Return the number of tokens on the local context rank."""
    return batch * seq // degree


def buffer_bytes(tokens, query, kv, width, degree, strategy):
    """Size the modeled Ulysses or KV-AllGather buffer."""
    if degree == 1:
        return 0
    if strategy == "ulysses":
        return tokens * (query + 2 * kv) * width
    return 2 * tokens * degree * kv * width
