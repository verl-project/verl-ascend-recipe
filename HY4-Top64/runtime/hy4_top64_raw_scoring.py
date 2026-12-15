"""Keep sampling exclusions separate from the logits used for raw logp."""


def apply_sampling_support(logits, vocabulary, forbidden):
    if not 0 < vocabulary <= logits.shape[-1]:
        raise ValueError(f"Invalid tokenizer vocabulary {vocabulary} for logits {logits.shape[-1]}")
    logits[..., vocabulary:] = float("-inf")
    if forbidden:
        logits[..., forbidden] = float("-inf")
    return logits
