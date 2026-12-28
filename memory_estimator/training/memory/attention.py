"""Attention score sizes for padded and packed sequences."""

from ...core.validation import positive


def eager_score_elements(lengths, heads) -> int:
    """Count dense score matrices materialized independently for each sequence.

    Use the padded width for each example in a padded batch. For packed attention
    this assumes separate blocks, not a square mask over all concatenated tokens.
    """
    positive(heads=heads)
    total = 0
    for length in lengths:
        positive(length=length)
        total += length * length
    return heads * total
