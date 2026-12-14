"""Prompt-owned visual metadata for a mixed prompt/generated teacher-forcing batch."""


def visual_layout_ids(input_ids, attention_mask, prompt_lengths):
    valid = attention_mask.bool()
    ordinal = valid.long().cumsum(-1)
    generated = valid & (ordinal > prompt_lengths.to(input_ids.device).reshape(-1, 1))
    # Only the layout parser / feature-slot lookup receives this view. Token 0 is
    # ordinary text in HY4. The decoder embedding and labels use original IDs.
    return input_ids.masked_fill(generated, 0)
