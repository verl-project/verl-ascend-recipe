# SPDX-License-Identifier: Apache-2.0
"""Reference implementation of the 6645 chunk interface using the registered CANN op.

This follows the public q4_textgr_original.py split and q4_prompt_textgr.py
output layout. It is a Python implementation, independent of the native wrapper.
"""

import torch


def forward(x, down, up, gate, gamma, channels, eps, save):
    """Return mixed, injection and three optional backward buffers in sequence order."""
    outputs = [
        torch.ops.cann_ops_transformer.text_gated_residual(
            block.contiguous(), down, up, w_gate=gate, channels=channels, gamma=gamma, eps=eps, need_backward=save
        )
        for block in x.split(128, dim=1)
    ]
    if len(outputs) == 1:
        return outputs[0]
    return tuple(
        torch.cat(column, dim=1) if column[0] is not None and column[0].numel() else column[0]
        for column in zip(*outputs, strict=True)
    )
