"""Train through the native FP32 multiply-add used for residual injection."""

import torch
from vllm_ascend.ops.triton.qwen4_exp.hc import combine_final


class _Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, block, gate):
        channels, hidden = gate.size(-1), block.size(-1)
        if residual.shape != (*block.shape[:-1], channels * hidden) or gate.shape[:-1] != block.shape[:-1]:
            raise ValueError("Residual, block output and injection weights must cover the same tokens")
        ctx.save_for_backward(block, gate)
        out = combine_final(
            residual.reshape(-1, channels * hidden).contiguous(),
            block.reshape(-1, hidden).contiguous(),
            gate.reshape(-1, channels).contiguous(),
            channels,
        )
        return out.reshape_as(residual)

    @staticmethod
    def backward(ctx, grad_output):
        block, gate = ctx.saved_tensors
        dy = grad_output.unflatten(-1, (gate.size(-1), block.size(-1))).float()
        grad_block = (dy * gate.float().unsqueeze(-1)).sum(-2).to(block.dtype)
        grad_gate = (dy * block.float().unsqueeze(-2)).sum(-1).to(gate.dtype)
        return grad_output, grad_block, grad_gate


def combine(residual, block, gate):
    return _Combine.apply(residual, block, gate)
