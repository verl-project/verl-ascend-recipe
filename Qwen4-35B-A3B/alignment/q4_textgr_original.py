"""Use the row-stable CANN forward and one native backward per actor sequence."""

import torch
from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import text_gated_residual
from torch.autograd.function import once_differentiable


class _SequenceTextGR(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, down, up, gate, gamma, channels, eps, cap):
        ctx.set_materialize_grads(False)
        ctx.channels = channels
        pieces = [
            torch.ops.cann_ops_transformer.text_gated_residual(
                rows.contiguous(),
                down,
                up,
                w_gate=gate,
                channels=channels,
                gamma=gamma,
                eps=eps,
                need_backward=True,
            )
            for rows in x.split(cap, dim=1)
        ]
        mixed = torch.cat([part[0] for part in pieces], dim=1)
        inject = torch.cat([part[1] for part in pieces], dim=1) if gate is not None else None
        inv_rms, down_pre_act, up_pre_act = (torch.cat([part[index] for part in pieces], dim=1) for index in (2, 3, 4))
        ctx.save_for_backward(x, down, up, gate, gamma, inv_rms, inject, down_pre_act, up_pre_act)
        return mixed, inject

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_mixed, grad_inject):
        x, down, up, gate, gamma, inv_rms, inject, down_pre_act, up_pre_act = ctx.saved_tensors
        if grad_mixed is None:
            grad_mixed = x.new_zeros((*x.shape[:-1], x.shape[-1] // ctx.channels))
        if inject is not None and grad_inject is None:
            grad_inject = torch.zeros_like(inject)
        grads = torch.ops.cann_ops_transformer._text_gated_residual_backward(
            grad_mixed.contiguous(),
            grad_inject.contiguous() if grad_inject is not None else None,
            x,
            down,
            up,
            gate,
            gamma,
            inv_rms,
            inject,
            down_pre_act,
            up_pre_act,
            ctx.channels,
        )
        return (
            *(grad if needed else None for grad, needed in zip(grads, ctx.needs_input_grad[:5], strict=True)),
            None,
            None,
            None,
        )


def sequence_textgr(x, down, up, gate, gamma, channels, eps, cap=128):
    if x.shape[1] <= cap:
        return text_gated_residual(x, down, up, gate, channels, gamma, eps)
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (x, down, up, gate, gamma)):
        mixed, inject = _SequenceTextGR.apply(x, down, up, gate, gamma, channels, eps, cap)
        return mixed if gate is None else (mixed, inject)
    pieces = [
        text_gated_residual(part.contiguous(), down, up, gate, channels, gamma, eps) for part in x.split(cap, dim=1)
    ]
    if gate is None:
        return torch.cat(pieces, dim=1)
    return tuple(torch.cat(outputs, dim=1) for outputs in zip(*pieces, strict=True))
