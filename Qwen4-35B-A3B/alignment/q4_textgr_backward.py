"""Use the row-stable CANN forward and one native backward per actor sequence."""

import torch
from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import text_gated_residual
from torch.autograd.function import once_differentiable


class _SequenceTextGR(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, down, up, gate, gamma, channels, eps, cap, layout):
        ctx.set_materialize_grads(False)
        ctx.channels = channels
        from q4_textgr_chunks import forward

        if layout:
            from q4_prompt_textgr import execute

            tensors = execute(x, down, up, gate, gamma, channels, eps, True, layout)
        else:
            tensors = forward(x, down, up, gate, gamma, channels, eps, True)
        mixed, inj, inv_rms, down_pre_act, up_pre_act = tensors
        inject = inj if gate is not None else None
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
            None,
        )


def sequence_textgr(x, down, up, gate, gamma, channels, eps, cap=128, prompt_prefix=0):
    if cap != 128 or x.shape[0] != 1 or not x.is_contiguous():
        from q4_textgr_original import sequence_textgr as generic

        return generic(x, down, up, gate, gamma, channels, eps, cap)
    from q4_prompt_textgr import plan

    layout = plan(((0, x.shape[1], prompt_prefix),), x.shape[1]) if prompt_prefix >= 512 else ()
    if x.shape[1] <= cap:
        return text_gated_residual(x, down, up, gate, channels, gamma, eps)
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (x, down, up, gate, gamma)):
        mixed, inject = _SequenceTextGR.apply(x, down, up, gate, gamma, channels, eps, cap, layout)
        return mixed if gate is None else (mixed, inject)
    from q4_textgr_chunks import forward

    if layout:
        from q4_prompt_textgr import execute

        mixed, inject, *_ = execute(x, down, up, gate, gamma, channels, eps, False, layout)
    else:
        mixed, inject, _, _, _ = forward(x, down, up, gate, gamma, channels, eps, False)
    return mixed if gate is None else (mixed, inject)
