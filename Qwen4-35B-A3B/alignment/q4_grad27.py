"""Custom VJPs for no-autograd Ascend kernels. No external scores or cached model outputs."""

import torch
import torch.nn.functional as F


class Recompute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, impl, decomposition, *xs):
        ctx.decomposition = decomposition
        ctx.save_for_backward(*xs)
        return impl(*xs)

    @staticmethod
    def backward(ctx, *gs):
        flags = ctx.needs_input_grad[2:]
        xs = [x.detach().requires_grad_(flag) for x, flag in zip(ctx.saved_tensors, flags, strict=True)]
        with torch.enable_grad(), torch.autocast("npu", enabled=False):
            ys = ctx.decomposition(*xs)
            if torch.is_tensor(ys):
                ys = (ys,)
            pairs = [(v, g) for v, g in zip(ys, gs, strict=True) if v.requires_grad and g is not None]
            dx = torch.autograd.grad([p[0] for p in pairs], [x for x in xs if x.requires_grad], [p[1] for p in pairs])
        it = iter(dx)
        return (None, None, *(next(it) if flag else None for flag in flags))


def rms(x, eps):
    x = x.float()
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)


def conv_sum(x, w, dilation):
    t = x.shape[0]
    pad = (len(w) - 1) * dilation
    z = F.pad(x.float(), (0, 0, pad, 0))
    acc = z[:t] * w[0].float()
    for j in range(1, len(w)):
        acc = acc + z[j * dilation : j * dilation + t] * w[j].float()
    return acc.to(x.dtype)


class Router(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, k):
        import torch_npu

        logits = torch.mm(x, w.t(), out_dtype=torch.float32)
        prob, ix, _ = torch_npu.npu_moe_gating_top_k(
            logits,
            k=k,
            k_group=1,
            group_count=1,
            group_select_mode=1,
            renorm=1,
            norm_type=0,
            out_flag=False,
            routed_scaling_factor=1.0,
            eps=1e-20,
            bias=None,
        )
        ix = ix.long()
        ctx.save_for_backward(x, w, ix, prob.float())
        ctx.mark_non_differentiable(ix)
        return logits, prob.bfloat16(), ix

    @staticmethod
    def backward(ctx, dl, dp, _):
        x, w, ix, p = ctx.saved_tensors
        with torch.autocast("npu", enabled=False):
            dp = dp.float()
            g = p * (dp - (dp * p).sum(-1, keepdim=True))
            z = dl.float() + torch.zeros_like(dl).scatter(1, ix, g)
            return (z @ w.float()).to(x.dtype), (z.t() @ x.float()).to(w.dtype), None
