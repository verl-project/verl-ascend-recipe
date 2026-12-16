"""Use the actor's native causal SDPA backward on the dense prefix of long QSA sequences."""

import torch
import torch.nn.functional as F


def backward(q, k, v, idx, dy):
    n, h, d = q.shape
    dense = min(n, 2048)
    with torch.enable_grad(), torch.autocast("npu", enabled=False):
        qs = q[:dense].detach().transpose(0, 1).unsqueeze(0).contiguous().requires_grad_(True)
        ks = k[:dense].detach().view(1, 1, dense, d).expand(1, h, dense, d).contiguous().requires_grad_(True)
        vs = v[:dense].detach().view(1, 1, dense, d).expand(1, h, dense, d).contiguous().requires_grad_(True)
        ys = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True)
        grad = dy[:dense].detach().transpose(0, 1).unsqueeze(0).contiguous()
        gq, gk, gv = torch.autograd.grad(ys, (qs, ks, vs), grad)
    dense_q = gq[0].transpose(0, 1).contiguous()
    if n == dense:
        return dense_q.to(q.dtype), gk[0].sum(0).to(k.dtype), gv[0].sum(0).to(v.dtype), None
    with torch.autocast("npu", enabled=False):
        kf, vf = k.float(), v.float()
        dq = torch.empty_like(q)
        dk, dv = torch.zeros_like(kf), torch.zeros_like(vf)
        dq[:dense].copy_(dense_q)
        dk[:dense].copy_(gk[0].float().sum(0))
        dv[:dense].copy_(gv[0].float().sum(0))
        off = torch.arange(4, device=q.device)
        pos = torch.arange(n, device=q.device)
        scale = d**-0.5
        for lo in range(dense, n, 128):
            hi = min(n, lo + 128)
            size = hi - lo
            ids = idx[lo:hi].long()
            keys = torch.cat([(4 * ids[:, :-3, None] + off).flatten(1), ids[:, -3:]], dim=1)
            keys = keys.masked_fill((keys < 0) | (keys > pos[lo:hi, None]), n)
            mask = torch.zeros((size, n + 1), device=q.device, dtype=torch.int32).scatter_(1, keys, 1)[:, :n].bool()
            x, g = q[lo:hi].float().reshape(-1, d), dy[lo:hi].float().reshape(-1, d)
            s = (x @ kf.t() * scale).view(size, h, n).masked_fill(~mask[:, None], -torch.inf)
            p = s.softmax(-1).view(-1, n)
            dp = g @ vf.t()
            ds = p * (dp - (dp * p).sum(-1, keepdim=True)) * scale
            dq[lo:hi].copy_((ds @ kf).view(size, h, d))
            dk.add_(ds.t() @ x)
            dv.add_(p.t() @ g)
        return dq, dk.to(k.dtype), dv.to(v.dtype), None
