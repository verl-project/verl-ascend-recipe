"""Reuse one causal selection mask across an actor's four query projections."""

import torch
import torch.nn.functional as F


def _prefix(q, k, v, dy, n):
    h = q.shape[1]
    with torch.enable_grad():
        q = q[:n].detach().transpose(0, 1)[None].contiguous().requires_grad_()
        k = k[:n].detach().reshape(1, 1, n, -1).expand(1, h, n, -1).contiguous().requires_grad_()
        v = v[:n].detach().reshape(1, 1, n, -1).expand(1, h, n, -1).contiguous().requires_grad_()
        g = dy[:n].detach().transpose(0, 1)[None].contiguous()
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        dq, dk, dv = torch.autograd.grad(y, (q, k, v), g)
    return dq[0].transpose(0, 1), dk[0].float().sum(0), dv[0].float().sum(0)


def _selection(indices, positions, off, n):
    data = indices.long()
    tokens = torch.cat(((4 * data[:, :-3, None] + off).flatten(1), data[:, -3:]), 1)
    tokens = tokens.masked_fill((tokens < 0) | (tokens > positions[:, None]), n)
    return torch.zeros((len(data), n + 1), device=data.device, dtype=torch.int32).scatter_(1, tokens, 1)[:, :n].bool()


def _one(x, g, k, v, mask, h, scale):
    size = len(mask)
    logits = (x @ k.t() * scale).view(size, h, -1).masked_fill(~mask[:, None], -torch.inf)
    p = logits.softmax(-1).view(size * h, -1)
    dp = g @ v.t()
    ds = p * (dp - (dp * p).sum(-1, keepdim=True)) * scale
    return ds @ k, ds.t() @ x, p.t() @ g


def _batched(x, g, k, v, mask, h, scale):
    size = len(mask)
    logits = (
        (torch.bmm(x, k.transpose(1, 2)) * scale).reshape(4, size, h, -1).masked_fill(~mask[None, :, None], -torch.inf)
    )
    p = logits.softmax(-1).reshape(4, size * h, -1)
    dp = torch.bmm(g, v.transpose(1, 2))
    ds = p * (dp - (dp * p).sum(-1, keepdim=True)) * scale
    return torch.bmm(ds, k), torch.bmm(ds.transpose(1, 2), x), torch.bmm(p.transpose(1, 2), g)


@torch.no_grad()
def four(qs, ks, vs, selection, dy, *, split_prefix, batched):
    n, h, d = qs[0].shape
    if n <= 2048:
        raise ValueError("Expected a sequence with sparse response or prompt rows")
    assert len(qs) == len(ks) == len(vs) == len(dy) == 4
    dense = 2048 if split_prefix else 0
    with torch.autocast("npu", enabled=False):
        raw_k = [x.reshape(n, d).float() for x in ks]
        raw_v = [x.reshape(n, d).float() for x in vs]
        if batched:
            raw_k, raw_v = torch.stack(raw_k), torch.stack(raw_v)
        dq = [torch.empty_like(q) for q in qs]
        dk = [torch.zeros_like(x) for x in raw_k]
        dv = [torch.zeros_like(x) for x in raw_v]
        if dense:
            for rank in range(4):
                grads = _prefix(qs[rank], ks[rank], vs[rank], dy[rank], dense)
                for target, g in zip((dq[rank], dk[rank], dv[rank]), grads, strict=True):
                    target[:dense].copy_(g)
        off = torch.arange(4, device=qs[0].device)
        pos = torch.arange(n, device=qs[0].device)
        for lo in range(dense, n, 128):
            s = slice(lo, min(lo + 128, n))
            mask = _selection(selection[s], pos[s], off, n)
            x = [q[s].float().reshape(-1, d) for q in qs]
            g = [y[s].float().reshape(-1, d) for y in dy]
            if batched:
                a, b, c = _batched(torch.stack(x), torch.stack(g), raw_k, raw_v, mask, h, d**-0.5)
                updates = zip(a, b, c, strict=True)
            else:
                updates = (_one(x[i], g[i], raw_k[i], raw_v[i], mask, h, d**-0.5) for i in range(4))
            for rank, (a, b, c) in enumerate(updates):
                dq[rank][s].copy_(a.reshape(-1, h, d))
                dk[rank].add_(b)
                dv[rank].add_(c)
        return tuple(
            dq
            + [g.to(x.dtype).reshape_as(x) for g, x in zip(dk, ks, strict=True)]
            + [g.to(x.dtype).reshape_as(x) for g, x in zip(dv, vs, strict=True)]
        )
