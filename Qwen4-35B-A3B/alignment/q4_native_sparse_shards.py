"""Apply the image's inference GBSA to all four tensor-parallel shards of a training sequence."""

from functools import lru_cache

import torch
import torch.nn.functional as F
from q4_gbsa import qsa_gbsa_attention


@lru_cache(maxsize=8)
def _geometry(device, stream, tokens, shards):
    pages = (tokens + 127) // 128
    with torch.inference_mode(False), torch.no_grad():
        table = torch.arange(shards * pages, device=device, dtype=torch.int32).view(shards, pages)
        req = torch.arange(shards, device=device, dtype=torch.int32).repeat_interleave(tokens)
        pos = torch.arange(tokens, device=device, dtype=torch.int32).repeat(shards)
        lens = torch.full((shards,), tokens, device=device, dtype=torch.int32)
        cu = torch.arange(shards + 1, device=device, dtype=torch.int64) * tokens
    return table, req, pos, lens, cu


def _forward(selection, queries, keys, values):
    n = len(queries[0])
    shards = len(queries)
    device = queries[0].device
    table, req, pos, lens, cu = _geometry(device, torch.npu.current_stream(device).npu_stream, n, shards)

    def cache(parts):
        joined = torch.stack([part.reshape(n, 256) for part in parts])
        return F.pad(joined, (0, 0, 0, (-n) % 128)).view(-1, 128, 1, 256)

    ids = selection if shards == 1 else selection.repeat(shards, 1)
    q = queries[0].contiguous() if shards == 1 else torch.cat(queries)
    out = torch.empty_like(q)
    with torch.autocast("npu", enabled=False):
        qsa_gbsa_attention(
            q, cache(keys), cache(values), ids, table, req, pos, lens, out, query_start_loc=cu, max_query_len=n
        )
    return out.split(n)


class SparseShards(torch.autograd.Function):
    @staticmethod
    def forward(ctx, selection, *qkv):
        ctx.save_for_backward(selection, *qkv)
        return _forward(selection, qkv[:4], qkv[4:8], qkv[8:])

    @staticmethod
    def backward(ctx, *dy):
        from q4_sparse_backward import backward

        selection, *qkv = ctx.saved_tensors
        if 2048 < len(qkv[0]) <= 3072:
            from q4_four_sparse_grad import four

            grads = four(qkv[:4], qkv[4:8], qkv[8:], selection, dy, split_prefix=True, batched=False)
            return (None, *grads)
        gradients = [backward(qkv[i], qkv[4 + i], qkv[8 + i], selection, dy[i])[:3] for i in range(4)]
        result = []
        for field, inputs in enumerate((qkv[:4], qkv[4:8], qkv[8:])):
            for rank, tensor in enumerate(inputs):
                result.append(gradients[rank][field].reshape_as(tensor))
        return (None, *result)
