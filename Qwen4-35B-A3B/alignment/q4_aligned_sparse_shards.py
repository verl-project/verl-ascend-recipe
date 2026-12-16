"""Batch the dense prefix of the four actor shards and preserve the aligned sparse suffix."""

import torch
import torch.nn.functional as F
from q4_actor_dense_shards import DenseShards
from q4_actor_geometry import packed_lengths, sequence
from q4_logical_sparse import logical
from q4_native_sparse_shards import SparseShards
from q4_sparse_attention import sparse_rows


class AlignedSparseShards(SparseShards):
    @staticmethod
    def forward(ctx, selection, *qkv):
        qs, ks, vs = qkv[:4], qkv[4:8], qkv[8:]
        n = len(qs[0])
        prefix = 2048
        if n <= prefix:
            raise ValueError("Expected at least one generated sparse row")
        ctx.save_for_backward(selection, *qkv)
        pos, req, cu, table, _ = sequence(qs[0].device, n)
        lens = cu[1:]
        suffix = slice(prefix, None)
        with torch.autocast("npu", enabled=False):
            leading = DenseShards.apply(*(x[:prefix] for x in qkv))
            result = []
            for q, k, v, head in zip(qs, ks, vs, leading, strict=True):

                def cache(x):
                    return F.pad(x.reshape(n, 256), (0, 0, 0, (-n) % 128)).view(-1, 128, 1, 256)

                tail = torch.empty_like(q[suffix])
                args = (q[suffix], cache(k), cache(v), selection[suffix], table, req[suffix], pos[suffix], lens, tail)
                if n - prefix >= 256:
                    bounds, _ = packed_lengths(q.device, n - prefix)
                    logical(*args, cu=bounds, max_query=n - prefix)
                else:
                    sparse_rows(*args)
                result.append(torch.cat((head, tail)))
        return tuple(result)
