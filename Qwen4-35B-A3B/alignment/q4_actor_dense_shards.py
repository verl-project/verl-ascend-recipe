"""Run the four actor attention shards as separate sequences in the same native operator."""

from functools import lru_cache

import torch
import torch.nn.functional as F
from q4_actor_geometry import dense_qsa
from q4_gbsa_whole_rows import whole_rows
from vllm_ascend.ops.gbsa import generic_block_sparse_attention, generic_block_sparse_attention_metadata
from vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation import prepare_qsa_gbsa_inputs


@lru_cache(maxsize=2)
def _dense_layout(device, stream, n):
    # Every layer visits all preceding positions for these rows. Only integer
    # coordinates and the CANN scheduling header are shared across weights.
    if not 1 <= n <= 2048:
        raise ValueError("Expected a dense Qwen4 attention prefix")
    pages = (n + 127) // 128
    with torch.inference_mode(False), torch.no_grad():
        opts = dict(device=device, dtype=torch.int32)
        table = torch.arange(4 * pages, **opts).view(4, pages)
        requests = torch.arange(4, **opts).repeat_interleave(n)
        pos = torch.arange(n, **opts).repeat(4)
        limits = torch.full((4,), n, **opts)
        starts = torch.arange(5, device=device, dtype=torch.int64) * n
        dense = dense_qsa(device, n).repeat(4, 1)
        ids, counts, visible, cu, table = prepare_qsa_gbsa_inputs(dense, pos, limits, requests, table, 1, starts)
        common = dict(
            cu_seqlens_q=cu,
            seqused_kv=visible,
            layout_q="TND",
            layout_kv="PA_BBND",
            layout_sparse_pattern=4,
            mask_mode=1,
            quant_mode=0,
            softmax_precision=0,
            residual_block_mode=1,
            is_consistent_topk=False,
        )
        header = generic_block_sparse_attention_metadata(
            ids, counts, 4, 1, 256, [1, 4], max_seqlen_q=n, max_seqlen_kv=pages * 128, **common
        )
        return ids, counts, table, whole_rows(header), common


class DenseShards(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *qkv):
        qs, ks, vs = qkv[:4], qkv[4:8], qkv[8:]
        n = len(qs[0])
        device = qs[0].device
        ids, counts, table, header, common = _dense_layout(device, torch.npu.current_stream(device).npu_stream, n)
        pad = (-n) % 128

        def cache(parts):
            buf = torch.stack([t.reshape(n, 256) for t in parts])
            return F.pad(buf, (0, 0, 0, pad)).view(-1, 128, 1, 256) if pad else buf.view(-1, 128, 1, 256)

        q = torch.cat(qs, 0)
        result = torch.empty_like(q)
        with torch.autocast("npu", enabled=False):
            generic_block_sparse_attention(
                q,
                cache(ks),
                cache(vs),
                ids,
                counts,
                [1, 4],
                block_table=table,
                metadata=header,
                softmax_scale=0.0625,
                out=result,
                **common,
            )
        ctx.save_for_backward(*qkv)
        return result.split(n, 0)

    @staticmethod
    def backward(ctx, *dy):
        qkv = ctx.saved_tensors
        with torch.enable_grad(), torch.autocast("npu", enabled=False):
            q = torch.stack(qkv[:4]).transpose(1, 2).contiguous().detach().requires_grad_()

            def repeat_keys(parts):
                flat = torch.stack([v.reshape(len(v), 256) for v in parts])
                return flat[:, None].expand(-1, 4, -1, -1).contiguous().detach().requires_grad_()

            k, v = repeat_keys(qkv[4:8]), repeat_keys(qkv[8:])
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            g = torch.stack(dy).transpose(1, 2).contiguous()
            dq, dk, dv = torch.autograd.grad(y, (q, k, v), g)
        grads = [*dq.transpose(1, 2).contiguous().unbind(), *dk.sum(1).unbind(), *dv.sum(1).unbind()]
        return tuple(g.reshape_as(x) for g, x in zip(grads, qkv, strict=True))
