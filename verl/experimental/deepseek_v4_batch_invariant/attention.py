# Copyright 2026 The verl contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import torch
from vllm_ascend.utils import enable_custom_op


def native_sparse_prefill(q, kv, sinks, scale, window, ratio=1, indices=None):
    enable_custom_op()
    # Native dense training tensors are packed into the same logical page order
    # as canonical vLLM KV pages; no stored inference activations are consumed.
    b, h, t, d = q.shape
    outputs = []
    for i in range(b):
        query = q[i].transpose(0, 1).contiguous()
        original = kv[i, 0, :t]
        block = 32
        capacity = ((t + block - 1) // block) * block
        cache = torch.nn.functional.pad(original, (0, 0, 0, capacity - t)).reshape(-1, block, 1, d).contiguous()
        table = torch.arange(cache.shape[0], device=q.device, dtype=torch.int32)[None]
        cu = torch.tensor([0, t], device=q.device, dtype=torch.int32)
        used = cu[1:]
        args = dict(
            ori_kv=cache,
            ori_block_table=table,
            cu_seqlens_q=cu,
            seqused_kv=used,
            sinks=sinks,
            softmax_scale=scale,
            cmp_ratio=ratio,
            ori_mask_mode=4,
            ori_win_left=window - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="PA_ND",
        )
        if ratio > 1:
            cmp = kv[i, 0, t:]
            cn = cmp.shape[0]
            ccap = max(block, ((cn + block - 1) // block) * block)
            args["cmp_kv"] = torch.nn.functional.pad(cmp, (0, 0, 0, ccap - cn)).reshape(-1, block, 1, d).contiguous()
            args["cmp_block_table"] = torch.arange(ccap // block, device=q.device, dtype=torch.int32)[None]
            args["cmp_mask_mode"] = 3
            if indices is not None:
                args["cmp_sparse_indices"] = indices[i, :, None, :].int().contiguous()
        args["metadata"] = torch.ops._C_ascend.npu_sparse_attn_sharedkv_metadata(
            num_heads_q=h,
            num_heads_kv=1,
            head_dim=d,
            cu_seqlens_q=cu,
            cu_seqlens_ori_kv=None,
            cu_seqlens_cmp_kv=None,
            seqused_q=used,
            seqused_kv=used,
            max_seqlen_q=t,
            max_seqlen_kv=t,
            batch_size=1,
            cmp_topk=indices.shape[-1] if indices is not None else 0,
            cmp_ratio=ratio,
            ori_mask_mode=4,
            cmp_mask_mode=3,
            ori_win_left=window - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="PA_ND",
            has_ori_kv=True,
            has_cmp_kv=ratio > 1,
            device=str(q.device),
        )
        outputs.append(torch.ops._C_ascend.npu_sparse_attn_sharedkv(query, **args)[0])
    return torch.stack(outputs)


class SparsePrefill(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kv, sinks, mask, scale, window, ratio=1, indices=None):
        ctx.save_for_backward(q, kv, sinks, mask)
        ctx.scale = scale
        ctx.nargs = len(ctx.needs_input_grad)
        return native_sparse_prefill(q, kv, sinks, scale, window, ratio, indices)

    @staticmethod
    def backward(ctx, grad):
        q, kv, sinks, mask = ctx.saved_tensors
        with torch.enable_grad():
            qf = q.detach().float().requires_grad_()
            kf = kv.detach().float().requires_grad_()
            sf = sinks.detach().float().requires_grad_()
            scores = torch.matmul(qf, kf.transpose(-1, -2)) * ctx.scale + mask.float()
            sink = sf.view(1, -1, 1, 1).expand(scores.shape[:-1] + (1,))
            probs = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
            output = torch.matmul(probs, kf).transpose(1, 2)
            dq, dk, ds = torch.autograd.grad(output, (qf, kf, sf), grad.float())
        return (dq.to(q.dtype), dk.to(kv.dtype), ds.to(sinks.dtype), None, None, None, None, None)[: ctx.nargs]


def attention(module, q, k, v, mask, scaling, dropout=0.0, **kw):
    assert dropout == 0
    ratio = module.compressor.compress_rate if module.compressor is not None else 1
    indices = getattr(module.compressor, "_native_indices", None)
    return SparsePrefill.apply(q, k, module.sinks, mask, scaling, module.sliding_window, ratio, indices), None
