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


def canonical_paged_attention(original, q, **kw):
    cu = kw["cu_seqlens_q"].tolist()
    used = kw["seqused_kv"].tolist()
    results = []
    for i, (begin, end) in enumerate(zip(cu[:-1], cu[1:], strict=True)):
        length = end - begin
        if not length:
            continue
        sub = dict(kw)
        for pre in ("ori", "cmp"):
            if kw.get(pre + "_kv") is None:
                continue
            table = kw[pre + "_block_table"][i]
            sub[pre + "_kv"] = kw[pre + "_kv"].index_select(0, table.clamp_min(0).long()).contiguous()
            sub[pre + "_block_table"] = torch.arange(table.numel(), dtype=table.dtype, device=q.device).unsqueeze(0)
        for name in ("cmp_sparse_indices", "ori_sparse_indices"):
            if kw.get(name) is not None:
                sub[name] = kw[name][begin:end].contiguous()
        sub["cu_seqlens_q"] = torch.tensor([0, length], dtype=torch.int32, device=q.device)
        sub["seqused_kv"] = kw["seqused_kv"][i : i + 1]
        sub.pop("cu_seqlens_ori_kv", None)
        sub.pop("cu_seqlens_cmp_kv", None)
        sub["metadata"] = torch.ops._C_ascend.npu_sparse_attn_sharedkv_metadata(
            num_heads_q=q.shape[1],
            num_heads_kv=1,
            head_dim=q.shape[-1],
            cu_seqlens_q=sub["cu_seqlens_q"],
            cu_seqlens_ori_kv=None,
            cu_seqlens_cmp_kv=None,
            seqused_q=torch.tensor([length], dtype=torch.int32, device=q.device),
            seqused_kv=sub["seqused_kv"],
            max_seqlen_q=length,
            max_seqlen_kv=used[i],
            batch_size=1,
            cmp_topk=kw["cmp_sparse_indices"].shape[-1] if kw.get("cmp_sparse_indices") is not None else 0,
            cmp_ratio=kw["cmp_ratio"],
            ori_mask_mode=kw["ori_mask_mode"],
            cmp_mask_mode=kw.get("cmp_mask_mode", 3),
            ori_win_left=kw["ori_win_left"],
            ori_win_right=kw["ori_win_right"],
            layout_q="TND",
            layout_kv="PA_ND",
            has_ori_kv=True,
            has_cmp_kv=kw.get("cmp_kv") is not None,
            device=str(q.device),
        )
        results.append(original(q[begin:end].contiguous(), **sub)[0])
    return (torch.cat(results),)


class PagedWorker:
    def install_batch_invariance(self):
        from dataclasses import replace

        from .serving_compressor import CompressorWorker

        CompressorWorker.install_batch_invariance(self)
        for layer in self.model_runner.model.model.layers:
            from vllm.model_executor.models.utils import PPMissingLayer

            if isinstance(layer, PPMissingLayer):
                continue
            impl = layer.self_attn.dsa_attn.dsa_attn.impl
            original_plan = impl.get_kv_plan

            def get_plan(original_plan=original_plan):
                plan = original_plan()
                original_op = plan.sparse_attn_op

                def wrapped(q, **kw):
                    return canonical_paged_attention(original_op, q, **kw)

                return replace(plan, sparse_attn_op=wrapped)

            impl.get_kv_plan = get_plan
        return "MHC v2, per-request compressor, canonical virtual KV pages"
