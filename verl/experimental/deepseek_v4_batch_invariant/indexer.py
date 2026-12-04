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
import torch_npu
from scipy.linalg import hadamard
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf
from vllm_ascend.models.deepseek_v4.indexer import rotate_activation

from .compressor import compress_module, wrap_compression_weights


class SharedIndexerScorer(torch.nn.Module):
    def __init__(self, source):
        super().__init__()
        self.weights_proj = source.weights_proj
        self.scale = source.softmax_scale * source.weights_scaling

    def forward(self, x):
        return self.weights_proj(x) * self.scale


class SharedIndexer(hf.DeepseekV4Indexer):
    def __init__(self, config):
        super().__init__(config)
        wrap_compression_weights(self)
        self.scorer = SharedIndexerScorer(self.scorer)

    @torch.no_grad()
    def forward(self, hidden_states, q_residual, position_ids, past_key_values, layer_idx):
        assert past_key_values is None
        b, t, _ = hidden_states.shape
        d = self.head_dim
        h = self.num_heads
        n = t // 4
        if not n:
            return torch.full((b, t, self.index_topk), -1, dtype=torch.int32, device=hidden_states.device)
        kv = compress_module(self, hidden_states)[:, 0]
        cos, sin = self.rotary_emb(hidden_states, position_ids, layer_type="compress")
        q = self.q_b_proj(q_residual).view(b, t, h, d).transpose(1, 2)
        q = hf.apply_rotary_pos_emb(q, cos, sin).transpose(1, 2).contiguous()
        had = torch.tensor(hadamard(d), device=q.device, dtype=torch.bfloat16)
        q = rotate_activation(q, had)
        kv = rotate_activation(kv, had)
        weights = self.scorer(hidden_states).half()
        rows = []
        for i in range(b):
            qq, qs = torch_npu.npu_dynamic_quant(q[i], dst_type=torch.int8)
            kk, ks = torch_npu.npu_dynamic_quant(kv[i], dst_type=torch.int8)
            cap = ((n + 31) // 32) * 32
            cache = torch.nn.functional.pad(kk, (0, 0, 0, cap - n)).reshape(-1, 32, 1, d).contiguous()
            scales = torch.nn.functional.pad(ks, (0, cap - n)).reshape(-1, 32, 1).half().contiguous()
            table = torch.arange(cap // 32, dtype=torch.int32, device=q.device)[None]
            cu = torch.tensor([0, t], dtype=torch.int32, device=q.device)
            used = torch.tensor([n], dtype=torch.int32, device=q.device)
            res = torch.tensor([t % 4], dtype=torch.int32, device=q.device)
            meta = torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(
                num_heads_q=h,
                num_heads_k=1,
                head_dim=d,
                topk=self.index_topk,
                quant_mode=2,
                cu_seqlens_q=cu,
                seqused_k=used,
                cmp_residual_k=res,
                batch_size=1,
                max_seqlen_q=t,
                max_seqlen_k=n,
                layout_q="TND",
                layout_k="PA_BBND",
                mask_mode=3,
                cmp_ratio=4,
                device=str(q.device),
            )
            out = torch.ops._C_ascend.npu_quant_lightning_indexer_v2(
                query=qq,
                key=cache,
                weights=weights[i],
                query_dequant_scale=qs.half(),
                key_dequant_scale=scales,
                topk=self.index_topk,
                quant_mode=2,
                cu_seqlens_q=cu,
                seqused_k=used,
                cmp_residual_k=res,
                block_table=table,
                metadata=meta,
                layout_q="TND",
                layout_k="PA_BBND",
                mask_mode=3,
                cmp_ratio=4,
                return_value=0,
            )[0]
            rows.append(out.reshape(t, -1))
        return torch.stack(rows)
