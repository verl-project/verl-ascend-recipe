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
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf

from .attention import attention
from .grouped_linear import SharedGroupedLinear
from .hyperconnection import SharedHyperConnection
from .mhc import post
from .moe import install as install_moe
from .rope import SharedRotaryEmbedding


class SharedRMSNorm(hf.DeepseekV4RMSNorm):
    def forward(self, x, return_fp32=False):
        output = super().forward(x)
        return (output, output.float()) if return_fp32 else output


class SharedUnweightedNorm(hf.DeepseekV4UnweightedRMSNorm):
    def forward(self, x):
        return torch_npu.npu_rms_norm(
            x.contiguous(), torch.ones(x.shape[-1], dtype=x.dtype, device=x.device), self.eps
        )[0]


class SharedDecoder(hf.DeepseekV4DecoderLayer):
    def forward(self, hidden_states, input_ids=None, **kwargs):
        if hidden_states.shape[0] != 1:
            raise ValueError("DeepSeek V4 alignment requires one complete sequence per microbatch")
        p, c, x = self.attn_hc(hidden_states)
        output, _ = self.self_attn(self.input_layernorm(x), **kwargs)
        hidden_states = post(output, hidden_states, p, c)
        p, c, x = self.ffn_hc(hidden_states)
        normalized, fp32 = self.post_attention_layernorm(x, return_fp32=True)
        output = self.mlp(normalized, input_ids=input_ids, hidden_states_fp32=fp32)
        return post(output, hidden_states, p, c)


def install():
    hf.eager_attention_forward = attention
    from .compressor import SharedCSA, SharedHCA
    from .indexer import SharedIndexer

    hf.DeepseekV4Indexer = SharedIndexer
    hf.COMPRESSOR_CLASSES["compressed_sparse_attention"] = SharedCSA
    hf.COMPRESSOR_CLASSES["heavily_compressed_attention"] = SharedHCA
    hf.DeepseekV4HyperConnection = SharedHyperConnection
    hf.DeepseekV4DecoderLayer = SharedDecoder
    hf.DeepseekV4RMSNorm = SharedRMSNorm
    hf.DeepseekV4UnweightedRMSNorm = SharedUnweightedNorm
    hf.DeepseekV4RotaryEmbedding = SharedRotaryEmbedding
    hf.DeepseekV4GroupedLinear = SharedGroupedLinear
    install_moe()
