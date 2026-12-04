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
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf
from vllm_ascend.ops.rope_dsv4 import ComplexExpRotaryEmbedding


class SharedRotaryEmbedding(hf.DeepseekV4RotaryEmbedding):
    @torch.no_grad()
    def forward(self, x, position_ids, layer_type=None):
        params = self.config.rope_parameters["compress"]
        base = self.config.rope_parameters[layer_type]["rope_theta"]
        dim = int(self.config.head_dim * self.config.rope_parameters[layer_type].get("partial_rotary_factor", 1.0))
        with torch.device(x.device):
            inv = ComplexExpRotaryEmbedding.precompute_freqs_cis(
                dim,
                params["original_max_position_embeddings"],
                params["original_max_position_embeddings"],
                base,
                params["factor"],
                params.get("beta_fast", 32),
                params.get("beta_slow", 1),
            )
        freq = position_ids.float().unsqueeze(-1) * inv
        return freq.cos(), freq.sin()
