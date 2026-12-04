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
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf

from .mhc import pre


class SharedHyperConnection(hf.DeepseekV4HyperConnection):
    def forward(self, hidden_streams):
        iterations = self.hc_sinkhorn_iters if hasattr(self, "hc_sinkhorn_iters") else self.sinkhorn_iters
        eps = self.hc_eps if hasattr(self, "hc_eps") else self.eps
        collapsed, p, c = pre(
            hidden_streams, self.fn, self.scale, self.base, self.hc_mult, iterations, self.input_norm.eps, eps
        )
        return p, c, collapsed
