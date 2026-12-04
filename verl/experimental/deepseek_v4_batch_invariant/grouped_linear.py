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


class GroupedProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return torch_npu.npu_transpose_batchmatmul(
            x,
            weight,
            bias=None,
            scale=None,
            perm_x1=(1, 0, 2),
            perm_x2=(0, 1, 2),
            perm_y=(1, 0, 2),
            batch_split_factor=1,
        )

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        g = grad.transpose(0, 1)
        dx = torch.bmm(g, w.transpose(1, 2)).transpose(0, 1)
        dw = torch.bmm(x.transpose(0, 1).transpose(1, 2), g)
        return dx, dw


class SharedGroupedLinear(hf.DeepseekV4GroupedLinear):
    def forward(self, x):
        shape = x.shape[:-2]
        d = x.shape[-1]
        weight = self.weight.reshape(self.n_groups, -1, d).transpose(1, 2)
        return GroupedProjection.apply(x.reshape(-1, self.n_groups, d), weight).reshape(*shape, self.n_groups, -1)
