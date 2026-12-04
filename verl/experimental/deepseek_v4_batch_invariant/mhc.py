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


def sum_four(x, dim, keepdim=True):
    parts = x.unbind(dim)
    result = ((parts[0] + parts[1]) + parts[2]) + parts[3]
    return result.unsqueeze(dim) if keepdim else result


def sum_tree(x):
    while x.shape[-1] > 1:
        x = x[..., 0::2] + x[..., 1::2]
    return x


def pre(x, weight, scale, base, hc_mult, iterations, norm_eps, hc_eps):
    assert hc_mult == 4
    x_float = x.float()
    flat = x_float.flatten(-2)
    flat = flat * torch.rsqrt(sum_tree(flat * flat) / flat.shape[-1] + norm_eps)
    mixes = torch.mm(flat.reshape(-1, flat.shape[-1]), weight.float().t()).reshape(*flat.shape[:-1], weight.shape[0])
    pre_logits, post_logits, comb_logits = mixes.split([4, 4, 16], -1)
    pre_base, post_base, comb_base = base.split([4, 4, 16])
    pre_weights = torch.sigmoid(pre_logits * scale[0] + pre_base) + hc_eps
    post_weights = 2 * torch.sigmoid(post_logits * scale[1] + post_base)
    logits = comb_logits.reshape(*x.shape[:-2], 4, 4) * scale[2] + comb_base.reshape(4, 4)
    exp_logits = torch.exp(logits - torch.amax(logits, dim=-1, keepdim=True))
    comb = exp_logits / sum_four(exp_logits, -1) + hc_eps
    comb = comb / (sum_four(comb, -2) + hc_eps)
    for _ in range(iterations - 1):
        comb = comb / (sum_four(comb, -1) + hc_eps)
        comb = comb / (sum_four(comb, -2) + hc_eps)
    collapsed = sum_four(pre_weights.unsqueeze(-1) * x_float, -2, False).to(x.dtype)
    return collapsed, post_weights, comb


def post(x, residual, post_weights, comb):
    result = x.unsqueeze(-2).float() * post_weights.unsqueeze(-1)
    for stream in range(4):
        result = result + residual[..., stream, :].float().unsqueeze(-2) * comb[..., stream, :].unsqueeze(-1)
    return result.to(x.dtype)
