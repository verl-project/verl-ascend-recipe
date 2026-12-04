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

from .serving_token_compressor import token_compressor


def native_compress(x, wkv, wgate, ape, norm, sin, cos, ratio, eps):
    # Ascend Compressor requires FP32 norm weights, as does serving RMSNorm.
    # Top32 checkpoints can store them in BF16; Compress.backward returns the
    # gradient in the original parameter dtype saved by the autograd function.
    norm = norm.float()
    t = x.shape[0]
    d = norm.numel()
    coff = 2 if ratio == 4 else 1
    block = 2 if ratio == 4 else 8
    pages = (t + block - 1) // block
    state = torch.zeros((pages + 1, block, 2 * coff * d), dtype=torch.float32, device=x.device)
    table = torch.arange(1, pages + 1, dtype=torch.int32, device=x.device)[None]
    kw = dict(
        cu_seqlens=torch.tensor([0, t], dtype=torch.int32, device=x.device),
        seqused=None,
        start_pos=torch.zeros(1, dtype=torch.int32, device=x.device),
        state_block_table=table,
        rope_head_dim=sin.shape[-1],
        cmp_ratio=ratio,
        coff=coff,
        norm_eps=eps,
        rotary_mode=2,
        cache_mode=1,
    )
    return token_compressor(torch.ops._C_ascend.compressor, x, wkv, wgate, state, ape, norm, sin, cos, **kw)[
        : t // ratio
    ]


def mathematical_compress(x, wkv, wgate, ape, norm, sin, cos, ratio, eps):
    n = x.shape[0] // ratio
    d = norm.numel()
    used = n * ratio
    if not n:
        return x[:0, :d]
    kv = torch.nn.functional.linear(x[:used], wkv).reshape(n, ratio, -1)
    gate = torch.nn.functional.linear(x[:used], wgate).reshape(n, ratio, -1) + ape
    if ratio == 4:
        kv = torch.cat([torch.cat([torch.zeros_like(kv[:1, :, :d]), kv[:-1, :, :d]], 0), kv[:, :, d:]], 1)
        gate = torch.cat(
            [torch.cat([torch.full_like(gate[:1, :, :d], float("-inf")), gate[:-1, :, :d]], 0), gate[:, :, d:]], 1
        )
    z = (kv * gate.softmax(dim=1)).sum(dim=1)
    z = z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + eps) * norm
    rd = sin.shape[-1]
    rope = z[:, -rd:]
    rotated = torch.stack([-rope[:, 1::2], rope[:, ::2]], -1).flatten(-2)
    return torch.cat([z[:, :-rd], rope * cos[:n] + rotated * sin[:n]], -1)


class Compress(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wkv, wgate, ape, norm, sin, cos, ratio, eps):
        ctx.save_for_backward(x, wkv, wgate, ape, norm, sin, cos)
        ctx.ratio = ratio
        ctx.eps = eps
        return native_compress(x, wkv, wgate, ape, norm, sin, cos, ratio, eps)

    @staticmethod
    def backward(ctx, grad):
        saved = ctx.saved_tensors
        with torch.enable_grad():
            args = [v.detach().float().requires_grad_() for v in saved[:5]]
            y = mathematical_compress(*args, saved[5], saved[6], ctx.ratio, ctx.eps)
            gs = torch.autograd.grad(y, args, grad.float(), allow_unused=True)
        return (
            *(None if g is None else g.to(v.dtype) for g, v in zip(gs, saved[:5], strict=True)),
            None,
            None,
            None,
            None,
        )


class CompressionWeight(torch.nn.Module):
    # Calling the owning module is required for FSDP pre/post forward hooks.
    def __init__(self, source):
        super().__init__()
        self.weight = torch.nn.Parameter(source.weight.detach().clone(), requires_grad=source.weight.requires_grad)
        self.weight.__dict__.update(source.weight.__dict__)
        self.eps = getattr(source, "eps", 1e-6)

    def forward(self, x):
        return x, self.weight.clone()


def wrap_compression_weights(module):
    for name in ["kv_proj", "gate_proj", "kv_norm"]:
        setattr(module, name, CompressionWeight(getattr(module, name)))


def compress_module(module, x):
    b, t, _ = x.shape
    ratio = module.compress_rate
    n = t // ratio
    # Every rank must enter the same FSDP parameter owners, including ranks
    # with no completed compression window.
    x, wkv = module.kv_proj(x)
    x, wgate = module.gate_proj(x)
    x, norm = module.kv_norm(x)
    if not n:
        # Preserve zero gradients and backward hooks for the empty branch.
        zero = x.reshape(-1)[:1].sum() * 0
        for weight in (wkv, wgate, module.position_bias, norm):
            zero = zero + weight.reshape(-1)[:1].to(x.dtype).sum() * 0
        return x.new_empty((b, 1, 0, module.head_dim)) + zero
    positions = (torch.arange(n + 1, device=x.device) * ratio)[None]
    cos, sin = module.rotary_emb(x, positions, layer_type="compress")
    cos = cos[0].repeat_interleave(2, -1).contiguous()
    sin = sin[0].repeat_interleave(2, -1).contiguous()
    return torch.stack(
        [
            Compress.apply(x[i], wkv, wgate, module.position_bias, norm, sin, cos, ratio, module.kv_norm.eps)
            for i in range(b)
        ]
    )[:, None]


class SharedHCA(hf.DeepseekV4HCACompressor):
    def __init__(self, config):
        super().__init__(config)
        wrap_compression_weights(self)

    def forward(self, hidden_states, q_residual, position_ids, past_key_values, layer_idx):
        assert past_key_values is None
        assert torch.equal(position_ids[0], torch.arange(hidden_states.shape[1], device=hidden_states.device))
        compressed = compress_module(self, hidden_states)
        n = compressed.shape[2]
        visible = (
            torch.arange(n, device=hidden_states.device)[None, None, None, :]
            < ((position_ids + 1) // self.compress_rate)[:, None, :, None]
        )
        mask = compressed.new_zeros(visible.shape).masked_fill(~visible, float("-inf"))
        return compressed, mask


class SharedCSA(hf.DeepseekV4CSACompressor):
    def __init__(self, config):
        super().__init__(config)
        wrap_compression_weights(self)

    def forward(self, hidden_states, q_residual, position_ids, past_key_values, layer_idx):
        assert past_key_values is None
        compressed = compress_module(self, hidden_states)
        n = compressed.shape[2]
        indices = self.indexer(hidden_states, q_residual, position_ids, None, layer_idx)
        safe = torch.where(indices >= 0, indices, torch.full_like(indices, n)).long()
        bias = compressed.new_full((hidden_states.shape[0], 1, hidden_states.shape[1], n + 1), float("-inf"))
        bias.scatter_(-1, safe[:, None], 0.0)
        # Preserve native top-k order; mask is only used for independent backward.
        self._native_indices = indices
        return compressed, bias[..., :n]
