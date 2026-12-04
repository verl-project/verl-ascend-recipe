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


def token_compressor(original, x, wkv, wgate, state, ape, norm, sin, cos, **kw):
    # Fix accumulation order for C4 and C128 across prefill/decode boundaries.
    # Native C128 full-prefill output can change when future tokens are appended.
    cu = kw["cu_seqlens"].tolist()
    starts = kw["start_pos"].tolist()
    ratio = kw["cmp_ratio"]
    out = torch.zeros(
        (min(x.shape[0], x.shape[0] // ratio + len(starts)), norm.numel()), dtype=x.dtype, device=x.device
    )
    cu_one = torch.tensor([0, 1], dtype=kw["cu_seqlens"].dtype, device=x.device)
    zero_sin = torch.zeros((1, sin.shape[-1]), dtype=sin.dtype, device=x.device)
    zero_cos = torch.zeros_like(zero_sin)
    offset = 0
    for i, (begin, end) in enumerate(zip(cu[:-1], cu[1:], strict=True)):
        sub = dict(kw)
        sub["cu_seqlens"] = cu_one
        sub["state_block_table"] = kw["state_block_table"][i : i + 1]
        for t in range(begin, end):
            position = starts[i] + t - begin
            emit = (position + 1) % ratio == 0
            sub["start_pos"] = torch.tensor([position], dtype=kw["start_pos"].dtype, device=x.device)
            result = original(
                x[t : t + 1],
                wkv,
                wgate,
                state,
                ape,
                norm,
                sin[offset : offset + 1] if emit else zero_sin,
                cos[offset : offset + 1] if emit else zero_cos,
                **sub,
            )
            if emit:
                out[offset : offset + 1] = result[:1]
                offset += 1
    return out


class TokenWorker:
    def install_batch_invariance(self):
        if getattr(self, "_deepseek_v4_batch_invariant_installed", False):
            return "DeepSeek V4 batch invariance already installed"
        from .serving_attention import PagedWorker

        # PagedWorker installs the per-request wrapper. Capture the original packet before wrapping to avoid nesting it.
        original = torch.ops._C_ascend.compressor
        PagedWorker.install_batch_invariance(self)

        def wrapped(*args, **kw):
            return token_compressor(original, *args, **kw)

        torch.ops._C_ascend.compressor = wrapped
        self._deepseek_v4_batch_invariant_installed = True
        return "shared mHC, token-order C4/C128 compressor, canonical KV pages"
