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


def per_request_compressor(original, x, wkv, wgate, state, ape, norm, sin, cos, **kw):
    cu = kw["cu_seqlens"].tolist()
    starts = kw["start_pos"].tolist()
    ratio = kw["cmp_ratio"]
    batch = len(cu) - 1
    if batch == 1:
        return original(x, wkv, wgate, state, ape, norm, sin, cos, **kw)
    out = torch.zeros((min(x.shape[0], x.shape[0] // ratio + batch), norm.numel()), dtype=x.dtype, device=x.device)
    offset = 0
    for i, (begin, end) in enumerate(zip(cu[:-1], cu[1:], strict=True)):
        length = end - begin
        if not length:
            continue
        count = (starts[i] + length) // ratio - starts[i] // ratio
        rows = min(length, length // ratio + 1)
        sin_part = torch.zeros((rows, sin.shape[-1]), dtype=sin.dtype, device=sin.device)
        cos_part = torch.zeros_like(sin_part)
        sin_part[:count] = sin[offset : offset + count]
        cos_part[:count] = cos[offset : offset + count]
        sub = dict(kw)
        sub.update(
            cu_seqlens=torch.tensor([0, length], dtype=kw["cu_seqlens"].dtype, device=x.device),
            start_pos=kw["start_pos"][i : i + 1],
            state_block_table=kw["state_block_table"][i : i + 1],
        )
        part = original(x[begin:end], wkv, wgate, state, ape, norm, sin_part, cos_part, **sub)
        out[offset : offset + count] = part[:count]
        offset += count
    return out


class CompressorWorker:
    def install_batch_invariance(self):
        from .serving_mhc import CandidateWorker

        CandidateWorker.install_batch_invariance(self)
        original = torch.ops._C_ascend.compressor

        def wrapped(*args, **kw):
            return per_request_compressor(original, *args, **kw)

        torch.ops._C_ascend.compressor = wrapped
        return "MHC v2 and per-request compressor diagnostic"
