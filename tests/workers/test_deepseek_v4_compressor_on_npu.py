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
import pytest
import torch


@pytest.mark.parametrize("ratio,head_dim,length", [(4, 128, 9), (4, 512, 17), (128, 512, 129)])
@pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float32])
def test_checkpoint_norm_dtype_forward_and_backward(ratio, head_dim, length, norm_dtype):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    from vllm_ascend.utils import bootstrap_custom_op_env

    bootstrap_custom_op_env()
    pytest.importorskip("vllm_ascend.vllm_ascend_C")
    from verl.experimental.deepseek_v4_batch_invariant.compressor import Compress

    torch.manual_seed(811)
    width = 4096
    out_dim = head_dim * (2 if ratio == 4 else 1)
    base = [
        torch.randn(length, width).bfloat16(),
        (torch.randn(out_dim, width) / width**0.5).bfloat16(),
        (torch.randn(out_dim, width) / width**0.5).bfloat16(),
        torch.randn(ratio, out_dim) * 0.1,
        (torch.randn(head_dim) * 0.1 + 1).to(norm_dtype),
    ]
    angle = torch.randn(length // ratio + 1, 32)
    sin = angle.sin().repeat_interleave(2, -1).npu()
    cos = angle.cos().repeat_interleave(2, -1).npu()
    actual_args = [v.npu().requires_grad_() for v in base]
    serving_args = [v.npu().requires_grad_() for v in base[:4]]
    serving_args.append(base[4].float().npu().requires_grad_())
    actual = Compress.apply(*actual_args, sin, cos, ratio, 1e-6)
    expected = Compress.apply(*serving_args, sin, cos, ratio, 1e-6)
    assert torch.equal(actual.cpu().view(torch.int16), expected.cpu().view(torch.int16))
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, actual_args, grad)
    expected_grads = torch.autograd.grad(expected, serving_args, grad)
    for result, reference, parameter in zip(actual_grads, expected_grads, actual_args, strict=True):
        assert result.dtype == parameter.dtype
        assert torch.isfinite(result).all()
        assert torch.count_nonzero(result) > 0
        assert torch.equal(result.cpu(), reference.to(result.dtype).cpu())


def test_c128_prefix_is_unchanged_when_future_tokens_are_appended():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    from vllm_ascend.utils import bootstrap_custom_op_env

    bootstrap_custom_op_env()
    pytest.importorskip("vllm_ascend.vllm_ascend_C")
    from verl.experimental.deepseek_v4_batch_invariant.compressor import native_compress

    torch.manual_seed(811)
    x = torch.randn(600, 4096).bfloat16().npu()
    weights = [
        (torch.randn(512, 4096) / 64).bfloat16().npu(),
        (torch.randn(512, 4096) / 64).bfloat16().npu(),
        (torch.randn(128, 512) * 0.1).npu(),
        (torch.randn(512) * 0.1 + 1).npu(),
    ]
    angle = torch.randn(5, 32)
    sin = angle.sin().repeat_interleave(2, -1).npu()
    cos = angle.cos().repeat_interleave(2, -1).npu()
    full = native_compress(x, *weights, sin, cos, 128, 1e-6)
    for length in (128, 256, 512):
        rows = length // 128 + 1
        prefix = native_compress(x[:length], *weights, sin[:rows], cos[:rows], 128, 1e-6)
        assert torch.equal(prefix.cpu().view(torch.int16), full[: length // 128].cpu().view(torch.int16))
