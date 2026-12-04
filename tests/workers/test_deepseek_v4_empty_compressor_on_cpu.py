"""Short sequences must retain FSDP forward/backward participation."""

import pytest
import torch


@pytest.mark.parametrize("length", [0, 1, 127])
def test_empty_window_enters_parameter_owners_and_returns_zero_gradients(length):
    pytest.importorskip("transformers.models.deepseek_v4.modeling_deepseek_v4")
    from verl.experimental.deepseek_v4_batch_invariant.compressor import CompressionWeight, compress_module

    model = torch.nn.Module()
    model.compress_rate = 128
    model.head_dim = 8
    model.kv_proj = CompressionWeight(torch.nn.Linear(4, 8, bias=False, dtype=torch.bfloat16))
    model.gate_proj = CompressionWeight(torch.nn.Linear(4, 8, bias=False, dtype=torch.bfloat16))
    norm = torch.nn.Module()
    norm.weight = torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
    model.kv_norm = CompressionWeight(norm)
    model.position_bias = torch.nn.Parameter(torch.zeros(128, 8))
    forward_calls = []
    backward_calls = []
    for name, owner in model.named_children():
        owner.register_forward_hook(lambda m, a, o, name=name: forward_calls.append(name))
        owner.register_full_backward_hook(lambda m, gi, go, name=name: backward_calls.append(name))
    x = torch.randn(1, length, 4, dtype=torch.bfloat16, requires_grad=True)
    output = compress_module(model, x)
    assert output.shape == (1, 1, 0, 8)
    assert output.dtype == x.dtype
    assert forward_calls == ["kv_proj", "gate_proj", "kv_norm"]
    output.sum().backward()
    assert backward_calls == ["kv_norm", "gate_proj", "kv_proj"]
    for parameter in [x, *model.parameters()]:
        assert parameter.grad is not None
        assert torch.count_nonzero(parameter.grad) == 0
