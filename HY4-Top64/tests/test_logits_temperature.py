# Licensed under the Apache License, Version 2.0
from unittest.mock import patch

import pytest
import torch

from verl.workers.engine.megatron import transformer_impl


class _View(torch.autograd.Function):
    @staticmethod
    def forward(ctx, data):
        return data.view_as(data)

    @staticmethod
    def backward(ctx, grad):
        return grad


@pytest.mark.parametrize("requires_grad", [False, True])
def test_temperature_on_custom_autograd_view(requires_grad):
    x = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4).requires_grad_(requires_grad)
    logits = _View.apply(x).transpose(0, 1)
    temperature = torch.tensor([[1.0, 0.5, 2.0], [1.0, 2.0, 1.0]])
    expected = x.transpose(0, 1) / temperature.unsqueeze(-1)
    # Isolate scaling from distributed cross-entropy.
    with patch.object(transformer_impl, "vocab_parallel_log_probs_from_logits", lambda data, label: data):
        actual = transformer_impl.MegatronEngineWithLMHead._lm_head_logits_processor(
            None,
            logits,
            torch.zeros((2, 3), dtype=torch.long),
            temperature,
            calculate_sum_pi_squared=False,
            calculate_entropy=False,
            distillation_use_topk=False,
            distillation_only=False,
            logits_processor_func=None,
            batch=None,
            data_format="thd",
        )["log_probs"]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if requires_grad:
        grad = torch.autograd.grad(actual.sum(), x)[0]
        reference = torch.autograd.grad(expected.sum(), x)[0]
        torch.testing.assert_close(grad, reference, rtol=0, atol=0)
    else:
        assert actual.data_ptr() == logits.data_ptr()
