"""Persistent optimizer state and master weights."""

from functools import lru_cache


def state_bytes(elements, state_count, width, master_weight):
    """Count optimizer moments and an optional FP32 master weight."""
    return elements * (state_count * width + (4 if master_weight else 0))


@lru_cache(maxsize=2)
def adamw_bytes_per_element(amsgrad):
    """Inspect the recipe's BF16 AdamW moment tensors once, using CPU storage only."""
    import torch
    from verl.workers.config.optimizer import FSDPOptimizerConfig, build_optimizer

    # Only AMSGrad changes the moment layout. Do not request device-specific
    # kernels, capturable steps, or user-provided optimizer implementations.
    config = FSDPOptimizerConfig(override_optimizer_config={"amsgrad": amsgrad})
    parameter = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16, device="cpu"))
    optimizer = build_optimizer([parameter], config)
    parameter.grad = torch.zeros_like(parameter)
    optimizer.step()
    # The scalar step counter does not scale with the number of elements.
    return sum(t.element_size() for t in optimizer.state[parameter].values() if t.shape == parameter.shape)
