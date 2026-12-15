"""Preserve learnable FP32 attention sinks across the Actor BF16 wrapper."""


def wrap_actor_with_fp32_sinks(config, module):
    import torch
    from megatron.core.transformer.module import Float16Module

    sinks = []
    for owner in module.modules():
        parameter = owner._parameters.get("learnable_sink_param")
        if parameter is not None:
            if parameter.dtype != torch.float32:
                raise ValueError("HY4 learnable sinks must enter mixed precision in FP32")
            sinks.append((owner, parameter.detach().clone()))
    wrapped = Float16Module(config, module)
    # The provider allocates DDP buffers and optimizer state after this wrapper returns.
    for owner, original in sinks:
        owner.learnable_sink_param.data = original
    return wrapped
