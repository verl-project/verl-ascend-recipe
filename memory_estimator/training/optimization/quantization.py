"""Quantized weight and activation buffer estimates."""

from math import ceil, prod


def quant_bytes(shape, block, scale_bytes):
    rows = prod(shape[:-1])
    blocks = ceil(shape[-1] / block)
    return rows * blocks * (block + scale_bytes)


def group_weight_bytes(layouts, options):
    """Size the quantized compute-layout copy for one group."""
    if options.quantization == "mxfp8":
        return sum(
            quant_bytes(item.pre_fsdp_shape, options.quant_block, options.scale_bytes)
            for item in layouts
            if item.param.quantizable
        )
    if options.quantization == "w8a16":
        return sum(item.full for item in layouts if item.param.quantizable)
    return 0


def activation_bytes(tokens, hidden, options):
    """Size MXFP8 activation payloads together with block scales."""
    if options.quantization == "mxfp8":
        return tokens * (hidden + ceil(hidden / options.quant_block) * options.scale_bytes)
    return 0
