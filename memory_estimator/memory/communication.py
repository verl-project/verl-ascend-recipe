"""FSDP collective sizes and buffer lifetimes."""

from math import ceil

from ..optimization.quantization import quant_bytes
from ..simulator.stream import collective_stream


def gather_bytes(layouts, options, compute_width):
    """Return the candidate packed AG output size for a group."""
    return sum(
        quant_bytes(item.pre_fsdp_shape, options.quant_block, options.scale_bytes)
        if options.low_precision_ag and item.param.quantizable
        else item.padded_elements * compute_width
        for item in layouts
    )


def schedule_gather(put, prefix, run, size, degree, release):
    """Register collective input/output, including delayed output release."""
    stream = collective_stream("ag", run.ctx)
    put(
        prefix + ":ag_in",
        ceil(size / degree),
        "allgather_input",
        run.name,
        run.prefetch_at,
        run.start + 0.25,
        source="FSDP collective estimate",
        stream=stream,
    )
    put(
        prefix + ":ag_out",
        size,
        "allgather_output",
        run.name,
        run.prefetch_at,
        max(run.start + 0.5, release),
        source="param_group.wait_for_unshard",
        stream=stream,
    )


def schedule_reduce(put, prefix, run, padded, degree, replica, width, release):
    """Register RS and HSDP All-Reduce staging for synchronized gradients."""
    local = ceil(padded / degree) * width
    if degree > 1:
        stream = collective_stream("rs", run.ctx)
        put(
            prefix + ":rsin",
            padded * width,
            "reduce_scatter_input",
            run.name,
            run.end,
            release,
            source="param_group.post_backward",
            stream=stream,
        )
        put(prefix + ":rsout", local, "reduce_scatter_output", run.name, run.end, release, stream=stream)
    if replica > 1:
        put(
            prefix + ":ar",
            local,
            "allreduce",
            run.name,
            run.end + 0.25,
            run.end + 0.75,
            source="HSDP candidate buffer",
            stream=collective_stream("ar", run.ctx),
        )
