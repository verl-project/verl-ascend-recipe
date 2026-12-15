"""Bounded optimizer-state transfer and staging."""


def schedule_staging(put, options, optimizer_size, parameter_grad_size, start):
    """Schedule staging buffers for swapped or CPU-offloaded optimizer state."""
    if not (options.swap_optimizer or options.cpu_offload) or not optimizer_size:
        return
    budget = min(optimizer_size, options.optimizer_batch_bytes)
    prefetch = 2 if options.swap_optimizer_prefetch else 1
    put(
        "optimizer:staging",
        min(optimizer_size, budget * prefetch),
        "optimizer_staging",
        "optimizer",
        start,
        start + 10,
        source="bounded candidate staging",
    )
    if options.cpu_offload:
        put(
            "optimizer:param_grad",
            min(parameter_grad_size, budget * 2),
            "optimizer_staging",
            "optimizer",
            start,
            start + 10,
        )
