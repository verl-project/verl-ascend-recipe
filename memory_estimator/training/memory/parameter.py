"""Persistent parameter and unshard-copy memory."""


def schedule_parameter(put, name, elements, width, end, cpu_offload):
    """Register the resident local shard."""
    put(
        "param:" + name, elements * width, "parameter", name, 0, end, "HOST" if cpu_offload else "HBM", "core/tensor.py"
    )


def schedule_unsharded(put, prefix, run, elements, width, degree, storage_width, cpu_offload, end):
    """Register the compute copy after gathering, casting, or moving data."""
    if degree > 1:
        put(
            prefix + ":param",
            elements * width,
            "unsharded_weight",
            run.name,
            run.start + 0.25,
            end,
            source="FSDP unshard/reshard",
        )
    elif cpu_offload or width != storage_width:
        put(
            prefix + ":param",
            elements * width,
            "unsharded_weight",
            run.name,
            run.start - 0.25,
            end,
            source="degree=1 copy/cast",
        )
