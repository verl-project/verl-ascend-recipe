"""Read current Megatron CPU offload views for lazy, ordered weight export."""

from dataclasses import replace

CPU_EXPORT_GROUPS = {}
CPU_EXPORT_WORLD = None


def cpu_export_group(group):
    if group is None:
        return None
    from torch.distributed import get_process_group_ranks

    ranks = tuple(get_process_group_ranks(group))
    return CPU_EXPORT_GROUPS.get(ranks, group)


class CPUExportTasks:
    def __init__(self, tasks, models):
        self.tasks = tasks
        self.views = {}
        for model in models:
            for buffers in (model.buffers, model.expert_parallel_buffers):
                if callable(buffers):
                    buffers = buffers()
                for buffer in buffers:
                    param_data = buffer.param_data
                    if param_data is None or param_data.untyped_storage().nbytes():
                        continue
                    snapshot = getattr(param_data, "cpu_data", None)
                    if snapshot is None:
                        raise RuntimeError("HY4 offloaded parameter buffer has no CPU snapshot")
                    for parameter, (start, end, _) in buffer.param_index_map.items():
                        if end - start != parameter.numel() or end > snapshot.numel():
                            raise ValueError("HY4 CPU weight view has a mismatched parameter range")
                        self.views[parameter] = snapshot[start:end].view(parameter.shape)

    def __len__(self):
        return len(self.tasks)

    def __iter__(self):
        for task in self.tasks:
            parameter = task.param_weight
            if parameter is None:
                yield task
                continue
            source = self.views.get(parameter, parameter)
            if not source.untyped_storage().nbytes() and source.numel():
                raise RuntimeError(f"HY4 export parameter has no live storage: {task.global_param_name}")
            if source.device.type != "cpu":
                source = source.detach().to("cpu", copy=True)
            for attribute in ("tensor_model_parallel", "partition_dim", "partition_stride", "shared"):
                if hasattr(parameter, attribute):
                    setattr(source, attribute, getattr(parameter, attribute))
            yield replace(task, param_weight=source)
