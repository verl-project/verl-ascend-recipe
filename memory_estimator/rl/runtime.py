"""Worker-side hooks for verl FSDP and existing vLLM/SGLang loaders."""

from time import time_ns


class VerlHybridRuntime:
    """Run on each participating verl worker with its initialized engines.

    The caller owns collective participation, rollout quiescence and version
    barriers. For disaggregated runs, use verl's checkpoint manager on both
    worker pools and optionally wrap those calls with the same observer.
    """

    def __init__(self, actor, rollout, *, backend, barrier, observer=None):
        if backend not in ("vllm", "sglang"):
            raise ValueError(f"unknown rollout backend: {backend}")
        self.actor = actor
        self.rollout = rollout
        self.backend = backend
        self.barrier = barrier
        self.observer = observer
        self.version = None
        self.ready = False
        self._busy = False

    async def _phase(self, name, operation, step):
        if self.observer is None:
            return await operation()
        return await self.observer(name, operation, step)

    async def sleep(self, step=None):
        if self._busy:
            raise RuntimeError("another rollout transition is running")
        self._busy = True
        self.ready = False
        try:
            await self._phase("rollout_sleep", self.rollout.release, step)
        finally:
            self._busy = False

    async def wake_and_sync(self, version, *, step, layered_summon=True, sync_adapter_base=False):
        if self._busy or self.ready:
            raise RuntimeError("weight sync requires a quiesced, sleeping rollout")
        if type(version) is not int or version < 0 or self.version is not None and version < self.version:
            raise ValueError("policy version must be nonnegative and may not move backwards")
        if not self.rollout.config.free_cache_engine:
            raise ValueError("weight wake and sleep require verl free_cache_engine")
        self._busy = True
        try:
            if self.backend == "vllm" or getattr(self.rollout, "sleep_level", 2) != 1:
                await self._phase("rollout_wake_weights", lambda: self.rollout.resume(tags=["weights"]), step)

            async def sync():
                if sync_adapter_base:
                    await self._update(version, layered_summon, base_sync_done=False)
                await self._update(version, layered_summon, base_sync_done=True)

            await self._phase("initial_weight_sync" if step == -1 else "weight_sync", sync, step)
            if self.actor.is_param_offload_enabled:
                self.actor.to("cpu", model=True, optimizer=False, grad=False)
            await self.barrier()
            await self._phase("rollout_wake_kv", lambda: self.rollout.resume(tags=["kv_cache"]), step)
            self.version = version
            self.ready = True
        finally:
            self._busy = False

    async def _update(self, version, layered_summon, base_sync_done):
        # The FSDP exporter performs DTensor collectives and Hugging Face key
        # conversion. The rollout adapter owns bucket transport and TP loading.
        weights, peft_config = self.actor.get_per_tensor_param(
            layered_summon=layered_summon, base_sync_done=base_sync_done
        )
        try:
            await self.rollout.update_weights(
                weights, peft_config=peft_config, base_sync_done=base_sync_done, global_steps=version
            )
        finally:
            close = getattr(weights, "close", None)
            if close is not None:
                close()


async def sync_disaggregated(manager, version):
    """Drive verl's configured checkpoint transport through rollout commit."""
    metrics = await manager.update_weights(global_steps=version)
    await manager.wait_for_weight_update()
    return metrics


class NPUPhaseObserver:
    """Capture synchronized allocator peaks for actual worker operations."""

    def __init__(self, backend, device, record, *, device_id=None):
        self.backend = backend
        self.device = device
        self.device_id = int(device) if device_id is None else device_id
        self.record = record

    async def __call__(self, stage, operation, step):
        backend, device = self.backend, self.device
        backend.synchronize(device)
        backend.reset_peak_memory_stats(device)
        start = time_ns() / 1000
        result = await operation()
        backend.synchronize(device)
        self.record(
            {
                "name": stage,
                "step": step,
                "device": self.device_id,
                "start_us": start,
                "end_us": time_ns() / 1000,
                "allocated_bytes": backend.max_memory_allocated(device),
                "reserved_bytes": backend.max_memory_reserved(device),
            }
        )
        return result
