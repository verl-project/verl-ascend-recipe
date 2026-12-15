"""Worker-scoped, opt-in observation without changing the wrapped operation."""

from dataclasses import dataclass
from math import ceil
from time import perf_counter_ns, time_ns


@dataclass(frozen=True)
class ObserverConfig:
    enabled: bool = False
    mode: str = "lightweight"
    sample_interval: int = 1
    collect_storage: bool = False
    collect_operator_trace: bool = False
    collect_hbm_bandwidth: bool = False

    def __post_init__(self):
        if (
            self.mode not in ("lightweight", "deep")
            or type(self.sample_interval) is not int
            or self.sample_interval < 1
        ):
            raise ValueError("invalid observer settings")
        if (self.collect_storage or self.collect_operator_trace or self.collect_hbm_bandwidth) and self.mode != "deep":
            raise ValueError("configure deep mode to collect storage, operator trace or bandwidth")


def tensor_storage(tensors, worker):
    """Describe yielded named tensors, including aliases; keeps no tensor references."""
    rows = []
    for name, tensor in tensors:
        storage = tensor.untyped_storage()
        device = str(tensor.device)
        address = storage.data_ptr()
        # A nonempty live allocator address identifies a storage within this worker
        # and device. An address reused in a later sample is not a lifetime ID.
        storage_id = f"{worker}:{device}:{address}" if address else f"{worker}:{device}:empty:{name}"
        rows.append(
            {
                "tensor_name": name,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "device": device,
                "stride": list(tensor.stride()),
                "storage_offset": tensor.storage_offset(),
                "storage_id": storage_id,
                "storage_bytes": storage.nbytes(),
                "confidence": "OBSERVED",
            }
        )
    return rows


class WorkerObserver:
    def __init__(
        self,
        config,
        *,
        worker,
        device,
        read_counters,
        sink,
        report_error=None,
        read_bandwidth=None,
        read_operator_trace=None,
    ):
        self.config = config
        self.worker = worker
        self.device = device
        self.read_counters = read_counters
        self.sink = sink
        self.report_error = report_error
        self.read_bandwidth = read_bandwidth
        self.read_operator_trace = read_operator_trace

    def _safe(self, fn, fallback):
        try:
            return fn()
        except Exception as error:
            if self.report_error:
                try:
                    self.report_error(error)
                except Exception:
                    pass
            return fallback

    def _selected(self, step):
        return self.config.enabled and step % self.config.sample_interval == 0

    def _begin(self):
        return time_ns(), perf_counter_ns(), self._safe(self.read_counters, {})

    def _finish(self, start, stage, step, source, parallel, tensors, failed):
        wall, monotonic, before = start
        row = {
            "stage": stage,
            "step": step,
            "worker": self.worker,
            "device": self.device,
            "start_us": wall / 1000,
            "duration_us": (perf_counter_ns() - monotonic) / 1000,
            "source": source,
            "parallel_strategy": parallel,
            "before": before,
            "after": self._safe(self.read_counters, {}),
            "failed": failed,
            "confidence": "OBSERVED",
        }
        if self.config.collect_storage and tensors is not None:
            row["tensors"] = self._safe(lambda: tensor_storage(tensors(), self.worker), [])
        if self.config.collect_hbm_bandwidth and self.read_bandwidth is not None:
            row["hbm_bandwidth"] = self._safe(self.read_bandwidth, None)
        if self.config.collect_operator_trace and self.read_operator_trace is not None:
            row["operator_trace"] = self._safe(self.read_operator_trace, None)
        self._safe(lambda: self.sink(row), None)

    def call(self, operation, *, stage, step, source=None, parallel=None, tensors=None):
        if not self._selected(step):
            return operation()
        start = self._begin()
        failed = True
        try:
            result = operation()
            failed = False
            return result
        finally:
            self._finish(start, stage, step, source, parallel, tensors, failed)

    async def acall(self, operation, *, stage, step, source=None, parallel=None, tensors=None):
        if not self._selected(step):
            return await operation()
        start = self._begin()
        failed = True
        try:
            result = await operation()
            failed = False
            return result
        finally:
            self._finish(start, stage, step, source, parallel, tensors, failed)


def accelerator_counters(backend, device, *, physical_used=None, peak_window=False):
    """Read PyTorch CUDA/TorchNPU allocator counters without forcing synchronization."""
    counters = {
        "allocated_bytes": int(backend.memory_allocated(device)),
        "reserved_bytes": int(backend.memory_reserved(device)),
    }
    if peak_window:
        counters["peak_allocated_bytes"] = int(backend.max_memory_allocated(device))
        counters["peak_reserved_bytes"] = int(backend.max_memory_reserved(device))
    if physical_used is not None:
        counters["physical_used_bytes"] = int(physical_used(device))
    return counters


def summarize_observations(samples):
    """Compute stage/rank latency distributions from complete worker observations."""
    durations = {}
    failures = {}
    for row in samples:
        key = (row["stage"], row["device"])
        if row["failed"]:
            failures[key] = failures.get(key, 0) + 1
        else:
            durations.setdefault(key, []).append(row["duration_us"])
    summary = []
    for stage, device in sorted(durations.keys() | failures.keys(), key=str):
        key = (stage, device)
        values = sorted(durations.get(key, []))
        row = {"stage": stage, "device": device, "samples": len(values), "failures": failures.get(key, 0)}
        if values:
            row.update(
                {
                    name: values[ceil(q * len(values)) - 1]
                    for name, q in (("p50_us", 0.5), ("p95_us", 0.95), ("p99_us", 0.99))
                }
            )
        summary.append(row)
    return summary


def ledger(samples, capacities):
    """Aggregate observed counter peaks without adding reserved to allocated."""
    devices = {}
    for span in samples:
        device = str(span["device"])
        card = devices.setdefault(
            device, {"by_allocator": {}, "device_peak_bytes": None, "minimum_available_bytes": None}
        )
        worker = span["worker"]
        allocator = card["by_allocator"].setdefault(worker, {"visible_storage_peak_bytes": 0})
        storage = {row["storage_id"]: row["storage_bytes"] for row in span.get("tensors", [])}
        allocator["visible_storage_peak_bytes"] = max(allocator["visible_storage_peak_bytes"], sum(storage.values()))
        for point in (span["before"], span["after"]):
            allocated, reserved, used = (
                point.get(name) for name in ("allocated_bytes", "reserved_bytes", "physical_used_bytes")
            )
            for key, value in (
                ("allocated_peak_bytes", point.get("peak_allocated_bytes", allocated)),
                ("reserved_peak_bytes", point.get("peak_reserved_bytes", reserved)),
            ):
                if value is not None:
                    allocator[key] = max(allocator.get(key, 0), value)
            if reserved is not None and allocated is not None and reserved >= allocated:
                allocator["allocator_slack_peak_bytes"] = max(
                    allocator.get("allocator_slack_peak_bytes", 0), reserved - allocated
                )
            if used is not None:
                card["device_peak_bytes"] = max(card["device_peak_bytes"] or 0, used)
                if device in capacities:
                    card["minimum_available_bytes"] = capacities[device] - card["device_peak_bytes"]
            total_reserved = point.get("device_allocator_reserved_bytes")
            if used is not None and total_reserved is not None and used >= total_reserved:
                card["external_peak_bytes"] = max(card.get("external_peak_bytes", 0), used - total_reserved)
            for key in ("sandbox_ddr_bytes", "sandbox_disk_bytes"):
                if key in point:
                    card[key] = max(card.get(key, 0), point[key])
    return devices
