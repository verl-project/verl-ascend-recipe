"""CPU checks for exclusive measurement, trace alignment and like-for-like comparisons."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call

from memory_estimator.utils.calibration import compare_peaks
from memory_estimator.utils.profiler.npu_memory_profiler import measure_peak, measure_peak_async
from memory_estimator.utils.profiler.snapshot_parser import parse_snapshot
from memory_estimator.utils.profiler.storage import replay_storage
from memory_estimator.utils.profiler.verl_trace import load_trace_measurements

CONTEXT = dict(stage="steady_backward", rank=3, step=1, layout={"tp": 16, "dp": 2})


class ProfilerTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.backend = Mock()
        self.backend.max_memory_allocated.return_value = 100
        self.backend.max_memory_reserved.return_value = 150

    def test_collection_order(self):
        backend = self.backend
        result, snapshot = measure_peak(backend, backend.workload, device=0, **CONTEXT)
        self.assertIs(result, backend.workload.return_value)
        self.assertEqual(snapshot, dict(CONTEXT, device=0, allocated_bytes=100, reserved_bytes=150))
        self.assertEqual(
            backend.mock_calls,
            [
                call.synchronize(0),
                call.reset_peak_memory_stats(0),
                call.workload(),
                call.synchronize(0),
                call.max_memory_allocated(0),
                call.max_memory_reserved(0),
            ],
        )

    async def test_nested_reset_rejected_and_exception_releases_window(self):
        async def fail():
            with self.assertRaisesRegex(RuntimeError, "overlapping"):
                measure_peak(self.backend, lambda: None, device=0)
            raise RuntimeError("worker error")

        with self.assertRaisesRegex(RuntimeError, "worker error"):
            await measure_peak_async(self.backend, fail, device=0)
        self.backend.reset_peak_memory_stats.assert_called_once_with(0)

        async def succeed():
            return 17

        result, snapshot = await measure_peak_async(self.backend, succeed, device=0, **CONTEXT)
        self.assertEqual((result, snapshot["rank"], snapshot["allocated_bytes"]), (17, 3, 100))

    def test_snapshot_schema(self):
        for invalid in (
            {},
            {"allocated_bytes": -1},
            {"allocated_bytes": True},
            {"allocated_bytes": 2, "reserved_bytes": 1},
        ):
            with self.subTest(snapshot=invalid), self.assertRaises(ValueError):
                parse_snapshot(invalid)

    def test_rank_layout_and_counter_must_match(self):
        estimates = [dict(CONTEXT, allocated_bytes=100), dict(CONTEXT, rank=0, allocated_bytes=100)]
        rows = compare_peaks(
            estimates,
            [
                dict(CONTEXT, allocated_bytes=100),
                dict(CONTEXT, rank=0, allocated_bytes=400),
                dict(CONTEXT, layout={"tp": 8}, allocated_bytes=100),
                dict(CONTEXT, device_bytes=500),
                dict(CONTEXT, step=0, allocated_bytes=200),
                dict(CONTEXT, stage="first_backward", allocated_bytes=100),
            ],
        )
        self.assertEqual([r["errors"]["allocated_bytes"]["signed_error_percent"] for r in rows[:2]], [0, 75])
        self.assertTrue(all(not r["errors"] for r in rows[2:]))
        with self.assertRaises(ValueError):
            compare_peaks(estimates * 2, [])
        zero = compare_peaks(estimates, [dict(CONTEXT, allocated_bytes=0)])[0]
        self.assertIsNone(zero["errors"]["allocated_bytes"]["signed_error_percent"])

    def test_view_and_deferred_reclamation(self):
        common = {"worker": "actor", "device": 1, "storage_id": "p"}
        events = [
            {**common, "action": "allocate", "time_us": 0, "bytes": 100},
            {**common, "action": "bind", "time_us": 1, "tensor_id": "view"},
            {**common, "action": "unbind", "time_us": 2, "tensor_id": "view"},
            {**common, "action": "free_requested", "time_us": 3},
            {**common, "action": "allocate", "time_us": 4, "storage_id": "gather", "bytes": 30},
            {**common, "action": "reusable", "time_us": 5},
        ]
        self.assertEqual(replay_storage(events)["peaks"][0]["bytes"], 130)
        with self.assertRaisesRegex(ValueError, "live views"):
            replay_storage([*events[:2], events[-1]])

    def test_timestamp_alignment_and_rank_mapping(self):
        trace = {"traceEvents": [{"ph": "X", "name": "backward", "ts": 11, "dur": 3}]}
        snapshot = {
            "segments": [{"device": 0, "total_size": 1024, "allocated_size": 700}],
            "device_traces": [
                [
                    {"action": "alloc", "time_us": 110, "size": 100},
                    {"action": "alloc", "time_us": 112, "size": 400},
                    {"action": "free_requested", "time_us": 113, "size": 400},
                    {"action": "alloc", "time_us": 114, "size": 600},
                ]
            ],
        }
        spec = dict(
            trace="trace.json",
            snapshot="snapshot.json",
            stage_names={"backward": CONTEXT["stage"]},
            rank=3,
            layout=CONTEXT["layout"],
            device=11,
            snapshot_device=0,
            step=1,
            clock_offset_us=100,
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, value in [("trace", trace), ("snapshot", snapshot), ("manifest", [spec])]:
                (root / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
            samples = load_trace_measurements(root / "manifest.json")
            self.assertEqual((samples[0]["allocated_bytes"], samples[0]["device"]), (500, 11))
            rows = compare_peaks([dict(CONTEXT, allocated_bytes=400)], samples)
            self.assertEqual(rows[0]["errors"]["allocated_bytes"]["signed_error_percent"], 20)
            spec["clock_offset_us"] += 1
            (root / "manifest.json").write_text(json.dumps([spec]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not cover"):
                load_trace_measurements(root / "manifest.json")
