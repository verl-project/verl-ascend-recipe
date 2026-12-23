"""Contract tests for the portable profiler API."""

import unittest
from unittest.mock import Mock, call

from memory_estimator.utils.profiler.npu_memory_profiler import measure_peak
from memory_estimator.utils.profiler.snapshot_parser import parse_snapshot


class ProfilerTest(unittest.TestCase):
    def test_collection_order(self):
        backend = Mock()
        backend.max_memory_allocated.return_value = 100
        backend.max_memory_reserved.return_value = 150
        backend.workload.return_value = "result"
        result, snapshot = measure_peak(backend, backend.workload, device=3)
        self.assertEqual(result, "result")
        self.assertEqual(snapshot, {"allocated_bytes": 100, "reserved_bytes": 150})
        self.assertEqual(
            backend.mock_calls,
            [
                call.synchronize(3),
                call.reset_peak_memory_stats(3),
                call.workload(),
                call.synchronize(3),
                call.max_memory_allocated(3),
                call.max_memory_reserved(3),
            ],
        )

    def test_snapshot_schema(self):
        self.assertEqual(parse_snapshot({"allocated_bytes": 0, "rank": 0}), {"allocated_bytes": 0})
        for invalid in ({}, {"allocated_bytes": -1}, {"allocated_bytes": True}):
            with self.subTest(snapshot=invalid), self.assertRaises(ValueError):
                parse_snapshot(invalid)
