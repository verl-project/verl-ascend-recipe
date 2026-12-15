"""CPU-only checks for static layouts and event lifetime accounting."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from rl_memory_estimator.__main__ import estimate
from rl_memory_estimator.layout import DeviceMesh, TensorLayout
from rl_memory_estimator.model import describe_module
from rl_memory_estimator.timeline import Allocation, Event, compare_bytes, replay


class EstimatorTest(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(Path(__file__).with_name("example.json").read_text(encoding="utf-8-sig"))

    def test_module_metadata_preserves_aliases_and_frozen_parameters(self):
        weight = SimpleNamespace(shape=(5, 4), dtype="torch.bfloat16", requires_grad=True)
        frozen = SimpleNamespace(shape=(4,), dtype="torch.float32", requires_grad=False)

        def named_parameters(*, remove_duplicate):
            self.assertFalse(remove_duplicate)
            return [("embed.weight", weight), ("head.weight", weight), ("frozen.weight", frozen)]

        module = SimpleNamespace(named_parameters=named_parameters)
        records = describe_module(module, "dense")
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["aliases"], ["head.weight"])
        self.assertEqual(records[0]["dtype"], "bfloat16")
        self.assertEqual(records[0]["grad_dtype"], "bfloat16")
        self.assertIsNone(records[1]["grad_dtype"])

    def test_static_counts_tied_weight_once_and_hsdp_replicates(self):
        for rank, total in enumerate([240, 192, 240, 192]):
            report = estimate(self.manifest, rank, "static")
            self.assertEqual(report["static"]["hbm"]["bytes"], total)

    def test_shard_placement_order_and_padding(self):
        mesh = DeviceMesh({"ep": 2, "efsdp": 4})
        layout = TensorLayout((2, 5), {"ep": 0, "efsdp": 1})
        self.assertEqual(layout.local_shape(mesh, 7), (1, 0))
        self.assertEqual(layout.local_shape(mesh, 7, pad_axis="efsdp"), (1, 2))
        self.assertEqual(layout.local_shape(mesh, 7, skip_axis="efsdp"), (1, 5))

    def test_prefetch_and_reshard_affect_peak(self):
        def peak():
            return estimate(self.manifest, 0, "native")["timeline"]["peaks"]["hbm"]["bytes"]

        prefetched = peak()
        self.manifest["native"]["schedule"]["forward_prefetch"] = 0
        self.manifest["native"]["schedule"]["backward_prefetch"] = 0
        self.assertGreater(prefetched, peak())
        self.manifest["native"]["groups"][0]["reshard_after_forward"] = False
        peak()
        self.manifest["native"]["groups"][0]["reshard_after_forward"] = 2
        with self.assertRaisesRegex(ValueError, "must be boolean"):
            peak()

    def test_grad_accumulation_finishes_with_static_ledger(self):
        for sync in (True, False):
            self.manifest["native"]["schedule"]["sync_each_microbatch"] = sync
            report = estimate(self.manifest, 1, "native")
            self.assertEqual(report["timeline"]["final_bytes"]["hbm"], 192)
            self.assertGreater(report["timeline"]["peaks"]["hbm"]["bytes"], 192)

    def test_trace_retains_memory_until_dependency_and_tracks_tiers(self):
        report = estimate(self.manifest, 0, "trace")
        self.assertEqual(report["timeline"]["peaks"]["hbm"]["bytes"], 288)
        self.assertEqual(report["timeline"]["final_bytes"]["hbm"], 200)
        events = [
            Event("copy", "offload", allocate=Allocation("host", 20, "swap", "ddr")),
            Event("free", after=("copy",), release="input"),
        ]
        traced = replay([Allocation("input", 20, "activation")], events)
        self.assertEqual(traced["peaks"]["ddr"]["bytes"], 20)
        self.assertEqual(traced["final_bytes"], {"hbm": 0, "ddr": 20})
        with self.assertRaisesRegex(ValueError, "unmet dependency"):
            replay([], events[::-1])

    def test_compare_matches_observation_and_zero_observation(self):
        self.assertTrue(compare_bytes(101, 100, 0.01)["within_tolerance"])
        self.assertFalse(compare_bytes(102, 100, 0.01)["within_tolerance"])
        self.assertIsNone(compare_bytes(1, 0, 0.01)["relative_error"])


if __name__ == "__main__":
    unittest.main()
