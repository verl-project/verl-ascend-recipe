"""CPU checks for Kimi K3's Turbo adapter and the optional pinned framework."""

import json
import os
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from memory_estimator.adapters.fsdp_turbo import EXPERTS, reshard_planner, topology
from memory_estimator.tests.test_kimi_k3 import EXAMPLE, job


class TurboPlanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hf = json.loads((EXAMPLE / "config.json").read_text(encoding="utf-8"))

    def test_snapshot_does_not_require_framework(self):
        cfg = job()
        before = deepcopy(cfg)
        sources = {}
        with patch("builtins.__import__", side_effect=ModuleNotFoundError(name="fsdp_turbo")):
            expected = topology(cfg, self.hf, True, provenance=sources)
            self.assertEqual(sources["turbo"], "snapshot")
            self.assertEqual(topology(cfg, self.hf, True, use_framework=True, provenance=sources), expected)
            self.assertIn("unavailable", sources["turbo"])
        self.assertEqual(cfg, before)

    def test_transfer_budget_comes_from_verl(self):
        with patch("memory_estimator.adapters.verl_modules.engine_module") as load:
            load.return_value = SimpleNamespace(_reshard_plan=object(), _RESHARD_BUFFER_BYTES=8192)
            self.assertEqual(reshard_planner(), (load.return_value._reshard_plan, 8192))
            load.assert_called_once_with("fsdp.kimi_packed_weights")
            load.side_effect = ModuleNotFoundError(name="peft")
            self.assertEqual(reshard_planner(), (None, 64 * 2**20))
            load.side_effect = ModuleNotFoundError(name="verl.workers.engine.fsdp.kimi_packed_weights")
            with self.assertRaises(ModuleNotFoundError):
                reshard_planner()

    def test_parallel_dimensions_are_checked_for_both_roles(self):
        for role in ("actor", "ref"):
            for key in (
                "kv_allgather_parallel_size",
                "kcp_parallel_size",
                "ulysses_parallel_size",
                "tensor_parallel_size",
            ):
                with self.subTest(role=role, key=key):
                    cfg = job()
                    fs = cfg["actor_rollout_ref"][role]["fsdp_config"]
                    fs["turbo_config"]["distributed"][key] = 2
                    with self.assertRaisesRegex(ValueError, "TP1/CP1"):
                        topology(cfg, self.hf, True)

    def test_unsupported_memory_plans(self):
        for path, value in (
            ("fsdp_plan.ignored_modules", ["language_model.model.embed_tokens"]),
            ("fsdp_plan.prefetch_modules", ["language_model.lm_head"]),
            ("fsdp_plan.apply_modules.language_model", {}),
            ("ep_plan.dispatcher", "unknown"),
            ("ep_plan.efsdp_shard_placements", [["down_proj", 1], ["gate_up_proj", 2], ["gate_up_proj", 2]]),
            ("ep_plan.efsdp_shard_placements", [["gate_up_proj", 2], ["down_proj", True]]),
        ):
            with self.subTest(path=path, value=value):
                cfg = job()
                target = cfg["actor_rollout_ref"]["actor"]["fsdp_config"]["turbo_config"]["distributed"]
                *parents, key = path.split(".")
                for part in parents:
                    target = target[part]
                target[key] = value
                with self.assertRaises(ValueError):
                    topology(cfg, self.hf, True)

    def test_reshard_default_and_subgroups(self):
        cfg = job()
        fs = cfg["actor_rollout_ref"]["actor"]["fsdp_config"]
        expected = topology(cfg, self.hf, True)
        fs["reshard_after_forward"] = None
        fs["turbo_config"]["distributed"]["fsdp_plan"].update(reshard_after_forward=False, ignored_modules=[EXPERTS])
        self.assertEqual(topology(cfg, self.hf, True), expected)
        fs["reshard_after_forward"] = 16
        with self.assertRaisesRegex(ValueError, "reshard_after_forward"):
            topology(cfg, self.hf, True)

    def test_optimizer_and_adapter_scope(self):
        cfg = job()
        root = cfg["actor_rollout_ref"]
        expected = topology(cfg, self.hf, True)
        optim = root["actor"]["optim"]
        optim["override_optimizer_config"] = {"amsgrad": True}
        self.assertEqual(topology(cfg, self.hf, True), expected)
        optim["optimizer_impl"] = "another_backend"
        with self.assertRaisesRegex(ValueError, "torch.optim.AdamW"):
            topology(cfg, self.hf, True)
        optim["optimizer_impl"] = "torch.optim"
        root["model"]["lora"] = {"rank": 8}
        with self.assertRaisesRegex(ValueError, "full-model"):
            topology(cfg, self.hf, True)

    @unittest.skipUnless(os.getenv("TEST_K3_VERL") == "1", "requires the K3 recipe")
    def test_turbo_selectors_on_meta(self):
        import torch

        for four in (False, True):
            cfg = job(four)
            before = deepcopy(cfg)
            sources = {}
            expected = topology(cfg, self.hf, True)
            with patch.object(torch.distributed, "init_process_group", side_effect=AssertionError):
                mesh = topology(cfg, self.hf, True, use_framework=True, provenance=sources)
            self.assertEqual(mesh, expected)
            self.assertEqual(sources["turbo"], "FSDPTurboConfig + module plan")
            self.assertEqual(cfg, before)


if __name__ == "__main__":
    unittest.main()
