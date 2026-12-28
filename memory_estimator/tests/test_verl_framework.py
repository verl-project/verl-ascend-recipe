"""Check the effective trainer and vLLM settings for the same GRPO job."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from memory_estimator.adapters.verl_config import resolve, workload
from memory_estimator.tests.test_kimi_k3 import EXAMPLE, job, run


class VerlConfigTest(unittest.TestCase):
    def setUp(self):
        self.cfg = job()
        self.root = self.cfg["actor_rollout_ref"]
        self.rollout = self.root["rollout"]
        self.engine = self.rollout["engine_kwargs"]["vllm"]

    def test_engine_overrides_and_scheduler_limits(self):
        self.rollout.update(enable_chunked_prefill=False)
        self.engine.update(gpu_memory_utilization=0.52, max_num_seqs=12, enforce_eager=True, dtype=None)
        result = run(self.cfg)
        load = result["load"]
        self.assertEqual((load["utilization"], load["target_sequences"], load["step_tokens"]), (0.52, 12, 17920))
        self.assertNotIn("capture", result["stages"])
        self.assertEqual(self.rollout["max_num_batched_tokens"], 4096)
        # The engine override is merged after verl raises the original token budget.
        self.engine["max_num_batched_tokens"] = 4096
        with self.assertRaisesRegex(ValueError, "unchunked"):
            run(self.cfg)
        self.engine.update(enable_chunked_prefill=True, max_num_batched_tokens=11)
        with self.assertRaisesRegex(ValueError, "max_num_seqs"):
            run(self.cfg)

    def test_managed_flags_and_wrong_timeline(self):
        for flag in ("tensor_parallel_size", "enable-return-routed-experts", "enable_expert_parallel"):
            self.engine.clear()
            self.engine[flag] = False
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "managed by verl"):
                run(self.cfg)
        self.engine.clear()
        self.engine["enable_sleep_mode"] = False
        with self.assertRaisesRegex(ValueError, "enable_sleep_mode"):
            run(self.cfg)
        self.engine.clear()
        self.cfg["trainer"]["v1"] = {"trainer_mode": "colocate_async"}
        with self.assertRaisesRegex(ValueError, "synchronous"):
            run(self.cfg)
        self.cfg["trainer"]["v1"]["trainer_mode"] = "sync"
        self.cfg["distillation"] = {"enabled": True}
        with self.assertRaisesRegex(ValueError, "synchronous"):
            run(self.cfg)
        self.cfg["distillation"]["enabled"] = False
        self.rollout["agent"] = {"default_agent_loop": "tool_agent"}
        with self.assertRaisesRegex(ValueError, "single-turn"):
            run(self.cfg)

    def test_context_and_generation_lengths_are_distinct(self):
        self.rollout.update(max_model_len=None, prompt_length=512, response_length=256)
        with self.assertRaisesRegex(ValueError, "max_position_embeddings"):
            run(self.cfg)
        self.root["model"]["override_config"] = {"max_position_embeddings": 131072}
        result = run(self.cfg, blocks=300)
        load = result["load"]
        self.assertEqual((load["data_prompt"], load["data_response"]), (1024, 512))
        self.assertEqual((load["length"], load["model_len"]), (768, 131072))
        self.assertEqual(result["cache"]["minimum_blocks"], 346)
        self.assertIn("MAX_LENGTH", result["failed_conditions"])

    def test_independent_hf_configs(self):
        with tempfile.TemporaryDirectory() as directory:
            actor = json.loads((EXAMPLE / "config.json").read_text())
            actor["text_config"]["num_experts_per_token"] = 8
            Path(directory, "config.json").write_text(json.dumps(actor))
            self.root["model"]["hf_config_path"] = directory
            with self.assertRaisesRegex(ValueError, "training and rollout text_config differ"):
                run(self.cfg)
            self.engine["hf_overrides"] = {"text_config": {"num_experts_per_token": 8}}
            self.assertEqual(run(self.cfg)["model"]["topk"], 8)

    def test_ppo_epochs_and_first_update(self):
        self.root["actor"]["ppo_epochs"] = 2
        report = run(self.cfg)
        self.assertEqual(report["load"]["updates"], 2)
        self.assertIn("adam", report["stages"]["first_backward"]["breakdown_bytes"])
        self.assertNotIn("adam", report["stages"]["first_generate"]["breakdown_bytes"])
        self.root["actor"]["ppo_epochs"] = 0
        with self.assertRaisesRegex(ValueError, "ppo_epochs"):
            run(self.cfg)

    @unittest.skipUnless(os.getenv("TEST_K3_VERL") == "1", "requires the pinned verl checkout")
    def test_engine_microbatch_modes(self):
        self.root["actor"].update(use_dynamic_bsz=False, ppo_micro_batch_size_per_gpu=2)
        self.rollout.update(log_prob_use_dynamic_bsz=False, log_prob_micro_batch_size_per_gpu=1)
        self.root["ref"]["log_prob_max_token_len_per_gpu"] = 6144
        task, hf, ref, _, _ = resolve(self.cfg)
        mesh = SimpleNamespace(world=896)
        framework = workload(task, hf, mesh, ref, use_verl=True)
        snapshot = workload(task, hf, mesh, ref, use_verl=False)
        self.assertEqual(framework["batch_source"], "verl.prepare_micro_batches")
        self.assertEqual(framework["micro"], snapshot["micro"])
        self.assertEqual([entry["count"] for entry in framework["micro"].values()], [2, 4, 1])
