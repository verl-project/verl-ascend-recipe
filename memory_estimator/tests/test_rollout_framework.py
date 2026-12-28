"""K3 rollout contracts, including optional parity with the pinned planner."""

import json
import unittest
from importlib.util import find_spec

from memory_estimator.adapters.vllm_ascend import validate_rollout, vision_bytes
from memory_estimator.core.memory import GIB
from memory_estimator.rollout.kv_cache import plan_cache
from memory_estimator.tests.test_kimi_k3 import EXAMPLE, job


class RolloutTest(unittest.TestCase):
    def setUp(self):
        self.job = job()
        self.hf = json.loads((EXAMPLE / "config.json").read_text())
        self.r = self.job["actor_rollout_ref"]["rollout"]
        self.engine = self.r["engine_kwargs"]["vllm"]
        self.load = dict(length=1536, model_len=17920, target_sequences=32, replay=True)

    def plan(self, *, profile=3 * GIB, blocks=None, use_framework=False):
        return plan_cache(
            self.hf["text_config"], self.r, self.load, 64 * GIB, profile, blocks, 0, use_framework=use_framework
        )

    def test_vision_tp_fallback_and_disabled_tower(self):
        self.assertEqual(vision_bytes(self.hf, self.r, 1234), 1234)
        self.engine["mm_encoder_tp_mode"] = "weights"
        self.assertEqual(vision_bytes(self.hf, self.r, 1234), 1234)
        self.hf["vision_config"]["vt_num_attention_heads"] = 16
        with self.assertRaisesRegex(ValueError, "rollout_vision_gib"):
            vision_bytes(self.hf, self.r, 1234)
        self.engine["mm_encoder_tp_mode"] = "data"
        self.assertEqual(vision_bytes(self.hf, self.r, 1234), 1234)
        for args in (
            dict(language_model_only=True),
            dict(limit_mm_per_prompt={"image": 0}),
            dict(limit_mm_per_prompt='{"image": {"count": 0}}'),
        ):
            self.engine.clear()
            self.engine.update(args)
            self.assertEqual(vision_bytes(self.hf, self.r, 1234), 0)

    def test_block_alignment_and_hybrid_grouping(self):
        for requested, expected in [(128, 384), (256, 512), (384, 384), (512, 512)]:
            self.engine["block_size"] = requested
            with self.subTest(requested=requested):
                self.assertEqual(self.plan()["block_tokens"], expected)
        self.engine.clear()
        self.hf["text_config"].update(
            num_hidden_layers=9,
            linear_attn_config={
                **self.hf["text_config"]["linear_attn_config"],
                "full_attn_layers": [1, 3, 5, 7],
                "kda_layers": [2, 4, 6, 8, 9],
            },
        )
        plan = self.plan()
        self.assertEqual((plan["mla_groups"], plan["kda_groups"]), (1, 1))
        self.assertEqual(plan["stride_bytes"], 5 * 384 * 1152)
        self.assertEqual(plan["ids_per_sequence"], 5)

    def test_block_override_and_insufficient_budget(self):
        self.assertIsNone(self.plan(profile=None)["blocks"])
        self.assertEqual(self.plan(profile=64 * GIB)["blocks"], 0)
        self.engine["kv_cache_memory_bytes"] = 1
        self.assertEqual(self.plan()["capacity"], 0)
        self.engine["num_gpu_blocks_override"] = 225
        self.assertEqual(self.plan()["capacity"], 32)
        self.assertEqual(self.plan(blocks=224)["capacity"], 31)

    def test_decode_copies_and_routing_buffer(self):
        plan = self.plan()
        self.assertEqual(plan["weight_bytes"]["mla_decode"], 36 * 2**20)
        self.assertEqual(plan["r3_buffer_bytes"], 4096 * 93 * 16 * 3 * 4)
        self.assertEqual(plan["r3_snapshot_bytes"], plan["r3_buffer_bytes"] + 4096 * 8)
        self.load["replay"] = False
        self.assertEqual(self.plan()["r3_snapshot_bytes"], 0)
        self.assertEqual(self.plan()["r3_buffer_bytes"], 0)

    def test_unsupported_layouts(self):
        for option in (dict(enable_eplb=True), dict(decode_context_parallel_size=2), dict(pipeline_parallel_size=2)):
            self.engine.clear()
            self.engine.update(option)
            with self.subTest(option=option), self.assertRaises(ValueError):
                validate_rollout(self.job, self.hf, 896)
        self.engine.clear()
        self.job["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]["VLLM_USE_V2_MODEL_RUNNER"] = "0"
        with self.assertRaisesRegex(ValueError, "V2"):
            validate_rollout(self.job, self.hf, 896)

    @unittest.skipUnless(find_spec("vllm"), "requires the pinned vLLM planner")
    def test_framework_matches_snapshot(self):
        for size, profile, blocks in [(128, 3 * GIB, None), (256, None, 225), (384, 64 * GIB, None), (512, None, None)]:
            self.engine["block_size"] = size
            with self.subTest(size=size):
                expected = self.plan(profile=profile, blocks=blocks)
                actual = self.plan(profile=profile, blocks=blocks, use_framework=True)
                self.assertIn(actual.pop("planner_source"), ("vllm", "vllm-ascend"))
                self.assertEqual(expected.pop("planner_source"), "snapshot")
                self.assertEqual(actual, expected)
