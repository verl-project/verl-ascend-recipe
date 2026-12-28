# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ImportError:
    torch = None

from memory_estimator.attention_profiles import GIB, PROFILES, M, causal, estimate

MODELS = {p.name: p for p in PROFILES}


class TestAttentionMemory(unittest.TestCase):
    def test_causal(self):
        for t in (1, 128, 513, 2049):
            for limit in (128, 512, 2048):
                self.assertEqual(causal(t, limit), sum(min(i + 1, limit) for i in range(t)))

    @unittest.skipIf(torch is None, "optional CPU tensor validation requires torch")
    def test_cache_tensor_sizes(self):
        # Independent CPU tensor allocations for a short request.
        t = 129

        def size(*shape, dtype=torch.bfloat16):
            return torch.empty(shape, dtype=dtype).untyped_storage().nbytes()

        for name, count, heads, dim in [
            ("Falcon-7B", 32, 1, 64),
            ("Llama-3.1-8B", 32, 8, 128),
            ("OLMo-3-7B", 32, 32, 128),
        ]:
            self.assertEqual(estimate(MODELS[name], t)["kv_GiB"] * GIB, size(count, 2, t, heads, dim))
        for name, total in [
            ("Kimi-K3", size(24, t, 576)),
            ("Kimi-K3.1-Pro", size(24, t, 576) + size(24, t, 128)),
        ]:
            state = size(69, 96, 128, 128, dtype=torch.float32) + size(69, 3, 288, 128)
            self.assertEqual(estimate(MODELS[name], t)["rollout_GiB"] * GIB, total + state)
        for name in ("GLM-5.3", "Hy4"):
            actual = size(78, t, 576) + size(21, t, 128)
            self.assertEqual(estimate(MODELS[name], t)["rollout_GiB"] * GIB, actual)
        qsa = size(10, 2, t, 2, 256) + size(10, t // 4, 128)
        gdn = size(30, 32, 128, 128, dtype=torch.float32) + size(30, 3, 64, 128)
        self.assertEqual(estimate(MODELS["Qwen4-35B-A3B"], t)["rollout_GiB"] * GIB, qsa + gdn)

    def test_index_reuse_and_sparse_work(self):
        for name in ("GLM-5.3", "Hy4"):
            row = estimate(MODELS[name], M)
            self.assertEqual(row["kv_GiB"], 87.75)
            self.assertEqual(row["index_GiB"], 5.25)
        k3 = estimate(MODELS["Kimi-K3"], M)
        pro = estimate(MODELS["Kimi-K3.1-Pro"], M)
        self.assertEqual(pro["rollout_GiB"] - k3["rollout_GiB"], 6)
        self.assertGreater(k3["qk_pairs_T_upper"], 250 * pro["qk_pairs_T_upper"])
        self.assertGreater(pro["routed_only_floor_GiB"], 61.27)

    def test_sweep(self):
        self.assertEqual(len(PROFILES), len(MODELS))
        for p in PROFILES:
            self.assertFalse(estimate(p, p.context)["extrapolated"])
            self.assertTrue(estimate(p, p.context + 1)["extrapolated"])
            for t in (M // 4, M // 2, M):
                one = estimate(p, t)
                split = estimate(p, t, cp=16)
                self.assertEqual(one["rollout_GiB"], split["rollout_GiB"])
                self.assertEqual(one["residual_GiB"], 16 * split["residual_GiB"])
                self.assertGreaterEqual(one["ep_actor_GiB"], one["fully_sharded_actor_GiB"])
                self.assertEqual(p.routed % (p.experts or 1), 0)
        with self.assertRaises(ValueError):
            estimate(PROFILES[0], M, cp=3)

    def test_window_and_shared_kv(self):
        self.assertEqual(estimate(MODELS["OLMo-3-7B"], M)["kv_GiB"], 129.5)
        row = estimate(MODELS["DeepSeek-V4.1-Flash"], M)
        self.assertAlmostEqual(row["ep_actor_GiB"], 52.605229, places=5)
        self.assertEqual(row["kv_GiB"], 2.5 + 40 * 128 * 1024 / GIB)

    def test_html_report(self):
        import json
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.html"
            subprocess.run(
                [sys.executable, "-m", "memory_estimator.attention_profiles", "--html", str(output)], check=True
            )
            data = output.read_text(encoding="utf-8").split("const rows=", 1)[1]
            rows, _ = json.JSONDecoder().raw_decode(data)
            self.assertEqual(len(rows), len(PROFILES) * 3 * 4)
            self.assertEqual({r["cp"] for r in rows}, {1, 8, 16, 128})
