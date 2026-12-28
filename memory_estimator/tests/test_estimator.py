import unittest
from math import prod

from memory_estimator.core.tensor import shard_shape
from memory_estimator.core.timeline import Timeline
from memory_estimator.models.layers import qwen3_shapes


class ShapeTests(unittest.TestCase):
    def setUp(self):
        self.hf = {
            "model_type": "qwen3_moe",
            "num_hidden_layers": 48,
            "hidden_size": 2048,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "intermediate_size": 6144,
            "vocab_size": 151936,
            "num_experts": 128,
            "moe_intermediate_size": 768,
            "num_experts_per_tok": 8,
            "tie_word_embeddings": False,
        }

    def test_qwen3_moe_checkpoint_parameter_bytes(self):
        tensors = qwen3_shapes(self.hf)
        self.assertEqual(tensors["model.layers.0.self_attn.q_proj.weight"], (4096, 2048))
        self.assertEqual(tensors["model.layers.0.self_attn.k_proj.weight"], (512, 2048))
        self.assertEqual(tensors["model.layers.0.self_attn.q_norm.weight"], (128,))
        self.assertEqual(tensors["model.layers.0.self_attn.k_norm.weight"], (128,))
        self.assertEqual(2 * sum(map(prod, tensors.values())), 61_064_245_248)

    def test_dense_tied_embeddings_and_separate_projections(self):
        dense = dict(
            model_type="qwen3",
            num_hidden_layers=1,
            hidden_size=16,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=5,
            vocab_size=32,
            tie_word_embeddings=True,
        )
        tensors = qwen3_shapes(dense)
        self.assertNotIn("lm_head.weight", tensors)
        # Independent 5-row projections shard as [2, 2, 1, 0] each.
        weights = [tensors[f"model.layers.0.mlp.{name}_proj.weight"] for name in ("gate", "up")]
        rows = [sum(shard_shape(shape, 4, rank)[0] for shape in weights) for rank in range(4)]
        self.assertEqual(rows, [4, 4, 2, 0])

    def test_sparse_cadence_with_dense_override(self):
        hf = dict(self.hf, num_hidden_layers=4, decoder_sparse_step=2, mlp_only_layers=[1])
        hf["num_local_experts"] = hf.pop("num_experts")
        tensors = qwen3_shapes(hf)
        self.assertEqual(tensors["model.layers.0.mlp.down_proj.weight"], (2048, 6144))
        self.assertEqual(tensors["model.layers.1.mlp.down_proj.weight"], (2048, 6144))
        self.assertEqual(tensors["model.layers.3.mlp.experts.gate_up_proj"], (128, 1536, 2048))
        self.assertEqual(tensors["model.layers.3.mlp.gate.weight"], (128, 2048))

    def test_expert_shards_and_empty_rank(self):
        for ep_rank, experts in enumerate((2, 2, 1, 0)):
            local = shard_shape((5, 12, 16), 4, ep_rank)
            self.assertEqual(shard_shape(local, 2, 1, axis=1), (experts, 6, 16))
            self.assertEqual(shard_shape(local, 2, 1, axis=2), (experts, 12, 8))

    def test_invalid_dimensions(self):
        for field, value in [("num_experts_per_tok", 129), ("num_key_value_heads", 3), ("mlp_only_layers", [48])]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                qwen3_shapes({**self.hf, field: value})
        for degree, rank, axis in [(4, 4, 0), (0, 0, 0), (1, 0, 2)]:
            with self.subTest(degree=degree, rank=rank, axis=axis), self.assertRaises(ValueError):
                shard_shape((5, 4), degree, rank, axis)


class TimelineTests(unittest.TestCase):
    def test_event_sweep(self):
        tl = Timeline(1)
        tl.interval("a", 10, "x", "x", 0, 2)
        tl.interval("b", 20, "y", "y", 1, 3)
        p = tl.sweep()
        self.assertEqual(p["peak_allocated_bytes"], 30)
        self.assertEqual(sum(p["breakdown"].values()), 30)
        self.assertEqual(sum(x["bytes"] for x in p["live_storages_at_peak"]), 30)

    def test_end_exclusive(self):
        tl = Timeline(1)
        tl.interval("a", 10, "x", "x", 0, 1)
        tl.interval("b", 20, "y", "y", 1, 2)
        self.assertEqual(tl.sweep()["peak_allocated_bytes"], 20)

    def test_duplicate_storage(self):
        tl = Timeline()
        tl.interval("a", 10, "x", "x", 0, 1)
        with self.assertRaises(ValueError):
            tl.interval("a", 10, "x", "x", 0, 1)
