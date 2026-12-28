import unittest
from dataclasses import replace
from pathlib import Path

from memory_estimator.core.config import Config, Memory, Model, Parallel, Training, load_config
from memory_estimator.core.config.model_config import AttentionSpec
from memory_estimator.models.layers import parameter_specs
from memory_estimator.training.estimator import MemoryEstimator
from memory_estimator.training.memory.attention import attention_memory

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


class AttentionTests(unittest.TestCase):
    def config(self, kind="gqa", strategy="ulysses", **kwargs):
        return Config(
            Model(
                layers=1,
                hidden=128,
                heads=8,
                kv_heads=4,
                intermediate=256,
                vocab=1024,
                attention_layers=(AttentionSpec(kind=kind, **kwargs),),
            ),
            Parallel(world_size=4, fsdp=4, cp=4, cp_strategy=strategy),
            Training(seq=1024),
            Memory(),
        )

    def test_ulysses_layout(self):
        c = self.config().validate()
        a = attention_memory(c, 0)
        self.assertEqual(a.layout["q_compute_shape"], [1, 1024, 2, 16])

    def test_mqa_reject_a2a(self):
        with self.assertRaises(ValueError):
            self.config("mqa").validate()

    def test_mqa_gather(self):
        c = self.config("mqa", "kv_allgather").validate()
        self.assertEqual(attention_memory(c, 0).cp_buffer, 1024 * 2 * 16 * 2)

    def test_ring_bound(self):
        c = self.config("gqa", "ring").validate()
        a = attention_memory(c, 0)
        b = attention_memory(replace(c, parallel=replace(c.parallel, cp_strategy="kv_allgather")), 0)
        self.assertLess(a.cp_buffer, b.cp_buffer)

    def test_hierarchical(self):
        c = self.config("gqa", "hierarchical", hierarchical_ulysses=2).validate()
        a = attention_memory(c, 0)
        self.assertEqual(a.layout["outer_cp"], 2)
        self.assertEqual(a.layout["sequence_after_a2a"], 512)

    def test_mla_latent(self):
        a = attention_memory(
            self.config("mla", "kv_allgather", kv_representation="latent", kv_lora_rank=64).validate(), 0
        )
        b = attention_memory(
            self.config("mla", "kv_allgather", kv_representation="expanded", kv_lora_rank=64).validate(), 0
        )
        self.assertLess(a.cp_buffer, b.cp_buffer)

    def test_mla_params(self):
        c = self.config("mla", "ring", q_lora_rank=32).validate()
        names = [x[0] for x in parameter_specs(c, 0)]
        self.assertIn("q_a", names)
        self.assertIn("kv_b", names)

    def test_swa_halo(self):
        c = self.config("swa", "halo", window=64).validate()
        self.assertEqual(attention_memory(c, 0).cp_buffer, 63 * 4 * 16 * 2 * 2)

    def test_dsa_indexer(self):
        c = self.config("dsa", "kv_allgather", sparse_topk=32, index_materializes_scores=True).validate()
        self.assertEqual(attention_memory(c, 0).detail["indexer_score_bytes"], 256 * 1024 * 4)

    def test_state_exchange(self):
        c = self.config("kda", "state_prefix", state_key_dim=16, state_value_dim=32).validate()
        a = attention_memory(c, 0)
        self.assertEqual(a.state_exchange, 1 * 8 * 16 * 32 * 4 * 2 * 4)
        self.assertGreater(a.state_saved, 0)

    def test_kcp_dispatch(self):
        c = load_config(EXAMPLES / "hybrid_kcp.json")
        self.assertEqual(attention_memory(c, 0).strategy, "ulysses")
        self.assertEqual(attention_memory(c, 1).strategy, "state_prefix")
        r = MemoryEstimator(c).estimate([0])
        self.assertEqual(len(r["worst_rank"]["attention_layers"]), 4)

    def test_kcp_validation(self):
        c = load_config(EXAMPLES / "hybrid_kcp.json")
        with self.assertRaises(ValueError):
            replace(c, training=replace(c.training, batch=2)).validate()

    def test_mixed(self):
        c = load_config(EXAMPLES / "multi_attention.json")
        r = MemoryEstimator(c).estimate([0])["worst_rank"]
        self.assertEqual(len(r["attention_layers"]), 6)
        self.assertTrue(any("attention_state" in row for row in r["timeline"]))
        self.assertEqual(sum(r["breakdown"].values()), r["peak_allocated_bytes"])

    def test_recurrent_state_retention_under_recompute(self):
        config = self.config("kda", "state_prefix", state_key_dim=16, state_value_dim=32)
        normal = MemoryEstimator(config).estimate_rank(0)["timeline"]
        recompute = replace(config, memory=replace(config.memory, recompute=True))
        checkpointed = MemoryEstimator(recompute).estimate_rank(0)["timeline"]
        self.assertTrue(any("attention_state" in row for row in normal))
        self.assertFalse(any("attention_state" in row for row in checkpointed))
        self.assertTrue(any("recompute_activation" in row for row in checkpointed))
