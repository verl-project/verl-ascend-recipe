import unittest
from dataclasses import replace
from math import prod
from pathlib import Path

from memory_estimator.adapters.hf_model_parser import from_hf_config
from memory_estimator.core.config import (
    Config,
    Hardware,
    Memory,
    Model,
    Parallel,
    Training,
    load_config,
)
from memory_estimator.core.parallel.fsdp import Mesh, shard_size
from memory_estimator.core.tensor import layout
from memory_estimator.core.timeline import Timeline
from memory_estimator.models.layers import Param, inventory
from memory_estimator.training.estimator import MemoryEstimator
from memory_estimator.training.memory.activation import layer_memory
from memory_estimator.training.optimization.quantization import quant_bytes
from memory_estimator.training.scheduler import (
    CustomFSDPScheduler,
    GroupRun,
    NativeFSDPScheduler,
)
from memory_estimator.utils.calibration import compare_measurement
from memory_estimator.utils.search import search_strategies


class Tests(unittest.TestCase):
    def config(self):
        return Config(
            Model(layers=2, hidden=128, heads=8, kv_heads=4, intermediate=256, vocab=1024),
            Parallel(world_size=4, fsdp=2, tp=2),
            Training(seq=128),
            Memory(),
            Hardware(),
        )

    def test_independent_mesh(self):
        c = self.config()
        m = Mesh.from_config(c)
        self.assertEqual(m.coords(3)["fsdp"], 1)
        self.assertEqual(m.coords(3)["tp"], 1)

    def test_layout(self):
        c = self.config()
        weight_layout = layout(c, Param("w", (256, 128), "x", tp_axis=0), 0)
        self.assertEqual(weight_layout.local_shape, (64, 128))
        self.assertEqual(weight_layout.full, 128 * 128)

    def test_uneven(self):
        self.assertEqual([shard_size(5, 4, r) for r in range(4)], [2, 2, 1, 0])

    def test_tied(self):
        c = self.config()
        self.assertFalse(any(x.name == "lm_head.weight" for x in inventory(c)))

    def test_efsdp_axis(self):
        c = replace(
            self.config(), model=replace(self.config().model, experts=8), parallel=Parallel(world_size=4, ep=2, efsdp=2)
        )
        w = Param("w", (8, 12, 16), "e", "expert", quantizable=True)
        self.assertEqual(layout(c, w, 0).local_shape, (4, 6, 16))
        c = replace(c, memory=Memory(quantization="mxfp8", low_precision_ag=True))
        self.assertEqual(layout(c, w, 0).local_shape, (2, 12, 16))

    def test_invalid(self):
        c = self.config()
        for p in (replace(c.parallel, fsdp=3), replace(c.parallel, cp_strategy="kcp"), replace(c.parallel, ep=2)):
            with self.assertRaises(ValueError):
                replace(c, parallel=p).validate()

    def test_event_sweep(self):
        tl = Timeline(1)
        tl.interval("a", 10, "x", "x", 0, 2)
        tl.interval("b", 20, "y", "y", 1, 3)
        p = tl.sweep()
        self.assertEqual(p["peak_allocated_bytes"], 30)
        self.assertEqual(sum(p["breakdown"].values()), 30)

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

    def test_quant(self):
        self.assertEqual(quant_bytes((2, 33), 32, 1), 132)

    def test_chunk(self):
        c = replace(self.config(), training=Training(batch=4, seq=128))
        a = layer_memory(c, 0)
        b = layer_memory(replace(c, memory=Memory(chunk_batch=1)), 0)
        self.assertEqual(a.saved, b.saved)
        self.assertGreater(a.temporary, b.temporary)

    def test_recompute(self):
        c = self.config()
        r = MemoryEstimator(c).estimate_rank(0)
        q = MemoryEstimator(replace(c, memory=Memory(recompute=True))).estimate_rank(0)
        self.assertGreater(r["peak_allocated_bytes"], 0)
        self.assertGreater(q["peak_allocated_bytes"], 0)
        self.assertLess(layer_memory(c, 0).boundary, layer_memory(c, 0).saved)

    def test_offload(self):
        c = replace(self.config(), memory=Memory(swap_activation=True, swap_optimizer=True, cpu_offload=True))
        self.assertGreater(MemoryEstimator(c).estimate_rank(0)["peak_host_bytes"], 0)

    def test_custom(self):
        c = replace(
            self.config(),
            parallel=replace(self.config().parallel, implementation="custom", group_granularity="submodule"),
        )
        got = MemoryEstimator(c).estimate_rank(0)
        self.assertEqual(sum(got["breakdown"].values()), got["peak_allocated_bytes"])
        self.assertEqual(sum(x["bytes"] for x in got["live_storages_at_peak"]), got["peak_allocated_bytes"])

    def test_scheduler(self):
        r = [
            GroupRun("a", "h", 0, 0, 8, 0, "fwd", 0),
            GroupRun("b", "h", 1, 10, 18, 0, "fwd", 0),
            GroupRun("c", "h2", 0, 20, 28, 0, "fwd", 10),
        ]
        self.assertGreater(CustomFSDPScheduler().ag_release(r, 0, 30), NativeFSDPScheduler().ag_release(r, 0, 30))

    def test_accumulation(self):
        c = replace(self.config(), training=Training(seq=128, accumulation_steps=2, sync_each_microstep=False))
        r = MemoryEstimator(c).estimate_rank(0)
        self.assertTrue(any("accumulated_full_gradient" in x for x in r["timeline"]))

    def test_rank_search(self):
        c = self.config()
        r = MemoryEstimator(c).estimate()
        self.assertEqual(len(r["rank_summaries"]), 4)
        self.assertEqual(
            r["worst_rank"]["peak_allocated_bytes"], max(x["peak_allocated_bytes"] for x in r["rank_summaries"])
        )

    def test_search(self):
        s = search_strategies(
            self.config(),
            fsdp_values=[2, 3],
            tp_values=[2],
            ep_values=[1],
            efsdp_values=[1],
            cp_values=[1],
            prefetch_values=[0],
        )
        self.assertEqual(len(s["results"]), 1)
        self.assertEqual(len(s["rejected"]), 1)

    def test_measurement(self):
        r = MemoryEstimator(self.config()).estimate([0])
        self.assertEqual(
            compare_measurement(r, allocated_bytes=r["worst_rank"]["peak_allocated_bytes"])["allocated"][
                "signed_error_percent"
            ],
            0,
        )

    def test_hf_adapter(self):
        m = from_hf_config(
            {
                "num_hidden_layers": 2,
                "hidden_size": 128,
                "num_attention_heads": 8,
                "intermediate_size": 256,
                "vocab_size": 1024,
            }
        )
        self.assertEqual(m.kv_heads, 8)

    def test_qwen3_moe_checkpoint_parameter_bytes(self):
        model = from_hf_config(
            {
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
        )
        tensors = {param.name: param.shape for param in inventory(Config(model=model))}
        self.assertEqual(tensors["layers.0.q"], (4096, 2048))
        self.assertEqual(tensors["layers.0.k"], (512, 2048))
        self.assertEqual(tensors["layers.0.q_norm"], (128,))
        self.assertEqual(tensors["layers.0.k_norm"], (128,))
        self.assertEqual(2 * sum(map(prod, tensors.values())), 61064245248)

    def test_examples(self):
        for name in ["dense", "moe"]:
            c = load_config(Path(__file__).parents[2] / "examples" / (name + ".json"))
            result = MemoryEstimator(c).estimate([0])
            self.assertTrue(result["worst_rank"]["fits_estimated_capacity"])


if __name__ == "__main__":
    unittest.main()
