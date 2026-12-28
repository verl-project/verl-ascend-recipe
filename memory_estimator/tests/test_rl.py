import unittest
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

from memory_estimator.models.layers import inventory
from memory_estimator.rl.config import load_rl_config
from memory_estimator.rl.estimator import (
    RLMemoryEstimator,
    complement,
    forward_intervals,
    merge,
    role_config,
)
from memory_estimator.rl.workflow import schedule
from memory_estimator.rollout.estimator import estimate_rollout_rank
from memory_estimator.training.estimator import MemoryEstimator

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


class RLTests(unittest.TestCase):
    def sync(self):
        return load_rl_config(EXAMPLES / "rl_grpo_colocated.json")

    def async_cfg(self):
        return load_rl_config(EXAMPLES / "rl_ppo_separate_async.json")

    def test_merge(self):
        self.assertEqual(merge([(1, 2), (2, 4), (8, 9)]), [(1, 4), (8, 9)])
        self.assertEqual(list(complement([(1, 4), (8, 9)], 10)), [(0, 1), (4, 8), (9, 10)])

    def test_grpo(self):
        stages, _ = schedule(self.sync())
        names = {s.name for s in stages}
        self.assertNotIn("critic_update", names)
        self.assertIn("validation_rollout", names)
        self.assertIn("checkpoint", names)

    def test_ppo(self):
        stages, _ = schedule(self.async_cfg())
        names = {s.name for s in stages}
        self.assertTrue({"critic_value", "critic_update", "reward_score", "ref_log_prob", "actor_update"} <= names)

    def test_async_overlap(self):
        ss, vs = schedule(self.async_cfg())
        r = next(s for s in ss if s.name == "rollout" and s.step == 1)
        p = next(s for s in ss if s.name == "reward_score" and s.step == 0)
        self.assertLess(max(r.start, p.start), min(r.end, p.end))
        self.assertEqual(vs[0], 0)
        self.assertEqual(vs[1], 0)

    def test_sync_nonoverlap(self):
        ss, _ = schedule(self.sync())
        for a, b in pairwise(ss):
            self.assertLessEqual(a.end, b.start)

    def test_roles_validation(self):
        c = self.async_cfg()
        with self.assertRaises(ValueError):
            replace(c, critic=None).validate()
        with self.assertRaises(ValueError):
            replace(c, rollout=replace(c.rollout, devices=c.actor.devices)).validate()

    def test_ref_shared(self):
        c = self.sync()
        c = replace(c, reference=None, workflow=replace(c.workflow, ref_in_actor=True))
        ss, _ = schedule(c.validate())
        self.assertEqual(next(s for s in ss if s.name == "ref_log_prob").role, "actor")

    def test_forward_no_grad(self):
        c = self.sync()
        rc, _ = role_config(c, c.actor, "old_log_prob")
        tl = forward_intervals(rc, 0, "old_log_prob")
        categories = {e.storage.category for e in tl.events}
        self.assertNotIn("gradient", categories)
        self.assertNotIn("saved_activation", categories)

    def test_role_uses_layer_model_without_changing_training_config(self):
        config = self.sync()
        role_model, _ = role_config(config, config.actor, "actor_update")
        self.assertIn("attention_layers", MemoryEstimator(role_model).estimate_rank(0))
        self.assertNotIn("attention_layers", MemoryEstimator(config.actor.config).estimate_rank(0))

    def test_forward_uses_quantized_all_gather_and_collective_workspace(self):
        config = self.sync()
        role_model, _ = role_config(config, config.actor, "old_log_prob")
        options = replace(role_model.memory, quantization="mxfp8", low_precision_ag=True)
        hardware = replace(role_model.hardware, collective_workspace_bytes=4096)
        optimized = replace(role_model, memory=options, hardware=hardware).validate()

        def allocated(timeline):
            return {event.storage.id: event.storage for event in timeline.events if event.action == "ALLOC"}

        standard = allocated(forward_intervals(role_model, 0, "old_log_prob"))
        quantized = allocated(forward_intervals(optimized, 0, "old_log_prob"))
        key = "layers.0.attention:ag_out"
        self.assertLess(quantized[key].bytes, standard[key].bytes)
        self.assertEqual(quantized["layers.0.attention:ag_workspace"].bytes, 4096)

    def test_value_head(self):
        c = self.async_cfg()
        rc, _ = role_config(c, c.critic, "critic_update")
        self.assertTrue(any(x.name == "value_head.weight" for x in inventory(rc)))

    def test_kv_pool_demand(self):
        c = self.sync()
        r = replace(c.rollout, cache_mode="demand")
        m = estimate_rollout_rank(replace(c, rollout=r), 0)
        self.assertEqual(m["kv_pool_bytes"], m["kv_demand_bytes"] + m["index_demand_bytes"])
        self.assertGreater(m["blocks"], 0)

    def test_budget_cache(self):
        m = estimate_rollout_rank(self.sync(), 0)
        self.assertGreater(m["kv_pool_bytes"], m["kv_demand_bytes"])
        self.assertTrue(m["engine_budget_fits"])

    def test_cache_insufficient(self):
        c = self.sync()
        m = estimate_rollout_rank(
            replace(c, rollout=replace(c.rollout, cache_mode="fixed", fixed_cache_gib=0.00001)), 0
        )
        self.assertFalse(m["cache_demand_fits"])

    def test_pp_split(self):
        c = self.async_cfg()
        a = estimate_rollout_rank(c, 0)
        b = estimate_rollout_rank(c, 2)
        self.assertEqual(len(a["layers"]) + len(b["layers"]), c.rollout.model.layers)
        self.assertNotEqual(a["pp_rank"], b["pp_rank"])

    def test_peak_attribution(self):
        c = self.sync()
        r = RLMemoryEstimator(c).estimate()
        p = r["device_results"][r["worst_device"]]
        self.assertEqual(sum(p["breakdown"].values()), p["peak_allocated_bytes"])
        self.assertEqual(sum(x["bytes"] for x in p["live_storages_at_peak"]), p["peak_allocated_bytes"])
        self.assertTrue(r["rollout_cache_fits"])
        self.assertGreater(r["controller_host_peak_bytes"], 0)

    def test_offload_resize(self):
        c = self.sync()
        r = RLMemoryEstimator(c).estimate()
        p = r["device_results"][0]
        self.assertTrue(any(x.get("host_bytes", 0) > 0 for x in p["timeline"]))
        self.assertTrue(any(x.get("rollout.kv_pool", 0) > 0 for x in p["timeline"]))

    def test_separate_resource(self):
        c = self.async_cfg()
        r = RLMemoryEstimator(c).estimate()
        self.assertFalse(any(k.startswith("actor.") for x in r["device_results"][8]["timeline"] for k in x))
        self.assertFalse(any(k.startswith("rollout.") for x in r["device_results"][0]["timeline"] for k in x))

    def test_update_only_opt(self):
        c = self.sync()
        c = replace(c, actor=replace(c.actor, optimizer_residency="update_only"))
        result = RLMemoryEstimator(c).estimate()
        s = next(s for s in result["stages"] if s["name"] == "old_log_prob")
        prev = [x for x in result["device_results"][0]["timeline"] if x["tick"] <= s["start"]][-1]
        self.assertNotIn("actor.optimizer", prev)


if __name__ == "__main__":
    unittest.main()
