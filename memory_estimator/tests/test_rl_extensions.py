import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from memory_estimator.rl import RLMemoryEstimator, load_rl_config
from memory_estimator.rl.config import Teacher
from memory_estimator.rl.data import microbatches
from memory_estimator.rl.estimator import role_config
from memory_estimator.rl.runtime import VerlHybridRuntime, sync_disaggregated
from memory_estimator.rl.strategy import search_splits
from memory_estimator.rollout.requests import Request, simulate_requests
from memory_estimator.training.memory.attention import attention_memory
from memory_estimator.utils.calibration import apply_rl_calibration, fit_rl_calibration, validate_rl_calibration
from memory_estimator.utils.profiler.verl_trace import load_trace_measurements

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


class RolloutAndDataTests(unittest.TestCase):
    def setUp(self):
        self.base = load_rl_config(EXAMPLES / "rl_ppo_separate_async.json")

    def test_prefix_trie_chunked_prefill_and_tool_wait(self):
        rollout = replace(
            self.base.rollout,
            block_size=4,
            max_num_batched_tokens=4,
            max_num_seqs=1,
            prefix_sharing=True,
            prefix_cache_blocks=3,
            prefill_chunk_tokens=2,
        )
        samples = [Request(0, 8, ((2, 4, 3), (2, 0, 0))), Request(1, 8, ((3, 0, 0),))]
        result, _, curve = simulate_requests(samples, rollout, (("same", "x"), ("same", "y")))
        self.assertGreater(len({usage.blocks for _, usage in curve}), 1)
        self.assertEqual(result["prefix_hit_tokens"], 4)
        self.assertLessEqual(result["batched_tokens"], 4)
        self.assertGreater(result["active_sequences"], rollout.max_num_seqs)  # suspended KV stays live
        self.assertGreater(result["ticks"], 4)
        with self.assertRaisesRegex(ValueError, "enable chunked prefill"):
            simulate_requests(samples, replace(rollout, prefill_chunk_tokens=0), ())

    def test_microbatch_caps_and_eager_segment_mask(self):
        self.assertEqual(microbatches([8, 8, 4], 1, 12, "packing", True), [[8, 4], [8]])
        self.assertEqual(microbatches([8, 8, 4], 1, 12, "padded", True), [[8], [8], [4]])
        self.assertEqual(microbatches([8, 4], 1, 12, "remove_padding", False), [[8], [4]])
        config, _ = role_config(self.base, self.base.actor, "actor_update")
        config = replace(config, memory=replace(config.memory, attention="eager"))
        basic = replace(config, training=replace(config.training, batch=1, seq=12))
        packed = replace(basic, training=replace(basic.training, sequence_segments=(8, 4)))
        self.assertLess(
            attention_memory(packed.validate(), 0).score_elements, attention_memory(basic, 0).score_elements
        )

    def test_partial_rollout_and_watermark(self):
        workflow = replace(
            self.base.workflow,
            use_reference=False,
            recompute_old_logprob=False,
            reward_type="rule",
            parameter_sync_step=1,
            partial_rollout=True,
            partial_replay_ticks=5,
            queue_batches=3,
            queue_low_watermark=0,
            algorithm="grpo",
            stage_durations={"rollout": 100, "actor_update": 1},
        )
        cfg = replace(self.base, workflow=workflow, critic=None, reference=None, reward=None)
        result = RLMemoryEstimator(cfg).estimate(False)
        fragments = result["rollout_fragments"][1]
        self.assertEqual([x["name"] for x in fragments], ["rollout_partial", "rollout"])
        self.assertEqual([x["policy_version"] for x in fragments], [0, 1])
        self.assertEqual(sum(x["end"] - x["start"] for x in fragments), 105)
        self.assertEqual(result["queue_low_watermark"], 0)

    def test_mopd_hybrid_and_strategy(self):
        teacher = replace(self.base.actor, residency="active", forward_micro_batch=2)
        actor = replace(self.base.actor, data_layout="packing", dynamic_batch=True, max_tokens_per_rank=80)
        rollout = replace(
            self.base.rollout,
            dynamic_scheduling=True,
            max_num_batched_tokens=32,
            prefill_chunk_tokens=8,
            weight_residency="active",
            free_cache_engine=True,
        )
        workload = replace(
            self.base.workload,
            prompts=2,
            prompt_tokens=16,
            trajectory_profiles=(((3, 5, 2), (4, 0, 0)),),
            steps=2,
            actor_minibatch=0,
        )
        workflow = replace(
            self.base.workflow,
            use_reference=False,
            algorithm="mopd",
            reward_type="rule",
            initial_weight_sync=False,
            sync_export_mode="layered",
            sync_transport="host",
            weight_restore_groups=3,
            weight_restore_staging_mib=2,
            wakeup_ticks=3,
            sleep_ticks=1,
        )
        cfg = replace(
            self.base,
            actor=actor,
            reference=None,
            critic=None,
            reward=None,
            rollout=rollout,
            workload=workload,
            teachers=(Teacher("a", teacher), Teacher("b", teacher, 8, "topk_forward_kl")),
            workflow=workflow,
        )
        result = RLMemoryEstimator(cfg).estimate()
        self.assertIn("0:teacher_log_prob:a", result["stage_parameters"])
        self.assertIn("0:teacher_log_prob:b", result["stage_parameters"])
        self.assertIn("per_device", result["stage_parameters"]["0:actor_update"])
        self.assertIn("scheduler", result["rollout_ranks"][rollout.devices[0]])
        self.assertTrue(any("rollout.restore_staging" in row for row in result["device_results"][8]["timeline"]))
        self.assertTrue(any("sync.fsdp_materialize" in row for row in result["device_results"][0]["timeline"]))
        self.assertTrue(any("distillation.kl_workspace" in row for row in result["device_results"][0]["timeline"]))
        search = search_splits(
            cfg,
            actor_counts=[4, 5, 8],
            train_tokens_per_second_per_device=1000,
            prefill_tokens_per_second_per_replica=1000,
            decode_tokens_per_second_per_replica=100,
            seconds_per_tick=0.01,
        )
        self.assertEqual(len(search["candidates"]), 2)
        self.assertEqual(len(search["rejected"]), 1)
        self.assertIn(search["best"], search["pareto"])


class ProfilerTests(unittest.TestCase):
    def test_timestamp_alignment_rank_mapping_and_calibration(self):
        trace = {"traceEvents": [{"ph": "X", "name": "update_actor", "ts": 11, "dur": 3}]}
        snapshot = {
            "segments": [{"device": 0, "total_size": 1024, "allocated_size": 100}],
            "device_traces": [
                [
                    {"action": "alloc", "time_us": 110, "size": 100},
                    {"action": "alloc", "time_us": 112, "size": 400},
                    {"action": "free_requested", "time_us": 113, "size": 400},
                    {"action": "free_completed", "time_us": 114, "size": 400},
                ]
            ],
        }
        manifest = [
            {
                "trace": "trace.json",
                "snapshot": "snapshot.json",
                "stage_names": {"update_actor": "actor_update"},
                "device": 3,
                "snapshot_device": 0,
                "first_step": 0,
                "clock_offset_us": 100,
            }
        ]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, value in [("trace", trace), ("snapshot", snapshot), ("manifest", manifest)]:
                (root / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
            samples = load_trace_measurements(root / "manifest.json")
        self.assertEqual(samples[0]["allocated_bytes"], 500)
        stages = [{"name": "actor_update", "step": 0}]
        report = {
            "stages": stages,
            "stage_device_peaks": {"0:actor_update": {3: 250}},
            "config": {"cluster": {"capacity_gib": 1, "reserve_overhead": 0.05}},
        }
        calibration = fit_rl_calibration(report, samples)
        self.assertEqual(calibration["stages"]["actor_update"]["allocation_factor"], 2)
        calibrated = apply_rl_calibration(report, calibration)
        self.assertEqual(calibrated["peak_reserved_estimate_bytes"], 1024)
        validation = validate_rl_calibration(calibrated, [{**samples[0], "allocated_bytes": 625}])
        self.assertEqual(validation["max_absolute_error_percent"]["allocated"], 20)


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_fsdp_export_native_loader_and_commit_order(self):
        for backend in ("vllm", "sglang"):
            events = []

            class Actor:
                is_param_offload_enabled = False

                def get_per_tensor_param(self, *, layered_summon, base_sync_done):
                    events.append(("export", layered_summon, base_sync_done))
                    return iter([("block.weight", 4)]), None

            class Rollout:
                config = SimpleNamespace(free_cache_engine=True)
                sleep_level = 1

                async def release(self):
                    events.append("sleep")

                async def resume(self, *, tags):
                    events.extend(tags)

                async def update_weights(self, weights, **options):
                    events.append(("load", list(weights), options["global_steps"]))

            async def barrier():
                events.append("barrier")

            engine = VerlHybridRuntime(Actor(), Rollout(), backend=backend, barrier=barrier)
            await engine.sleep()
            await engine.wake_and_sync(2, step=1)
            prefix = ["sleep", "weights"] if backend == "vllm" else ["sleep"]
            self.assertEqual(
                events,
                prefix
                + [
                    ("export", True, True),
                    ("load", [("block.weight", 4)], 2),
                    "barrier",
                    "kv_cache",
                ],
            )
            self.assertTrue(engine.ready)
            self.assertEqual(engine.version, 2)

            class Manager:
                async def update_weights(self, *, global_steps):
                    events.append(("publish", global_steps))
                    return {"bytes": 4}

                async def wait_for_weight_update(self):
                    events.append("commit")

            self.assertEqual(await sync_disaggregated(Manager(), 3), {"bytes": 4})
            self.assertEqual(events[-2:], [("publish", 3), "commit"])
