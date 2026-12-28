import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from memory_estimator.adapters.verl.__main__ import run
from memory_estimator.adapters.verl.config import adapt_config
from memory_estimator.adapters.verl.execution import event_dag
from memory_estimator.adapters.verl.observe import ObserverConfig, WorkerObserver, ledger
from memory_estimator.adapters.verl.source import scan_source
from memory_estimator.adapters.verl.storage import replay_storage
from memory_estimator.adapters.verl.tuning import fit_residuals, search_native
from memory_estimator.core.config import read_config_mapping
from memory_estimator.core.tensor import group_layouts

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def inputs():
    config = read_config_mapping(EXAMPLES / "verl_resolved_tiny.json")
    deployment = read_config_mapping(EXAMPLES / "verl_deployment_tiny.json")
    deployment["model_paths"]["tiny-local-example"] = str(EXAMPLES / "hf_tiny_config.json")
    return config, deployment


class AdapterTest(unittest.TestCase):
    def test_source_scan_tracks_rollout_dispatch_moves(self):
        old = "verl/trainer/ppo/v1/trainer_base.py"
        new = "verl/trainer/ppo/v1/streaming_dataloader.py"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / old).parent.mkdir(parents=True)
            implementation = "    def _submit_batch_to_rollout(self): ...\n"
            (root / old).write_text("class PPOTrainer:\n" + implementation, encoding="utf-8")
            self.assertEqual(scan_source(root)["rollout"][0]["source_class"], "PPOTrainer")
            (root / new).write_text("class StreamingDataloader:\n" + implementation, encoding="utf-8")
            row = scan_source(root)["rollout"][0]
            self.assertEqual(row["source_class"], "StreamingDataloader")
            self.assertEqual(row["confidence"], "SYMBOL_PRESENT")

    def test_native_fsdp2_moe_uses_dense_mesh_and_stage_offload(self):
        native, deployment = inputs()
        deployment["model_overrides"] = {"tiny-local-example": {"experts": 4, "top_k": 2}}
        actor = native["actor_rollout_ref"]["actor"]
        actor["strategy"] = "fsdp2"
        actor["fsdp_config"].update(param_offload=True, optimizer_offload=True, model_dtype="bf16")
        actor["optim"] = {"optimizer_impl": "torch.optim", "optimizer": "AdamW"}
        config, _ = adapt_config(native, deployment)
        role = config.actor
        self.assertEqual(role.residency, "active")
        self.assertEqual(role.optimizer_residency, "update_only")
        self.assertFalse(role.config.memory.cpu_offload)
        self.assertFalse(role.config.memory.swap_optimizer)
        self.assertEqual(role.config.training.optimizer_dtype, "bf16")
        group = group_layouts(role.config, 0)["layers.0"]
        experts = [layout for layout in group if layout.param.kind == "expert"]
        self.assertEqual(len(experts), 2)
        self.assertTrue(all(item.degree == 2 and item.local_shape[0] == 2 for item in experts))

    def test_native_config_algorithm_and_search(self):
        native, deployment = inputs()
        native["actor_rollout_ref"]["actor"]["fsdp_config"]["turbo_config"] = {
            "distributed": {"fully_shard_parallel_size": 16}
        }
        cfg, info = adapt_config(native, deployment)
        self.assertEqual(cfg.actor.config.parallel.fsdp, 2)
        self.assertEqual(cfg.workload.actor_minibatch, 8)
        self.assertEqual(info["adv_estimator"], "grpo")
        self.assertFalse(any(stage["name"] == "critic_update" for stage in run(native, deployment)["memory"]["stages"]))
        native["algorithm"]["adv_estimator"] = "reinforce_plus_plus"
        self.assertEqual(adapt_config(native, deployment)[1]["adv_estimator"], "reinforce_plus_plus")
        search = search_native(
            native, deployment, {"grid": {"actor_rollout_ref.rollout.tensor_model_parallel_size": [1, 2, 3]}}
        )
        self.assertEqual(len(search["candidates"]), 2)
        self.assertEqual(len(search["rejected"]), 1)

    def test_timing_and_residual_capacity_change(self):
        native, deployment = inputs()
        deployment["performance_rates"] = {
            "us_per_tick": 1000,
            "actor_tokens_per_second_per_rank": 1000,
            "prefill_tokens_per_second_per_replica": 1000,
            "decode_tokens_per_second_per_replica": 500,
            "weight_transfer_bytes_per_second_per_rank": 1e6,
        }
        baseline = run(native, deployment)
        self.assertGreater(baseline["workflow_performance"]["stage_busy_us"]["actor_update"], 0)
        deployment["calibration_profile"] = "mock"
        search = search_native(
            native,
            deployment,
            {
                "grid": {"actor_rollout_ref.rollout.tensor_model_parallel_size": [2]},
                "residual_samples": [
                    {
                        "profile": "mock",
                        "stage": "actor_update",
                        "predicted_allocated_bytes": 100,
                        "measured_allocated_bytes": 20 * 2**30,
                    }
                ],
            },
        )
        self.assertIsNone(search["best"])
        self.assertFalse(search["candidates"][0]["feasible"])

    def test_native_separate_async_pool(self):
        native, deployment = inputs()
        native["trainer"]["v1"] = {"trainer_mode": "separate_async", "separate_async": {"parameter_sync_step": 2}}
        native["actor_rollout_ref"]["hybrid_engine"] = False
        native["actor_rollout_ref"]["rollout"].update(nnodes=1, n_gpus_per_node=2)
        cfg, _ = adapt_config(native, deployment)
        self.assertEqual(cfg.rollout.devices, (2, 3))
        self.assertEqual(cfg.workflow.parameter_sync_step, 2)

    def test_critical_path_and_link_overlap(self):
        result = event_dag(
            [
                {"id": "forward", "device": 0, "stream": "compute", "duration_us": 10},
                {"id": "prefetch", "device": 0, "stream": "comm", "communication_bytes": 4},
                {"id": "backward", "device": 0, "stream": "compute", "duration_us": 5, "dependencies": ["prefetch"]},
            ],
            {"link_bytes_per_second": 200000},
        )
        self.assertEqual(result["wall_us"], 25)
        self.assertEqual(result["critical_path"], ["prefetch", "backward"])

    def test_async_reclamation_keeps_storage_live(self):
        common = {"worker": "worker", "device": 0, "storage_id": "p"}
        events = [
            {**common, "action": "allocate", "time_us": 0, "bytes": 100},
            {**common, "action": "bind", "time_us": 1, "tensor_id": "view"},
            {**common, "action": "unbind", "time_us": 2, "tensor_id": "view"},
            {**common, "action": "free_requested", "time_us": 3},
            {**common, "action": "allocate", "time_us": 4, "storage_id": "gather", "bytes": 30},
            {**common, "action": "reusable", "time_us": 5},
        ]
        self.assertEqual(replay_storage(events)["peaks"][0]["bytes"], 130)

    def test_residuals_do_not_mix_profiles(self):
        sample = {"profile": "A", "stage": "actor_update", "predicted_duration_us": 20, "measured_duration_us": 30}
        self.assertEqual(
            fit_residuals([sample, {**sample, "profile": "B", "measured_duration_us": 200}], "A")["actor_update"][
                "duration_us"
            ],
            {"samples": 1, "delta": 10},
        )


class MockWorkerIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_observer_preserves_worker_path_and_deduplicates_views(self):
        storage = SimpleNamespace(nbytes=lambda: 40, data_ptr=lambda: 101)
        tensor = SimpleNamespace(
            shape=(4,),
            dtype="bf16",
            device="npu:0",
            stride=lambda: (1,),
            storage_offset=lambda: 0,
            untyped_storage=lambda: storage,
        )
        samples = []
        errors = []
        counters = {"allocated_bytes": 40, "reserved_bytes": 50, "physical_used_bytes": 80}
        observer = WorkerObserver(
            ObserverConfig(enabled=True, mode="deep", collect_storage=True),
            worker="actor-0",
            device=0,
            read_counters=lambda: counters,
            sink=samples.append,
            report_error=errors.append,
        )

        async def infer():
            return tensor

        result = await observer.acall(
            infer, stage="old_log_prob", step=0, tensors=lambda: [("tokens", tensor), ("view", tensor)]
        )
        self.assertIs(result, tensor)
        self.assertEqual(ledger(samples, {"0": 100})["0"]["by_allocator"]["actor-0"]["visible_storage_peak_bytes"], 40)
        self.assertEqual(ledger(samples, {"0": 100})["0"]["minimum_available_bytes"], 20)

        def fail():
            raise RuntimeError("original worker error")

        observer.sink = fail
        with self.assertRaisesRegex(RuntimeError, "original worker error"):
            observer.call(fail, stage="actor_update", step=0)
        self.assertEqual(len(errors), 1)
