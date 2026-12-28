"""CPU regressions for K3, with optional comparisons against the patched verl checkout."""

import json
import os
import subprocess
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from memory_estimator import estimate_from_config
from memory_estimator.core.memory import GIB

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "memory_estimator" / "examples" / "kimi_k3"
MIB = 2**20


def job(four=False):
    """Relevant resolved fields only. The Hydra comparison exercises the full schema."""
    nodes, ep, ef, dp, batch, response = (4, 16, 4, 1, 16, 2048) if four else (56, 896, 1, 28, 896, 512)
    length = 1024 + response
    layer = "language_model.model.layers.{*}"
    experts = [layer + ".block_sparse_moe.experts"]
    wraps = [layer + "." + name for name in ("self_attn", "mlp", "block_sparse_moe")]
    wraps.extend(["language_model.model.embed_tokens", "language_model.lm_head"])
    plan = dict(
        param_dtype="bf16",
        output_dtype="bf16",
        reduce_dtype="bf16",
        num_to_forward_prefetch=1,
        num_to_backward_prefetch=1,
        apply_modules=dict.fromkeys(wraps, {}),
    )
    packed = dict(
        dispatcher="custom_ep_forward_fused",
        apply_modules=experts,
        apply_efsdp_modules=experts,
        efsdp_shard_placements=[["gate_up_proj", 2], ["down_proj", 1]],
    )
    dist = dict(
        fully_shard_parallel_size=nodes * 16,
        expert_parallel_size=ep,
        expert_fully_shard_parallel_size=ef,
        ulysses_parallel_size=1,
        tensor_parallel_size=1,
        fsdp_plan=plan,
        ep_plan=packed,
    )
    turbo = dict(
        distributed=dist,
        memory=dict(recompute=True, recompute_plan=[layer]),
        model=dict(attn_implementation="flash_attention_2" if four else "eager"),
    )
    fs = dict(model_dtype="bfloat16", reshard_after_forward=True, turbo_config=turbo)
    actor = dict(
        strategy="fsdp_turbo",
        fsdp_config=fs,
        use_kl_loss=True,
        optim=dict(optimizer="AdamW"),
        ppo_mini_batch_size=batch,
        use_dynamic_bsz=True,
        ppo_max_token_len_per_gpu=length,
    )
    logprob = dict(log_prob_max_token_len_per_gpu=length, log_prob_use_dynamic_bsz=True)
    ref = dict(strategy="fsdp_turbo", fsdp_config=deepcopy(fs), **logprob)
    rollout = dict(
        name="vllm",
        dtype="bfloat16",
        n=4,
        tensor_model_parallel_size=16,
        expert_parallel_size=dp * 16,
        data_parallel_size=dp,
        pipeline_model_parallel_size=1,
        free_cache_engine=True,
        enable_prefix_caching=False,
        engine_kwargs=dict(vllm={}),
        enforce_eager=False,
        enable_rollout_routing_replay=True,
        enable_chunked_prefill=True,
        checkpoint_engine=dict(update_weights_bucket_megabytes=256),
        calculate_log_probs=True,
        gpu_memory_utilization=0.6,
        max_model_len=length + 16384,
        max_num_seqs=64 if four else 32,
        max_num_batched_tokens=8192 if four else 4096,
        **logprob,
    )
    return dict(
        trainer=dict(nnodes=nodes, n_gpus_per_node=16),
        algorithm=dict(adv_estimator="grpo"),
        data=dict(train_batch_size=batch, max_prompt_length=1024, max_response_length=response),
        actor_rollout_ref=dict(
            hybrid_engine=True, actor=actor, ref=ref, rollout=rollout, model=dict(path=str(EXAMPLE))
        ),
        ray_kwargs=dict(ray_init=dict(runtime_env=dict(env_vars=dict(VERL_KIMI_MLP_CHUNK_TOKENS="128")))),
    )


def run(cfg, **kw):
    return estimate_from_config(cfg, hbm_gib=64, reserve_gib=4, **kw)


def assumptions():
    return dict(startup_free_gib=54, profile_extra_gib=3, extras=json.loads((EXAMPLE / "assumptions.json").read_text()))


class KimiTest(unittest.TestCase):
    def test_four_nodes(self):
        cfg = job(True)
        before = deepcopy(cfg)
        result = run(cfg)
        self.assertEqual(before, cfg)
        self.assertEqual(result["mesh"], dict(world=64, fsdp=64, ep=16, efsdp=4, tp=1, cp=1))
        load = result["load"]
        self.assertEqual(
            (load["replicas"], load["trajectories"], load["local_update"], load["offered"]), (4, 64, 1, 16)
        )
        self.assertEqual(load["attention"], "flash_attention_2")
        self.assertEqual(load["micro"]["actor"]["max_tokens"], 3072)
        self.assertEqual(result["sync"]["gate_up_proj"]["mode"], "gather")
        self.assertIn("init", result["over_budget_stages"])

    def test_two_rounds(self):
        report = run(job(), **assumptions())
        self.assertEqual(report["scenario_event"], "steady_generate")
        self.assertAlmostEqual(report["scenario_peak"], 57.887497, places=6)
        self.assertAlmostEqual(report["scenario_margin"], 2.112503, places=6)
        stages = report["stages"]
        self.assertAlmostEqual(stages["first_generate"]["scenario"], 46.32, places=2)
        self.assertAlmostEqual(stages["steady_backward"]["base"], 33.342278, places=6)
        self.assertEqual(
            stages["steady_generate"]["base"] - stages["first_generate"]["base"], report["state_bytes"]["adam"] / GIB
        )
        self.assertNotIn("kv_cache", stages["steady_sync"]["breakdown_bytes"])
        self.assertIn("kv_cache", stages["steady_wake"]["breakdown_bytes"])
        self.assertNotIn("rollout", stages["steady_park"]["breakdown_bytes"])
        for row in stages.values():
            self.assertEqual(sum(row["breakdown_bytes"].values()), row["base"] * GIB)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            report.export_json(path)
            self.assertEqual(json.loads(path.read_text()), report)

    def test_ep_precedes_efsdp(self):
        for ep in (896, 112, 56):
            cfg = job()
            for role in ("actor", "ref"):
                dist = cfg["actor_rollout_ref"][role]["fsdp_config"]["turbo_config"]["distributed"]
                dist.update(expert_parallel_size=ep, expert_fully_shard_parallel_size=896 // ep)
            report = run(cfg, **assumptions())
            state = report["state_bytes"]
            self.assertEqual(state["routed_parameter"], 92 * 63 * MIB)
            self.assertEqual(state["ep_parameter"], 92 * (896 // ep) * 63 * MIB)
            self.assertEqual("init" in report["over_budget_stages"], ep == 56)
            if ep == 56:
                self.assertEqual(report["stages"]["init"]["base"], 90.5625)
                self.assertIn("INIT_EP_HBM", report["failed_conditions"])
                self.assertIsNone(report["scenario_peak"])

    def test_reduced_budget(self):
        cfg = job()
        rollout = cfg["actor_rollout_ref"]["rollout"]
        rollout["gpu_memory_utilization"] = 0.54
        result = run(cfg, **assumptions())
        self.assertEqual(result["cache"]["blocks"], 264)
        self.assertEqual(result["scenario_event"], "steady_sync")
        self.assertAlmostEqual(result["scenario_peak"], 54.987686, places=6)
        rollout["gpu_memory_utilization"] = 0.52
        result = run(cfg, **assumptions())
        self.assertEqual((result["cache"]["blocks"], result["cache"]["capacity"]), (135, 19))
        self.assertIn("CONCURRENCY_TARGET", result["failed_conditions"])
        self.assertIsNone(result["scenario_peak"])

    def test_resident_state_and_temporary_buffers(self):
        report = run(job())
        stages = report["stages"]
        state = report["state_bytes"]
        self.assertEqual(state["adam"], 2 * (state["parameter"] - state["vision_parameter"]))
        for phase in ("forward", "backward"):
            terms = report["micro_peaks"]["accumulating"][phase]["breakdown"]
            self.assertEqual(terms["prior_grad"], state["gradient"])
            self.assertNotIn("gradients", terms)
        self.assertNotIn("pending_ag", stages["steady_backward"]["breakdown_bytes"])
        for prefix in ("first_", "steady_"):
            sync = stages[prefix + "sync"]["breakdown_bytes"]
            self.assertEqual(sync["receiver_clone"], sync["export"])
            self.assertEqual(sync["receiver_clone"], 2240 * MIB)
            self.assertNotIn("receiver_clone", stages[prefix + "wake"]["breakdown_bytes"])
            self.assertEqual(stages[prefix + "park"]["breakdown_bytes"]["r3_buffer"], 4096 * 93 * 16 * 12)
            self.assertNotIn("r3_snapshot", stages[prefix + "sleep"]["breakdown_bytes"])

    def test_amsgrad_and_first_rollout_epochs(self):
        cfg = job()
        actor = cfg["actor_rollout_ref"]["actor"]
        actor["optim"]["override_optimizer_config"] = {"amsgrad": True}
        actor["ppo_epochs"] = 2
        report = run(cfg)
        self.assertEqual(report["load"]["updates"], 2)
        state = report["state_bytes"]
        self.assertEqual(state["adam"], 3 * (state["parameter"] - state["vision_parameter"]))
        self.assertEqual(report["stages"]["first_backward"]["breakdown_bytes"]["adam"], state["adam"])

    def test_logprob_forward_uses_role_token_budget(self):
        cfg = job()
        root = cfg["actor_rollout_ref"]
        root["rollout"]["n"] = 8
        small = run(cfg)["stages"]
        for role in ("rollout", "ref"):
            root[role]["log_prob_max_token_len_per_gpu"] = 12288
        large = run(cfg)["stages"]
        for name in ("steady_old", "steady_ref"):
            self.assertGreater(large[name]["base"], small[name]["base"])
            self.assertIn("/mla", large[name]["operation"])
            self.assertEqual(large[name]["breakdown_bytes"]["scores"], 2 * 8 * 96 * 1536**2)
            self.assertNotIn("prior_grad", large[name]["breakdown_bytes"])
        self.assertNotIn("r3", large["steady_ref"]["breakdown_bytes"])
        root["ref"]["fsdp_config"]["turbo_config"]["model"]["attn_implementation"] = "flash_attention_2"
        flash = run(cfg)["stages"]["steady_ref"]
        self.assertEqual(flash["operation"], "lm_head/cast")
        self.assertEqual(flash["breakdown_bytes"]["logits_fp32"], 4 * 12288 * 163840)

    def test_exchange_and_direct(self):
        cfg = job()
        gate, down = run(cfg)["sync"].values()
        self.assertEqual(gate["target_bytes"], 84 * MIB)
        self.assertEqual(gate["rounds"], [dict(send=n * MIB, receive=n * MIB) for n in (64, 20)])
        self.assertEqual(down["rounds"], [dict(send=42 * MIB, receive=42 * MIB)])
        from memory_estimator.rl.weight_sync import sync_peak

        _, buffers = sync_peak(0, {"gate_up_proj": gate})
        self.assertEqual(sum(buffers.values()), 232 * MIB)
        cfg["actor_rollout_ref"]["rollout"].update(data_parallel_size=56, expert_parallel_size=896)
        gate = run(cfg)["sync"]["gate_up_proj"]
        self.assertEqual((gate["mode"], gate["additional_bytes"], gate["rounds"]), ("direct", 0, []))

    def test_planner_peer_counts_are_used(self):
        from memory_estimator.core.parallel.fsdp import Mesh
        from memory_estimator.rl.weight_sync import transfer

        def planner(*args):
            self.assertEqual(args[-1], 128)
            return [(0, (0, 7)), (1, (0, 3))], [(1, (0, 0, 0, 1, 5, 5))], 4, 2

        mesh = Mesh(4, 4, 1, 4, 1, 1)
        h = dict(num_experts=4, routed_expert_hidden_size=1, moe_intermediate_size=2)
        plan = transfer(h, mesh, 2, 1, planner, 128)["gate_up_proj"]
        self.assertEqual(plan["rounds"], [dict(send=14, receive=8), dict(send=6, receive=2)])

    @unittest.skipUnless(os.getenv("TEST_K3_VERL") == "1", "requires K3 patched verl")
    def test_patched_reshard_plan(self):
        from memory_estimator.adapters.fsdp_turbo import reshard_planner
        from memory_estimator.core.parallel.fsdp import Mesh
        from memory_estimator.rl.weight_sync import transfer

        planner, budget = reshard_planner()
        self.assertIsNotNone(planner)
        h = json.loads((EXAMPLE / "config.json").read_text())["text_config"]
        for ep in (896, 56):
            mesh = Mesh(896, 896, 1, ep, 896 // ep, 1)
            for rank in (0, 123, 895):
                with self.subTest(ep=ep, rank=rank):
                    self.assertEqual(transfer(h, mesh, 448, rank, planner, budget), transfer(h, mesh, 448, rank))

    def test_shared_backing_and_page_boundary(self):
        cfg = job()
        cache = run(cfg, **assumptions())["cache"]
        self.assertEqual(cache["stride_bytes"], 24 * 384 * 1152)
        self.assertEqual(cache["minimum_blocks"], 225)
        self.assertEqual(cache["blocks"], 653)
        self.assertEqual(cache["budget_cap_blocks"], 866)
        cfg["data"]["max_response_length"] += 1
        root = cfg["actor_rollout_ref"]
        root["actor"]["ppo_max_token_len_per_gpu"] += 1
        for role in ("ref", "rollout"):
            root[role]["log_prob_max_token_len_per_gpu"] += 1
        report = run(cfg, blocks=225)
        self.assertEqual(report["cache"]["minimum_blocks"], 257)
        self.assertIn("CONCURRENCY_TARGET", report["failed_conditions"])

    def test_fixed_pool_and_quota(self):
        cfg = job()
        engine = cfg["actor_rollout_ref"]["rollout"]["engine_kwargs"]["vllm"]
        engine["kv_cache_memory_bytes"] = 225 * 10616832 + 1
        report = run(cfg, **assumptions())
        self.assertEqual(report["cache"]["blocks"], 225)
        self.assertEqual(report["scenario_event"], "steady_sync")
        self.assertEqual(run(cfg, blocks=250)["cache"]["blocks"], 250)
        self.assertIn("STARTUP_FREE", run(cfg, startup_free_gib=25)["failed_conditions"])

    def test_partial(self):
        for field in ("startup_free_gib", "profile_extra_gib", "extras"):
            opts = assumptions()
            del opts[field]
            report = run(job(), **opts)
            self.assertIsNone(report["scenario_peak"])
            self.assertTrue(report["missing"])
            stage = report["stages"]["steady_generate"]
            self.assertAlmostEqual(stage["base"] + stage["remaining_for_unlisted"], 60)
        opts = assumptions()
        del opts["extras"]["steady_park"]
        self.assertEqual(run(job(), **opts)["missing"], ["extras.steady_park"])

    def test_microbatches(self):
        cfg = job()
        root = cfg["actor_rollout_ref"]
        root["rollout"]["log_prob_max_token_len_per_gpu"] *= 2
        root["ref"]["log_prob_max_token_len_per_gpu"] *= 4
        report = run(cfg)
        self.assertEqual([v["count"] for v in report["load"]["micro"].values()], [4, 2, 1])
        first, later = report["micro_peaks"].values()
        self.assertGreater(later["backward"]["bytes"], first["backward"]["bytes"])
        root["actor"].update(use_dynamic_bsz=False, ppo_micro_batch_size_per_gpu=2)
        root["rollout"].update(log_prob_use_dynamic_bsz=False, log_prob_micro_batch_size_per_gpu=1)
        self.assertEqual(run(cfg)["load"]["micro"]["actor"]["count"], 2)

    def test_dynamic_budget_cannot_split_trajectories(self):
        cfg = job()
        root = cfg["actor_rollout_ref"]
        for budget, sizes in [(1536, [1] * 4), (2500, [1] * 4), (3071, [1] * 4), (3072, [2, 2]), (6144, [4])]:
            root["actor"]["ppo_max_token_len_per_gpu"] = budget
            for role in ("rollout", "ref"):
                root[role]["log_prob_max_token_len_per_gpu"] = budget
            micro = run(cfg)["load"]["micro"]
            for role in ("actor", "old", "ref"):
                with self.subTest(role=role, budget=budget):
                    self.assertEqual(micro[role]["sequences_per_batch"], sizes)
                    self.assertEqual(micro[role]["count"], len(sizes))
                    self.assertEqual(micro[role]["max_tokens"], max(sizes) * 1536)
                    self.assertLessEqual(micro[role]["max_tokens"], budget)
        for role, key in (
            ("actor", "ppo_max_token_len_per_gpu"),
            ("rollout", "log_prob_max_token_len_per_gpu"),
            ("ref", "log_prob_max_token_len_per_gpu"),
        ):
            cfg = job()
            cfg["actor_rollout_ref"][role][key] = 1535
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, key):
                run(cfg)

    def test_uneven_microbatches_preserve_execution_order(self):
        cfg = job()
        root = cfg["actor_rollout_ref"]
        root["rollout"]["n"] = 5
        root["actor"]["ppo_max_token_len_per_gpu"] = 3072
        report = run(cfg)
        self.assertEqual(report["load"]["micro"]["actor"]["sequences_per_batch"], [1, 2, 2])
        self.assertEqual(report["micro_peaks"]["first"], run(job())["micro_peaks"]["first"])
        root["actor"]["ppo_max_token_len_per_gpu"] = 1536
        self.assertGreater(
            report["micro_peaks"]["accumulating"]["forward"]["bytes"],
            run(cfg)["micro_peaks"]["accumulating"]["forward"]["bytes"],
        )

    @unittest.skipUnless(os.getenv("TEST_K3_VERL") == "1", "requires the recipe's verl")
    def test_partitions_match_verl(self):
        from memory_estimator.adapters.verl_config import equal_length_batches, verl_microbatches

        for count in range(1, 9):
            for capacity in range(1, count + 1):
                for budget in (8 * capacity, 8 * capacity + 7):
                    with self.subTest(count=count, budget=budget):
                        profiles = verl_microbatches([8] * count, budget)
                        self.assertEqual(equal_length_batches(count, 8, budget), list(map(len, profiles)))
        self.assertEqual(verl_microbatches([1536] * 4, 2500), ((1536,),) * 4)
        self.assertEqual(verl_microbatches([8, 7, 6, 5], 15), ((8, 5), (7, 6)))

    def test_skip_stages(self):
        cfg = job()
        root = cfg["actor_rollout_ref"]
        root["actor"]["use_kl_loss"] = False
        cfg["algorithm"]["rollout_correction"] = dict(bypass_mode=True)
        root["rollout"].update(enable_rollout_routing_replay=False, enforce_eager=True)
        report = run(cfg)
        for name in ("capture", "steady_old", "first_ref"):
            self.assertNotIn(name, report["stages"])
        self.assertEqual(report["cache"]["r3_transit_bytes"], 0)
        self.assertNotIn("r3", report["stages"]["steady_backward"]["breakdown_bytes"])

    def test_rank_and_overrides(self):
        cfg = job()
        a, b = run(cfg), run(cfg, rank=895)
        self.assertEqual(b["scope"], "selected rank")
        self.assertEqual(a["stages"]["init"]["base"], b["stages"]["init"]["base"])
        self.assertGreater(a["state_bytes"]["adam"], b["state_bytes"]["adam"])
        model = cfg["actor_rollout_ref"]["model"]
        model.update(
            hf_config_path=model["path"],
            override_config={"model_config": {"text_config": {"num_experts_per_token": 8}}},
        )
        cfg["actor_rollout_ref"]["rollout"]["engine_kwargs"]["vllm"]["hf_overrides"] = model["override_config"][
            "model_config"
        ]
        self.assertEqual(2 * run(cfg)["cache"]["r3_transit_bytes"], a["cache"]["r3_transit_bytes"])

    def test_multiple_updates_and_workspace(self):
        cfg = job()
        cfg["actor_rollout_ref"]["actor"]["ppo_mini_batch_size"] = 224
        result = run(cfg, blocks=225, forward_workspace_gib=1.5)
        stages = result["stages"]
        self.assertEqual(result["load"]["updates"], 4)
        self.assertNotIn("adam", stages["first_generate"]["breakdown_bytes"])
        self.assertIn("adam", stages["first_backward"]["breakdown_bytes"])
        self.assertEqual(
            stages["steady_generate"]["base"] - stages["steady_wake"]["base"],
            1.5 + result["cache"]["r3_snapshot_bytes"] / GIB,
        )
        self.assertNotIn("forward_workspace", stages["profile"]["breakdown_bytes"])

    def test_vision_and_reduced_experts(self):
        cfg = job(True)
        root = cfg["actor_rollout_ref"]
        root["model"]["override_config"] = {
            "text_config": dict(num_hidden_layers=12, num_experts=16, num_experts_per_token=8)
        }
        with self.assertRaisesRegex(ValueError, "training and rollout"):
            run(cfg)
        root["rollout"]["engine_kwargs"]["vllm"].update(
            mm_encoder_tp_mode="data", hf_overrides=root["model"]["override_config"]
        )
        result = run(cfg)
        self.assertEqual(result["cache"]["weight_bytes"]["vision"], result["state_bytes"]["full_vision_parameter"])
        self.assertEqual(result["cache"]["mla_layers"], 3)
        self.assertGreater(result["state_bytes"]["vision_parameter"], 0)

    def test_resolved_api(self):
        from memory_estimator.estimator import estimate_from_config as estimate
        from memory_estimator.utils.report import Report

        self.assertIs(estimate, estimate_from_config)
        self.assertIsInstance(estimate(job(True), hbm_gib=64), Report)

    def test_unknown_model(self):
        cfg = job(True)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps({"model_type": "unknown"}))
            cfg["actor_rollout_ref"]["model"]["hf_config_path"] = tmp
            with self.assertRaisesRegex(ValueError, "unsupported model_type=unknown"):
                run(cfg)

    def test_model_dispatch_rejects_unsupported_override(self):
        cfg = job(True)
        cfg["actor_rollout_ref"]["model"]["override_config"] = {"model_type": "unknown"}
        with self.assertRaisesRegex(ValueError, "model_type override"):
            run(cfg)

    def test_invalid_inputs(self):
        for path, value in [
            ("actor.ppo_mini_batch_size", 16),
            ("actor.fsdp_config.turbo_config.memory.recompute", False),
            ("actor.fsdp_config.turbo_config.distributed.ep_plan.efsdp_shard_placements", []),
            ("actor.fsdp_config.turbo_config.distributed.ulysses_parallel_size", 2),
            ("actor.fsdp_config.optimizer_offload", True),
            ("rollout.expert_parallel_size", 16),
            ("rollout.dtype", "fp16"),
            ("rollout.max_model_len", 1000),
            ("ref.log_prob_max_token_len_per_gpu", 1),
            ("ref.fsdp_config.turbo_config.model.attn_implementation", "invalid"),
            ("actor.use_fused_kernels", True),
            ("hybrid_engine", False),
        ]:
            cfg = job()
            target = cfg["actor_rollout_ref"]
            *parents, key = path.split(".")
            for parent in parents:
                target = target[parent]
            target[key] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                run(cfg)
        for kw in ({"rank": 896}, {"profile_extra_gib": float("nan")}, {"extras": {"typo": 1}}, {"blocks": 0}):
            with self.assertRaises(ValueError):
                run(job(), **kw)

    @unittest.skipUnless(os.getenv("TEST_K3_VERL") == "1", "requires K3 patched verl")
    def test_hydra_parity(self):
        import yaml

        command = ["bash", str(EXAMPLE / "estimate.sh"), "four", "data.max_response_length=1024"]
        env = dict(os.environ, SHOW_JOB="1")
        raw = subprocess.check_output(command, env=env, cwd=ROOT, text=True)
        expected = run(yaml.safe_load(raw))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            subprocess.check_call(
                [*command, f"+estimator.output={path}", f"hydra.run.dir={tmp}"],
                env=dict(env, SHOW_JOB="0"),
                cwd=ROOT,
                stdout=subprocess.DEVNULL,
            )
            actual = json.loads(path.read_text())
            self.assertEqual(actual["sources"]["shards"], "DTensor.Shard")
            self.assertEqual(actual["sources"]["optimizer"], "verl.build_optimizer")
            self.assertEqual(actual["load"]["batch_source"], "verl.prepare_micro_batches")
            # The two paths should agree on every numeric result and stage.
            for report in (actual, expected):
                report.pop("sources")
                report["cache"].pop("planner_source")
                report["load"].pop("batch_source")
            self.assertEqual(actual, expected)
