"""Check source anchors without importing a training checkout."""

import ast
from pathlib import Path


TRAINER = "verl/trainer/ppo/v1/trainer_base.py"
WORKER = "verl/workers/engine_workers.py"
FSDP = "verl/workers/engine/fsdp/transformer_impl.py"
ANCHORS = {
    "entry": [("verl/trainer/main_ppo.py", "TaskRunnerV1.run"), (TRAINER, "PPOTrainer.fit")],
    "model_init": [(WORKER, "TrainingWorker.reset"), (FSDP, "FSDPEngine.initialize")],
    "model_load": [(TRAINER, "PPOTrainer._load_checkpoint"), (FSDP, "FSDPEngine._build_module")],
    "rollout": [
        (
            (
                "verl/trainer/ppo/v1/streaming_dataloader.py",
                (TRAINER, "PPOTrainer._submit_batch_to_rollout"),
            ),
            "StreamingDataloader._submit_batch_to_rollout",
        ),
        (TRAINER, "PPOTrainer._step_once"),
    ],
    "old_log_prob": [(TRAINER, "PPOTrainer._compute_old_log_prob"), (WORKER, "ActorRolloutRefWorker.compute_log_prob")],
    "ref_log_prob": [
        (TRAINER, "PPOTrainer._compute_ref_log_prob"),
        (WORKER, "ActorRolloutRefWorker.compute_ref_log_prob"),
    ],
    "reward_score": [(TRAINER, "PPOTrainer._compute_reward_colocate")],
    "advantage": [(TRAINER, "PPOTrainer._compute_advantage")],
    "actor_update": [(TRAINER, "PPOTrainer._update_actor"), (WORKER, "ActorRolloutRefWorker.update_actor")],
    "critic_value": [(TRAINER, "PPOTrainer._compute_values"), (WORKER, "TrainingWorker.infer_batch")],
    "critic_update": [(TRAINER, "PPOTrainer._update_critic"), (WORKER, "TrainingWorker.train_mini_batch")],
    "training_kernel": [(FSDP, "FSDPEngine.forward_backward_batch"), (FSDP, "FSDPEngine.optimizer_step")],
    "weight_sync": [(WORKER, "ActorRolloutRefWorker.update_weights"), (FSDP, "FSDPEngine.get_per_tensor_param")],
    "checkpoint": [(TRAINER, "PPOTrainer._save_checkpoint")],
    "validation_rollout": [(TRAINER, "PPOTrainer._validate")],
    "fsdp": [(FSDP, "FSDPEngine._build_fsdp_module")],
    "batching": [
        (("verl/utils/tensor/seqlen_balancing.py", "verl/utils/seqlen_balancing.py"), "rearrange_micro_batches")
    ],
    "protocol": [("verl/protocol.py", "DataProto")],
    "resources": [
        ("verl/single_controller/ray/base.py", "ResourcePoolManager"),
        ("verl/single_controller/ray/base.py", "RayWorkerGroup"),
    ],
    "vllm": [
        (
            (
                "verl/workers/rollout/vllm/vllm_async_server.py",
                "verl/workers/rollout/vllm_rollout/vllm_async_server.py",
            ),
            "vLLMHttpServer.generate",
        )
    ],
    "sglang": [
        (
            (
                "verl/workers/rollout/sglang/async_sglang_server.py",
                "verl/workers/rollout/sglang_rollout/async_sglang_server.py",
            ),
            "SGLangHttpServer.generate",
        )
    ],
}


TURBO_ANCHORS = {
    "custom_fsdp": [
        ("fsdp_turbo/distributed/fine_grained_fully_shard/param_group.py", "FSDPParamGroup.unshard"),
        ("fsdp_turbo/distributed/fine_grained_fully_shard/param_group.py", "FSDPParamGroup.wait_for_unshard"),
        ("fsdp_turbo/distributed/fine_grained_fully_shard/param_group.py", "FSDPParamGroup.post_backward"),
    ],
    "efsdp": [("fsdp_turbo/distributed/expert_parallel/expert_fully_shard_parallel.py", "expert_fully_shard_modules")],
    "ep": [("fsdp_turbo/distributed/expert_parallel/dispatcher_chunkmoe.py", "chunkmoe_experts_forward_fn")],
    "cp": [
        ("fsdp_turbo/distributed/context_parallel/communication.py", "kv_all_gather_forward_reduce_scatter_backward")
    ],
    "dsa": [("fsdp_turbo/models/glm5_next/context_parallel.py", "get_kv_allgather_dsa_forward")],
    "deepseek_v4": [("fsdp_turbo/models/deepseek/deepseek_v4/context_parallel.py", "deepseek_v4_cp_attention_forward")],
}


def scan_source(root, anchors_by_stage=ANCHORS):
    root = Path(root)
    parsed = {}

    def find_symbol(source_file, symbol):
        if source_file not in parsed:
            try:
                parsed[source_file] = ast.parse((root / source_file).read_text(encoding="utf-8-sig"))
            except (OSError, SyntaxError):
                parsed[source_file] = None
        node = parsed[source_file]
        for part in symbol.split("."):
            node = next((child for child in getattr(node, "body", ()) if getattr(child, "name", None) == part), None)
        return node

    report = {}
    for stage, anchors in anchors_by_stage.items():
        rows = []
        for source_files, symbol in anchors:
            choices = (source_files,) if isinstance(source_files, str) else source_files
            source_file = choices[0]
            node = None
            for candidate in choices:
                candidate_file, candidate_symbol = (candidate, symbol) if isinstance(candidate, str) else candidate
                node = find_symbol(candidate_file, candidate_symbol)
                if node is not None:
                    source_file, symbol = candidate_file, candidate_symbol
                    break
            cls, _, fn = symbol.rpartition(".")
            rows.append(
                {
                    "source_file": source_file,
                    "source_class": cls or None,
                    "source_function": fn,
                    "line": getattr(node, "lineno", None),
                    "confidence": "SYMBOL_PRESENT" if node else "UNVERIFIED",
                }
            )
        report[stage] = rows
    return report
