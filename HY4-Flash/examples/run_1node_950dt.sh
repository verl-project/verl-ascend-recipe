#!/usr/bin/env bash
set -euo pipefail
model=$(realpath "${MODEL_PATH:-/model}")
dataset=$(realpath "${DATASET_DIR:-/data}")
output=${OUTPUT_DIR:-/output}
for file in "$model/config.json" "$dataset/train.parquet" "$dataset/validation.parquet"; do
    [[ -r "$file" ]] || { echo "Missing input: $file" >&2; exit 1; }
done
mkdir -p "$output"
run=$(mktemp -d "$(realpath "$output")/grpo-XXXXXXXX")
cd "$run"
export HY4_GRPO_UNFROZEN=1 HYDRA_FULL_ERROR=1
export PYTHONPATH="${HY4_RUNTIME:-/opt/hy4/python}${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export HCCL_BUFFSIZE=512 HCCL_CONNECT_TIMEOUT=180 HCCL_EXEC_TIMEOUT=900 HCCL_OP_EXPANSION_MODE=AIV
unset PYTORCH_NPU_ALLOC_CONF
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export RAY_TMPDIR="$(mktemp -d /dev/shm/hy4-ray-XXXXXXXX)"
ulimit -Sn 8192 2>/dev/null || true
export RAY_enable_worker_prestart=0 RAY_prestart_worker_first_driver=0
echo "GRPO artifacts: $run"
echo "Ray runtime: $RAY_TMPDIR"
python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
  data.train_files="$dataset/train.parquet" \
  data.val_files="$dataset/validation.parquet" \
  data.train_max_samples=-1 data.val_max_samples=-1 \
  data.seed=42 data.train_batch_size=2 data.max_prompt_length=2048 data.max_response_length=256 \
  data.filter_overlong_prompts=True data.truncation=error data.image_key=images \
  +data.apply_chat_template_kwargs.reasoning_effort=no_think \
  actor_rollout_ref.model.path="$model" actor_rollout_ref.model.use_shm=False \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.use_remove_padding=False actor_rollout_ref.model.use_fused_kernels=False \
  actor_rollout_ref.actor.strategy=fsdp_turbo actor_rollout_ref.actor.fsdp_config.strategy=fsdp_turbo \
  actor_rollout_ref.actor.fsdp_config.fsdp_size=8 actor_rollout_ref.actor.fsdp_config.offload_policy=True actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.optim.lr=0.02 actor_rollout_ref.actor.optim.optimizer=SGD actor_rollout_ref.actor.optim.weight_decay=0.0 \
  actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fully_shard_parallel_size=8 \
  actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.expert_parallel_size=8 \
  actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.fsdp_implementation=custom \
  actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_forward_prefetch=0 \
  +actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.pin_memory=False \
  actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_backward_prefetch=0 \
  +actor_rollout_ref.actor.fsdp_config.turbo_config.hy4_kwargs.freeze_vision=False \
  +actor_rollout_ref.actor.fsdp_config.turbo_config.hy4_kwargs.freeze_engram=False \
  +actor_rollout_ref.actor.fsdp_config.turbo_config.hy4_kwargs.train_host_engram=True \
  +actor_rollout_ref.actor.fsdp_config.turbo_config.hy4_kwargs.freeze_routed_experts=False \
  +actor_rollout_ref.actor.fsdp_config.turbo_config.hy4_kwargs.skip_frozen_on_resync=True \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.tensor_model_parallel_size=8 actor_rollout_ref.rollout.n=4 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_device_do_normalize=False actor_rollout_ref.rollout.calculate_log_probs=True actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.load_format=auto actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.max_model_len=2304 actor_rollout_ref.rollout.max_num_batched_tokens=4096 \
  actor_rollout_ref.rollout.max_num_seqs=8 actor_rollout_ref.rollout.logprobs_mode=raw_logprobs \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=False \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.65 \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.skip_mm_profiling=True \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory_bytes=2147483648 \
  "actor_rollout_ref.rollout.cudagraph_capture_sizes=[1,2,4,8]" \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.block_size=128 \
  actor_rollout_ref.rollout.enable_prefix_caching=False \
  actor_rollout_ref.rollout.expert_parallel_size=8 \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.enabled=True \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0 \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.enable_mlapo=False \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.enable_fused_mc2=0 \
  'trainer.logger=["console"]' trainer.project_name=hy4_flash_full trainer.experiment_name=geometry3k_full_unfrozen_3step \
  trainer.nnodes=1 trainer.n_gpus_per_node=8 trainer.total_training_steps=3 \
  +ray_kwargs.ray_init.address=local +ray_kwargs.ray_init.include_dashboard=False ray_kwargs.ray_init.num_cpus=64 +ray_kwargs.ray_init.object_store_memory=2147483648 \
  trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq=-1 trainer.resume_mode=disable \
  trainer.default_local_dir="$run/checkpoints" trainer.rollout_data_dir="$run/rollouts" \
  "$@" 2>&1 | tee "$run/verl.log"
