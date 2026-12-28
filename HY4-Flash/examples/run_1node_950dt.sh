#!/usr/bin/env bash
set -euo pipefail
model=$(realpath "${MODEL_PATH:-/model}")
dataset=$(realpath "${DATASET_DIR:-/data}")
output=${OUTPUT_DIR:-/output}
steps=${TOTAL_STEPS:-60}
save=${SAVE_FREQ:-$steps}
[[ $steps =~ ^[1-9][0-9]*$ && $save =~ ^(-1|[1-9][0-9]*)$ ]] || exit 2
[[ -s "$model/config.json" && -s "$dataset/train.parquet" ]] || {
  echo 'Set MODEL_PATH and DATASET_DIR to the model and prepared DAPO directories.' >&2
  exit 2
}
resume=(trainer.resume_mode=disable)
if [[ -n "${RESUME_FROM:-}" ]]; then
  checkpoint=$(realpath "$RESUME_FROM")
  [[ ${checkpoint##*/} =~ ^global_step_([1-9][0-9]*)$ ]] || exit 2
  step=${BASH_REMATCH[1]}
  [[ $step -lt $steps && -s "$checkpoint/data.pt" && -s "$checkpoint/LOCAL_READY" ]] || exit 2
  [[ $(<"$checkpoint/LOCAL_READY") == "$step" ]] || exit 2
  for rank in {0..7}; do
    [[ -s "$checkpoint/actor/hy4_rank_$rank.pt" ]] || { echo "Missing rank $rank" >&2; exit 2; }
  done
  resume=(trainer.resume_mode=resume_path "trainer.resume_from_path=$checkpoint")
fi
mkdir -p "$output"
run=$(mktemp -d "$(realpath "$output")/grpo-XXXXXXXX")
export PYTHONPATH="${HY4_RUNTIME:?Set HY4_RUNTIME to the prepared runtime}${PYTHONPATH:+:$PYTHONPATH}"
export HY4_GRPO_UNFROZEN=1 HY4_GRPO_CPU_WEIGHT_SYNC=1 HY4_SHARD_SAVE=1
export HY4_RANK_LOCAL=${HY4_RANK_LOCAL:-1} HY4_COPY_LOCAL=${HY4_RANK_LOCAL:-1}
export HY4_COPY_THREADS=16 HY4_SGD_THREADS=16 HY4_PIPELINE=1 HY4_SHM_GATHER=1 HY4_VERIFY_SHM=1
export HY4_LOCAL_EP_SYNC=1 HY4_FUSE_EP_PACK=1 HY4_EP_H2D_TRANSPOSE=1
export HYDRA_FULL_ERROR=1 PYTHONFAULTHANDLER=1
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export ASCEND_RT_VISIBLE_DEVICES=${HY4_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export HCCL_BUFFSIZE=1024 HCCL_CONNECT_TIMEOUT=180 HCCL_EXEC_TIMEOUT=900 HCCL_OP_EXPANSION_MODE=AIV
unset PYTORCH_NPU_ALLOC_CONF
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export RAY_TMPDIR="$(mktemp -d /dev/shm/hy4-ray-XXXXXXXX)"
ulimit -Sn 8192 2>/dev/null || true
export RAY_enable_worker_prestart=0 RAY_prestart_worker_first_driver=0
echo "GRPO artifacts: $run"
echo "Ray runtime: $RAY_TMPDIR"

if [[ -n "${RAY_HEAD:-}" ]]; then
  export HCCL_IF_IP="$RAY_HEAD" VLLM_HOST_IP="$RAY_HEAD"
  set -- "+ray_kwargs.ray_init._node_ip_address=$RAY_HEAD" "$@"
fi
python3 -B -c 'import mindspeed.megatron_adaptor'
python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
  data.train_files="$dataset/train.parquet" \
  data.val_files="$dataset/train.parquet" \
  data.train_max_samples=-1 data.val_max_samples=128 data.val_batch_size=32 \
  data.seed=42 data.train_batch_size=32 data.max_prompt_length=1024 data.max_response_length=4096 \
  data.filter_overlong_prompts=False data.truncation=error data.image_key=images \
  +data.apply_chat_template_kwargs.reasoning_effort=no_think \
  actor_rollout_ref.model.path="$model" actor_rollout_ref.model.use_shm=False \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.use_remove_padding=False actor_rollout_ref.model.use_fused_kernels=False \
  actor_rollout_ref.actor.strategy=fsdp_turbo actor_rollout_ref.actor.fsdp_config.strategy=fsdp_turbo \
  actor_rollout_ref.actor.fsdp_config.offload_policy=True actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.ppo_mini_batch_size=32 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.optim.lr=0.02 actor_rollout_ref.actor.optim.optimizer=SGD actor_rollout_ref.actor.optim.weight_decay=0.0 \
  actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fully_shard_parallel_size=8 \
  actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.expert_parallel_size=8 \
  actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.fsdp_implementation=custom \
  actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_forward_prefetch=1 \
  +actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.pin_memory=False \
  actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_backward_prefetch=1 \
  +actor_rollout_ref.actor.fsdp_config.turbo_config.hy4_kwargs.freeze_vision=False \
  +actor_rollout_ref.actor.fsdp_config.turbo_config.hy4_kwargs.freeze_engram=False \
  +actor_rollout_ref.actor.fsdp_config.turbo_config.hy4_kwargs.train_host_engram=True +actor_rollout_ref.actor.fsdp_config.turbo_config.hy4_kwargs.rollout_text_only=True \
  +actor_rollout_ref.actor.fsdp_config.turbo_config.hy4_kwargs.freeze_routed_experts=False \
  +actor_rollout_ref.actor.fsdp_config.turbo_config.hy4_kwargs.skip_frozen_on_resync=True \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.tensor_model_parallel_size=8 actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_device_do_normalize=False actor_rollout_ref.rollout.calculate_log_probs=True actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.load_format=auto actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.max_model_len=5120 actor_rollout_ref.rollout.max_num_batched_tokens=3584 \
  actor_rollout_ref.rollout.max_num_seqs=256 actor_rollout_ref.rollout.logprobs_mode=raw_logprobs \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=False \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config.method=dfly \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config.num_speculative_tokens=11 \
  '+actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config.num_speculative_tokens_per_batch_size=[[1,64,11],[65,192,7],[193,256,4]]' \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config.enforce_eager=True \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config.draft_sample_method=greedy \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config.rejection_sample_method=standard \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.hy4flash_precise_decode=False \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.65 \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.skip_mm_profiling=True \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.language_model_only=True \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory_bytes=21474836480 \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.block_size=128 \
  actor_rollout_ref.rollout.enable_prefix_caching=False \
  actor_rollout_ref.rollout.expert_parallel_size=8 actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=896 \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.enabled=True \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0 \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.enable_mlapo=False \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.enable_fused_mc2=0 \
  'trainer.logger=["console"]' trainer.project_name=hy4_flash_full trainer.experiment_name=dapo_grpo \
  trainer.nnodes=1 trainer.n_gpus_per_node=8 trainer.total_training_steps="$steps" \
  +ray_kwargs.ray_init.address=local +ray_kwargs.ray_init.include_dashboard=False ray_kwargs.ray_init.num_cpus=64 +ray_kwargs.ray_init.object_store_memory=2147483648 \
  trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq="$save" "${resume[@]}" trainer.del_local_ckpt_after_load=False \
  trainer.default_local_dir="$run/checkpoints" trainer.rollout_data_dir="$run/rollouts" \
  "$@" 2>&1 | tee "$run/verl.log"
