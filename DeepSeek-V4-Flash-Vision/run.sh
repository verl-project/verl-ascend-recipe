#!/usr/bin/env bash
# GRPO | DeepSeek-V4-Flash-Vision | Megatron training | vLLM V1 Eager/Graph | Ascend NPU
# Four nodes, 16 NPUs per node; actor TP1/PP4/EP16, rollout TP8/DP8/EP64.
# Apply patch/deepseek-v4-vision.patch and prepare CANN/dependencies on all four nodes.
# Start Ray first; use the same absolute source/model/data paths on every node.

set -euo pipefail

WORKSPACE="${DSV4_WORKSPACE:-/workspace/dsv4-vision}"
MODEL_PATH="${MODEL_PATH:-/models/DeepSeek-V4-Flash-Vision-Exp-bf16}"
DATA_DIR="${DATA_DIR:-/datasets/countbenchqa}"
export DSV4_PROCESSOR_DIR="${DSV4_PROCESSOR_DIR:-$WORKSPACE/processor}"
export PYTHONPATH="$WORKSPACE/bootstrap:$WORKSPACE/verl:$WORKSPACE/mindspeed-bridge:$WORKSPACE/megatron-lm:$WORKSPACE/megatron-bridge:$WORKSPACE/transformer-engine-npu:$WORKSPACE/vllm:$WORKSPACE/vllm-ascend:$WORKSPACE/transfer-queue${PYTHONPATH:+:$PYTHONPATH}"

export OMP_NUM_THREADS=1 PYTHONHASHSEED=0
export VERL_USE_MEGATRON_ADAPTOR=enabled MINDSPEED_BRIDGE_AUTOREG_MODE=on
export VLLM_USE_V2_MODEL_RUNNER=0
export DSV4_TND_TRAIN_OPP=0
export TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT=600 TQ_NUM_THREADS=8

# Select the execution mode before engine creation; do not toggle a live engine.
ROLLOUT_ENFORCE_EAGER="${ROLLOUT_ENFORCE_EAGER:-False}"
case "$ROLLOUT_ENFORCE_EAGER" in
    True|False) ;;
    *) printf 'ROLLOUT_ENFORCE_EAGER must be True or False\n' >&2; exit 2 ;;
esac

# Replace /logs with your writable log mount. Use a fresh directory for each run.
export DSV4_PERF_DIR="${DSV4_PERF_DIR:-/logs/deepseek-v4-vision/$(date +%Y%m%d-%H%M%S)-$$}"
mkdir -p -- "$DSV4_PERF_DIR"
export DSV4_PERF_DIR="$(cd -- "$DSV4_PERF_DIR" && pwd -P)"
cd -- "$WORKSPACE/verl"

DATA=(
    data.train_files="$DATA_DIR/train.parquet"
    data.val_files="$DATA_DIR/val.parquet"
    data.train_batch_size=64
    data.max_prompt_length=1024
    data.max_response_length=1024
    data.filter_overlong_prompts=False
    data.shuffle=False
    data.trust_remote_code=True
)

MODEL=(
    actor_rollout_ref.model.path="$MODEL_PATH"
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.use_remove_padding=False
    actor_rollout_ref.model.use_fused_kernels=False
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.optim.use_precision_aware_optimizer=True
    actor_rollout_ref.actor.optim.main_grads_dtype=bf16
    actor_rollout_ref.actor.optim.exp_avg_dtype=bf16
    actor_rollout_ref.actor.optim.exp_avg_sq_dtype=bf16

    +actor_rollout_ref.actor.megatron.override_transformer_config.apply_rope_fusion=False
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_csa_smla=False
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_rope=False
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_swiglu=False
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_mhc=False
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_split_mhc_pre=False
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_fb_overlap=False
    +actor_rollout_ref.actor.megatron.override_transformer_config.apply_dsa_kernel_fusion=False
    +actor_rollout_ref.actor.megatron.override_transformer_config.dsa_indexer_loss_coeff=0.0
    +actor_rollout_ref.actor.megatron.override_transformer_config.dsa_indexer_use_sparse_loss=False
    +actor_rollout_ref.actor.megatron.override_transformer_config.csa_dense_mode=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.enable_mhc_connections=True
    ++actor_rollout_ref.actor.megatron.override_transformer_config.context_parallel_algo=megatron_cp_algo

    actor_rollout_ref.actor.megatron.use_remove_padding=True

    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_cpu_offload=True
    +actor_rollout_ref.actor.optim.override_optimizer_config.pin_cpu_grads=False
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_offload_fraction=1.0
    +actor_rollout_ref.actor.optim.override_optimizer_config.store_param_remainders=True
    actor_rollout_ref.actor.ppo_mini_batch_size=64
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=2048
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
    actor_rollout_ref.actor.megatron.use_mbridge=True
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=1
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=4
    actor_rollout_ref.actor.megatron.context_parallel_size=1
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=16
    actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=1
    actor_rollout_ref.actor.megatron.sequence_parallel=False
    actor_rollout_ref.actor.megatron.param_offload=True
    actor_rollout_ref.actor.megatron.optimizer_offload=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.seq_length=4096

    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full
    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform
    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1
)

REF=(
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=2048
    actor_rollout_ref.ref.use_torch_compile=False
    actor_rollout_ref.ref.megatron.use_remove_padding=False
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.tensor_model_parallel_size=8
    actor_rollout_ref.rollout.data_parallel_size=8
    actor_rollout_ref.rollout.expert_parallel_size=64
    actor_rollout_ref.rollout.n=8
    actor_rollout_ref.rollout.ignore_eos=False
    actor_rollout_ref.rollout.disable_log_stats=False
    actor_rollout_ref.rollout.gpu_memory_utilization=0.75
    actor_rollout_ref.rollout.max_model_len=4096
    actor_rollout_ref.rollout.max_num_seqs=16
    actor_rollout_ref.rollout.max_num_batched_tokens=4096
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.enable_prefix_caching=False
    actor_rollout_ref.rollout.enforce_eager="$ROLLOUT_ENFORCE_EAGER"
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.load_format=safetensors
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_encoder_tp_mode=data
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.mode=0
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[2,4,8,16]'
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.max_cudagraph_capture_size=16
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.enabled=True
    +actor_rollout_ref.rollout.engine_kwargs.vllm.tokenizer_mode=deepseek_v4
)

TRAINER=(
    trainer.logger='["console"]'
    trainer.project_name="verl_deepseek_v4"
    trainer.experiment_name=deepseek-v4-flash-vision-megatron
    trainer.nnodes=4
    trainer.n_gpus_per_node=16
    trainer.balance_batch=False
    trainer.val_before_train=False
    trainer.resume_mode=disable
    trainer.save_freq=-1
    trainer.test_freq=-1
    trainer.total_epochs=1000
    trainer.total_training_steps=3
    trainer.device='npu'
    trainer.v1.sampler.sync_refill_failed_groups=True
)

TRANSFER_QUEUE=(
    transfer_queue.backend.SimpleStorage.num_data_storage_units=2
)

# Forward model-specific settings explicitly to the Ray workers.
RAY=(
    ++ray_kwargs.ray_init.address=auto
    "++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=\"${PYTHONPATH:-}\""
    "++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_PERF_DIR=\"${DSV4_PERF_DIR}\""
    '++ray_kwargs.ray_init.runtime_env.env_vars.OMP_NUM_THREADS="1"'
    ++ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_MEGATRON_ADAPTOR=enabled
    '++ray_kwargs.ray_init.runtime_env.env_vars.MINDSPEED_BRIDGE_AUTOREG_MODE="on"'
    "++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_PROCESSOR_DIR=\"${DSV4_PROCESSOR_DIR}\""
    '++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_V2_MODEL_RUNNER="0"'
    '++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_TND_TRAIN_OPP="0"'
    '++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_V1="1"'
    '++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_DENSE_IMAGE_WINDOW="1"'
    ++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_ASCEND_V2_RATIO4=all
    '++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_FORCE_MOE_ALLTOALL="0"'
    '++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_XFER_SENDER_EXPERT_FILTER="1"'
    '++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_RANDOMIZE_DP_DUMMY_INPUTS="1"'
    '++ray_kwargs.ray_init.runtime_env.env_vars.VERL_FAIL_ON_NONFINITE_GRAD="1"'
    '++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_ASCEND_ENABLE_FLASHCOMM="1"'
    '++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_ASCEND_ENABLE_NZ="0"'
    '++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_DISABLE_COMPILE_CACHE="1"'
    '++ray_kwargs.ray_init.runtime_env.env_vars.PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"'
    '++ray_kwargs.ray_init.runtime_env.env_vars.TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT="600"'
    '++ray_kwargs.ray_init.runtime_env.env_vars.TQ_NUM_THREADS="8"'
    '++ray_kwargs.ray_init.runtime_env.env_vars.HCCL_CONNECT_TIMEOUT="7200"'
    '++ray_kwargs.ray_init.runtime_env.env_vars.HCCL_EXEC_TIMEOUT="17340"'
)

PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    model_engine=megatron \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    reward.custom_reward_function.path="$WORKSPACE/verl/countbenchqa_reward.py" \
    reward.custom_reward_function.name=compute_score \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${REF[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "${TRANSFER_QUEUE[@]}" \
    "${RAY[@]}" \
    "$@"
