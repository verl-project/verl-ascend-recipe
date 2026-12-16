#!/usr/bin/env bash
# GRPO | DeepSeek-V4-Flash-Vision | Megatron training | vLLM Model Runner V1/V2 Eager/Graph | Ascend A3 NPU
# Four nodes, 16 NPUs per node; actor TP1/PP4/EP16, rollout TP8/DP8/EP64.
# Apply dependency patches from patch/manifest_A3.json and prepare CANN on all four nodes.
# Start Ray first; use the same absolute source/model/data paths on every node.

set -euo pipefail

WORKSPACE="${DSV4_WORKSPACE:-/workspace/dsv4-vision}"
MODEL_PATH="${MODEL_PATH:-/models/DeepSeek-V4-Flash-Vision-Exp-bf16}"
DATA_DIR="${DATA_DIR:-/datasets/countbenchqa}"
RECIPE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export DSV4_PROCESSOR_DIR="${DSV4_PROCESSOR_DIR:-$MODEL_PATH}"
export PYTHONPATH="$WORKSPACE/verl:$WORKSPACE/mindspeed-bridge:$WORKSPACE/megatron-lm:$WORKSPACE/megatron-bridge/src:$WORKSPACE/transformer-engine-npu:$WORKSPACE/vllm:$WORKSPACE/vllm-ascend:$WORKSPACE/transfer-queue${PYTHONPATH:+:$PYTHONPATH}"
export DSV4_VISION_RL=1

export OMP_NUM_THREADS=1 PYTHONHASHSEED=0
export VERL_USE_MEGATRON_ADAPTOR=enabled MINDSPEED_BRIDGE_AUTOREG_MODE=on
export VLLM_USE_V2_MODEL_RUNNER="${VLLM_USE_V2_MODEL_RUNNER:-0}"
case "$VLLM_USE_V2_MODEL_RUNNER" in
    0|1) ;;
    *) printf 'VLLM_USE_V2_MODEL_RUNNER must be 0 or 1\n' >&2; exit 2 ;;
esac
export TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT=600 TQ_NUM_THREADS=8

# Select the execution mode before engine creation; do not toggle a live engine.
ROLLOUT_ENFORCE_EAGER="${ROLLOUT_ENFORCE_EAGER:-False}"
case "$ROLLOUT_ENFORCE_EAGER" in
    True|False) ;;
    *) printf 'ROLLOUT_ENFORCE_EAGER must be True or False\n' >&2; exit 2 ;;
esac

# Follow the per-DP limit, including Hydra overrides passed at the end of the command.
max_num_seqs="${ROLLOUT_MAX_NUM_SEQS:-16}"
for arg in "$@"; do
    if [[ ${arg#++} == actor_rollout_ref.rollout.max_num_seqs=* ]]; then
        max_num_seqs="${arg#*=}"
    fi
done
if [[ ! $max_num_seqs =~ ^[1-9][0-9]*$ ]]; then
    printf 'max_num_seqs must be a positive integer\n' >&2
    exit 2
fi

# Capture powers of two below the limit and the exact limit itself.
capture_sizes=""
for ((size = 2; size > 0 && size < max_num_seqs; size *= 2)); do
    capture_sizes+="$size,"
done
capture_sizes+="${max_num_seqs}"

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
    actor_rollout_ref.model.use_remove_padding=True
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
    +actor_rollout_ref.actor.optim.override_optimizer_config.pin_cpu_params=False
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
    actor_rollout_ref.rollout.max_num_seqs="$max_num_seqs"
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
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[$capture_sizes]"
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.max_cudagraph_capture_size="$max_num_seqs"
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

# Preserve string values when Hydra parses the Ray worker environment.
RAY_ENV=(
    "PYTHONPATH=\"${PYTHONPATH:-}\""
    "DSV4_PERF_DIR=\"${DSV4_PERF_DIR}\""
    'OMP_NUM_THREADS="1"'
    VERL_USE_MEGATRON_ADAPTOR=enabled
    'MINDSPEED_BRIDGE_AUTOREG_MODE="on"'
    "DSV4_PROCESSOR_DIR=\"${DSV4_PROCESSOR_DIR}\""
    "VLLM_USE_V2_MODEL_RUNNER=\"${VLLM_USE_V2_MODEL_RUNNER}\""
    'DSV4_VISION_RL="1"'
    'VLLM_USE_V1="1"'
    'VLLM_RANDOMIZE_DP_DUMMY_INPUTS="1"'
    'VERL_FAIL_ON_NONFINITE_GRAD="1"'
    'VLLM_ASCEND_ENABLE_FLASHCOMM="1"'
    'VLLM_ASCEND_ENABLE_NZ="0"'
    'VLLM_DISABLE_COMPILE_CACHE="1"'
    'PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"'
    'TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT="600"'
    'TQ_NUM_THREADS="8"'
    'HCCL_CONNECT_TIMEOUT="7200"'
    'HCCL_EXEC_TIMEOUT="17340"'
)
RAY=(++ray_kwargs.ray_init.address=auto)
for setting in "${RAY_ENV[@]}"; do
    RAY+=("++ray_kwargs.ray_init.runtime_env.env_vars.$setting")
done

PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    model_engine=megatron \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    reward.custom_reward_function.path="$RECIPE_DIR/countbenchqa_reward_A3.py" \
    reward.custom_reward_function.name=compute_score \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${REF[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    transfer_queue.backend.SimpleStorage.num_data_storage_units=2 \
    "${RAY[@]}" \
    "$@" 2>&1 | tee "$DSV4_PERF_DIR/trainer.log"
