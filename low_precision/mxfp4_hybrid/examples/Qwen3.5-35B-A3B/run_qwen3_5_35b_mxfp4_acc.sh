#!/usr/bin/env bash
# Qwen3.5-35B-A3B 20K RL — Accuracy-First Recipe (H2: 62.0% 4-bit)
#   - gate_up_proj : W4A4 (MXFP4) + RHT-32 + CX (scale_alg=2)
#   - down_proj    : MXFP8 (sensitive layers L1,2,5,6 in BF16 via mxfp4_layer_diag)
#   - dgrad/wgrad  : MXFP8 (no RHT)
#   - Rollout      : DP=8 / TP=1 / EP=1 (22.5 GiB weights vs BF16 64.6 GiB), ACLGraph FULL_DECODE_ONLY
#   - Verified on 8x Ascend 950DT (96 GB HBM, CANN 9.2.1):
#       S75 20K AIME avg 77.19% (+0.78 pp vs BF16), +18.8% vs BF16 TP=8, +10% S2 throughput vs BF16 TP=2/EP=1.
set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECIPE_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# Runtime hooks (append-style PYTHONPATH to preserve CANN/framework paths)
export PYTHONPATH="${RECIPE_DIR}/hooks:${PYTHONPATH:-}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export VLLM_ASCEND_ENABLE_NZ="${VLLM_ASCEND_ENABLE_NZ:-0}"
export HCCL_AG_CHUNK_MB="${HCCL_AG_CHUNK_MB:-64}"

# MXFP4 Hybrid H2 (Accuracy-First) switches
export W4A4_HYBRID_ENABLED="${W4A4_HYBRID_ENABLED:-1}"
export W4A4_HYBRID_RHT="${W4A4_HYBRID_RHT:-32}"
export W4A4_MX_SCALE_ALG="${W4A4_MX_SCALE_ALG:-2}"
export W4A4_HYBRID_DOWN_PREC="${W4A4_HYBRID_DOWN_PREC:-mxfp8}"
export W4A4_HYBRID_DOWN_BF16_LAYERS="${W4A4_HYBRID_DOWN_BF16_LAYERS:-1,2,5,6}"
export W4A4_HYBRID_DGRAD_PREC="${W4A4_HYBRID_DGRAD_PREC:-mxfp8}"
export W4A4_HYBRID_WGRAD_PREC="${W4A4_HYBRID_WGRAD_PREC:-mxfp8}"
export TE_DISABLE_FP8_WEIGHT_CACHE="${TE_DISABLE_FP8_WEIGHT_CACHE:-1}"
export MXFP8_SYNC_OPT_MODE="${MXFP8_SYNC_OPT_MODE:-ep_local_batched}"
export CKP_STREAMING_DIRECT="${CKP_STREAMING_DIRECT:-1}"

# Paths & cluster topology
MODEL_PATH="${MODEL_PATH:-/model/Qwen3.5-35B-A3B}"
TRAIN_FILE="${TRAIN_FILE:-/data/dapo/train.parquet}"
VAL_FILE="${VAL_FILE:-/data/dapo/val.parquet}"
CKPTS_DIR="${CKPTS_DIR:-${HOME}/verl/ckpts/qwen3_5_35b_mxfp4_h2_acc}"
ROLLOUT_CONFIG_FILE="${ROLLOUT_CONFIG_FILE:-${CKPTS_DIR}/ROLLOUT_HYBRID_Q35.json}"

NNODES="${NNODES:-1}"
NDEVICES_PER_NODE="${NDEVICES_PER_NODE:-8}"
ACTOR_TP="${ACTOR_TP:-1}"
ACTOR_PP="${ACTOR_PP:-1}"
ACTOR_EP="${ACTOR_EP:-8}"
ACTOR_ETP="${ACTOR_ETP:-1}"
ROLLOUT_TP="${ROLLOUT_TP:-1}"
ROLLOUT_DP="${ROLLOUT_DP:-8}"
ROLLOUT_EP="${ROLLOUT_EP:-1}"
ROLLOUT_GPU_MEM_UTIL="${ROLLOUT_GPU_MEM_UTIL:-0.45}"
ROLLOUT_MAX_SEQS="${ROLLOUT_MAX_SEQS:-32}"
ROLLOUT_CUDAGRAPH_SIZES="${ROLLOUT_CUDAGRAPH_SIZES:-[1,2,4,8,16,32]}"
ROLLOUT_BUCKET_MB="${ROLLOUT_BUCKET_MB:-1024}"

MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-2048}"
MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-20480}"
MAX_TOKEN_LEN_PER_GPU="${MAX_TOKEN_LEN_PER_GPU:-22528}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-32}"
ROLLOUT_N="${ROLLOUT_N:-8}"
TOTAL_STEPS="${TOTAL_STEPS:-75}"
SAVE_FREQ="${SAVE_FREQ:-25}"

if [ ! -f "${ROLLOUT_CONFIG_FILE}" ]; then
  python3 "${RECIPE_DIR}/tool/build_rollout_hybrid_config.py" \
    --model-path "${MODEL_PATH}" \
    --output "${ROLLOUT_CONFIG_FILE}" \
    --rollout-attn-bf16 \
    --exclude-linear-attn
fi

TF="actor_rollout_ref.actor.megatron.override_transformer_config"

python3 -m verl.trainer.main_ppo \
  model_engine=megatron \
  trainer.device=npu \
  trainer.nnodes="${NNODES}" \
  trainer.n_gpus_per_node="${NDEVICES_PER_NODE}" \
  trainer.total_epochs=1 \
  trainer.total_training_steps="${TOTAL_STEPS}" \
  trainer.critic_warmup=0 \
  trainer.val_before_train=False \
  trainer.test_freq=-1 \
  trainer.save_freq="${SAVE_FREQ}" \
  trainer.project_name="mxfp4_hybrid_qwen3_5_35b_20k" \
  trainer.experiment_name="qwen3_5_35b_mxfp4_h2_acc" \
  trainer.default_local_dir="${CKPTS_DIR}" \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  algorithm.kl_ctrl.kl_coef=0.0 \
  algorithm.rollout_correction.rollout_is=token \
  algorithm.rollout_correction.rollout_is_threshold=2.0 \
  data.train_files="${TRAIN_FILE}" \
  data.val_files="${VAL_FILE}" \
  data.train_batch_size="${TRAIN_BATCH_SIZE}" \
  data.max_prompt_length="${MAX_PROMPT_LEN}" \
  data.max_response_length="${MAX_RESPONSE_LEN}" \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  data.shuffle=False \
  ++data.apply_chat_template_kwargs.enable_thinking=True \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_epochs=1 \
  actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${MAX_TOKEN_LEN_PER_GPU}" \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.clip_ratio_c=10.0 \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.actor.checkpoint.async_save=False \
  actor_rollout_ref.actor.megatron.use_mbridge=True \
  actor_rollout_ref.actor.megatron.tensor_model_parallel_size="${ACTOR_TP}" \
  actor_rollout_ref.actor.megatron.pipeline_model_parallel_size="${ACTOR_PP}" \
  actor_rollout_ref.actor.megatron.expert_model_parallel_size="${ACTOR_EP}" \
  actor_rollout_ref.actor.megatron.expert_tensor_parallel_size="${ACTOR_ETP}" \
  actor_rollout_ref.actor.megatron.param_offload=True \
  actor_rollout_ref.actor.megatron.optimizer_offload=True \
  actor_rollout_ref.ref.megatron.use_mbridge=True \
  actor_rollout_ref.ref.megatron.tensor_model_parallel_size="${ACTOR_TP}" \
  actor_rollout_ref.ref.megatron.pipeline_model_parallel_size="${ACTOR_PP}" \
  actor_rollout_ref.ref.megatron.expert_model_parallel_size="${ACTOR_EP}" \
  actor_rollout_ref.ref.megatron.expert_tensor_parallel_size="${ACTOR_ETP}" \
  actor_rollout_ref.ref.megatron.param_offload=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  ++"actor_rollout_ref.actor.megatron.override_transformer_config.transformer_impl=transformer_engine" \
  ++"${TF}.fp8=e4m3" \
  ++"${TF}.fp8_recipe=mxfp8" \
  ++"${TF}.moe_grouped_gemm=True" \
  ++"${TF}.moe_router_dtype=fp32" \
  ++"${TF}.moe_token_dispatcher_type=alltoall" \
  ++"${TF}.use_triton_gdn=True" \
  ++"${TF}.recompute_granularity=full" \
  ++"${TF}.recompute_method=uniform" \
  ++"${TF}.recompute_num_layers=1" \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.dtype=bfloat16 \
  actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}" \
  actor_rollout_ref.rollout.data_parallel_size="${ROLLOUT_DP}" \
  actor_rollout_ref.rollout.expert_parallel_size="${ROLLOUT_EP}" \
  actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.top_k=-1 \
  actor_rollout_ref.rollout.ignore_eos=False \
  actor_rollout_ref.rollout.calculate_log_probs=True \
  actor_rollout_ref.rollout.logprobs_mode=raw_logprobs \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${MAX_TOKEN_LEN_PER_GPU}" \
  actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM_UTIL}" \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.max_model_len="$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))" \
  actor_rollout_ref.rollout.max_num_batched_tokens="$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))" \
  actor_rollout_ref.rollout.max_num_seqs="${ROLLOUT_MAX_SEQS}" \
  actor_rollout_ref.rollout.quantization.config_file="${ROLLOUT_CONFIG_FILE}" \
  actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes="${ROLLOUT_BUCKET_MB}" \
  ++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY \
  ++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes="${ROLLOUT_CUDAGRAPH_SIZES}" \
  "$@"
