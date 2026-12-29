#!/usr/bin/env bash
# Qwen3.5-35B-A3B on 8 Ascend A5 devices. See ../../readme.md for model preparation.
set -euo pipefail

RAY_DATA_HOME=${RAY_DATA_HOME:-"$HOME/verl"}
MODEL_PATH=${MODEL_PATH:-"$RAY_DATA_HOME/models/Qwen3.5-35B-A3B-MXFP8"}
TRAIN_FILE=${TRAIN_FILE:-"$RAY_DATA_HOME/data/geo3k/train.parquet"}
TEST_FILE=${TEST_FILE:-"$RAY_DATA_HOME/data/geo3k/test.parquet"}
OUT_DIR=${OUT_DIR:-"$PWD/logs/mxfp8-$(date +%Y%m%d-%H%M%S)"}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-20}
BYPASS_MODE=${BYPASS_MODE:-False}
# Static counts are sequences per device. Dynamic mode uses token budgets.
case "${MICRO_BATCH_MODE:-dynamic}" in
    dynamic) dynamic_bsz=True; actor_micro_batch=2 ;;
    static)  dynamic_bsz=False; actor_micro_batch=4 ;;
    *) echo "MICRO_BATCH_MODE must be dynamic or static" >&2; exit 2 ;;
esac
# For a smaller HBM budget, set e.g. WEIGHT_CACHE_BYTES=536870912 per engine.
WEIGHT_CACHE_BYTES=${WEIGHT_CACHE_BYTES:-9223372036854775807}
ACTOR_MAX_TOKENS=${ACTOR_MAX_TOKENS:-28672}
REF_MAX_TOKENS=${REF_MAX_TOKENS:-16384}
ROLLOUT_LOGPROB_MAX_TOKENS=${ROLLOUT_LOGPROB_MAX_TOKENS:-16384}
TRAIN_BATCH_SIZE=128
MAX_PROMPT_LENGTH=2048
MAX_RESPONSE_LENGTH=6144
FSDP_SIZE=8
TRAIN_EP=8
SP_SIZE=1
ROLLOUT_TP=1
ROLLOUT_DP=8
ROLLOUT_EP=8
ROLLOUT_MAX_NUM_BATCHED_TOKENS=16384
ROLLOUT_N=5
ROLLOUT_GPU_MEM_UTIL=0.6

export VERL_MXFP8_QKV_REUSE=${VERL_MXFP8_QKV_REUSE:-1}
export VERL_EXPERT_REFIT_INDEX=${VERL_EXPERT_REFIT_INDEX:-1}
export VERL_EP_LOCAL_EXPERT_EXPORT=${VERL_EP_LOCAL_EXPERT_EXPORT:-1}
export VERL_MOE_PRE_H2D_CACHE=${VERL_MOE_PRE_H2D_CACHE:-1}
export CPU_AFFINITY_CONF=${CPU_AFFINITY_CONF:-1,npu_affine:1}
export VLLM_ASCEND_CPU_AFFINITY_CONF=${VLLM_ASCEND_CPU_AFFINITY_CONF:-0}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-1500}
export VLLM_RL_HANDSHAKE_TIMEOUT_MINS=${VLLM_RL_HANDSHAKE_TIMEOUT_MINS:-15}
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-1200}
export VLLM_DP_COORDINATOR_READY_TIMEOUT_S=${VLLM_DP_COORDINATOR_READY_TIMEOUT_S:-600}
export VLLM_ASCEND_HCCL_BUFFSIZE=${VLLM_ASCEND_HCCL_BUFFSIZE:-512}
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export VLLM_ASCEND_TASK_QUEUE_ENABLE=1 TASK_QUEUE_ENABLE=2 MULTI_STREAM_MEMORY_REUSE=1 HCCL_OP_EXPANSION_MODE=AIV
export VLLM_USE_V1=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1 VLLM_ASCEND_ENABLE_TOPK_OPTIMIZE=1 VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export HF_DEACTIVATE_ASYNC_LOAD=1
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-max_split_size_mb:1024}

ACTOR_TURBO=actor_rollout_ref.actor.fsdp_config.turbo_config
REF_TURBO=actor_rollout_ref.ref.fsdp_config.turbo_config

########################### Hydra parameter arrays ###########################
DATA=(
    'algorithm.adv_estimator=grpo'
    'algorithm.use_kl_in_reward=False'
    "algorithm.rollout_correction.bypass_mode=$BYPASS_MODE"
    'algorithm.rollout_correction.loss_type=ppo_clip'
    "data.train_files='$TRAIN_FILE'"
    "data.val_files='$TEST_FILE'"
    "data.train_batch_size=$TRAIN_BATCH_SIZE"
    "data.max_prompt_length=$MAX_PROMPT_LENGTH"
    "data.max_response_length=$MAX_RESPONSE_LENGTH"
    'data.filter_overlong_prompts=True'
    'data.truncation=error'
    'data.image_key=images'
    'data.shuffle=False'
)

MODEL=(
    "actor_rollout_ref.model.path='$MODEL_PATH'"
    'actor_rollout_ref.model.trust_remote_code=True'
    'actor_rollout_ref.model.use_remove_padding=True'
    'actor_rollout_ref.model.enable_gradient_checkpointing=False'
)

ACTOR=(
    'actor_rollout_ref.actor.optim.lr=1e-6'
    'actor_rollout_ref.actor.optim.optimizer=AdamW'
    'actor_rollout_ref.actor.ppo_mini_batch_size=128'
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$actor_micro_batch"
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$ACTOR_MAX_TOKENS"
    "actor_rollout_ref.actor.use_dynamic_bsz=$dynamic_bsz"
    'actor_rollout_ref.actor.use_kl_loss=True'
    'actor_rollout_ref.actor.entropy_coeff=0'
    'actor_rollout_ref.actor.kl_loss_coef=0.01'
    'actor_rollout_ref.actor.kl_loss_type=low_var_kl'
    'actor_rollout_ref.actor.strategy=fsdp_turbo'
    '++actor_rollout_ref.actor.fsdp_config.strategy=fsdp_turbo'
    '++actor_rollout_ref.actor.fsdp_config.weight_quant_cache_enabled=True'
    "++actor_rollout_ref.actor.fsdp_config.weight_quant_cache_max_bytes=$WEIGHT_CACHE_BYTES"
    "${ACTOR_TURBO}.distributed.fully_shard_parallel_size=$FSDP_SIZE"
    "${ACTOR_TURBO}.distributed.expert_parallel_size=$TRAIN_EP"
    "++${ACTOR_TURBO}.distributed.split_com_groups=True"
    "${ACTOR_TURBO}.distributed.ulysses_parallel_size=$SP_SIZE"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.apply_modules={model.visual.blocks.\{*\}:{},model.visual.patch_embed:{},model.visual.pos_embed:{},model.language_model.embed_tokens:{},model.language_model.layers.\{*\}:{},lm_head:{}}"
    "${ACTOR_TURBO}.distributed.fsdp_plan.reduce_dtype=bf16"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.backward_prefetch_on_moe_input=False"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.hook_modules=['model.language_model.layers.{*}']"
    "+${ACTOR_TURBO}.distributed.ep_plan.apply_modules=['model.language_model.layers.{*}.mlp.experts']"
    "+${ACTOR_TURBO}.distributed.ep_plan.dispatcher=all2all"
    "++${ACTOR_TURBO}.distributed.ep_plan.use_fused_ops=True"
    "+${ACTOR_TURBO}.distributed.ep_plan.reuse_dispatch_splits=True"
    "+${ACTOR_TURBO}.distributed.ep_plan.apply_efsdp_modules=['model.language_model.layers.{*}.mlp.experts']"
    "+${ACTOR_TURBO}.memory.recompute=True"
    "+${ACTOR_TURBO}.memory.recompute_plan=['model.language_model.layers.{*}','model.visual.blocks.{*}']"
    "+${ACTOR_TURBO}.model.use_fused_causal_conv1d=True"
    "+${ACTOR_TURBO}.model.use_fused_gdn=True"
    "+${ACTOR_TURBO}.model.model_name_or_path=qwen3_5_moe"
    'actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True'
    'actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=True'
    'actor_rollout_ref.actor.entropy_from_logits_with_chunking=True'
    'actor_rollout_ref.actor.use_torch_compile=False'
    'actor_rollout_ref.actor.fsdp_config.use_torch_compile=False'
    'actor_rollout_ref.actor.fsdp_config.offload_policy=True'
    'actor_rollout_ref.actor.fsdp_config.param_offload=True'
    'actor_rollout_ref.actor.fsdp_config.optimizer_offload=True'
)

REF=(
    'actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2'
    "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=$dynamic_bsz"
    "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$REF_MAX_TOKENS"
    'actor_rollout_ref.ref.strategy=fsdp_turbo'
    '++actor_rollout_ref.ref.fsdp_config.strategy=fsdp_turbo'
    '++actor_rollout_ref.ref.fsdp_config.weight_quant_cache_enabled=True'
    "++actor_rollout_ref.ref.fsdp_config.weight_quant_cache_max_bytes=$WEIGHT_CACHE_BYTES"
    "${REF_TURBO}.distributed.fully_shard_parallel_size=$FSDP_SIZE"
    "${REF_TURBO}.distributed.expert_parallel_size=$TRAIN_EP"
    "++${REF_TURBO}.distributed.split_com_groups=True"
    "${REF_TURBO}.distributed.ulysses_parallel_size=$SP_SIZE"
    "+${REF_TURBO}.distributed.fsdp_plan.apply_modules={model.visual.blocks.\{*\}:{},model.visual.patch_embed:{},model.visual.pos_embed:{},model.language_model.embed_tokens:{},model.language_model.layers.\{*\}:{},lm_head:{}}"
    "+${REF_TURBO}.distributed.fsdp_plan.hook_modules=['model.language_model.layers.{*}']"
    "+${REF_TURBO}.distributed.ep_plan.apply_modules=['model.language_model.layers.{*}.mlp.experts']"
    "+${REF_TURBO}.distributed.ep_plan.dispatcher=all2all"
    "++${REF_TURBO}.distributed.ep_plan.use_fused_ops=True"
    "+${REF_TURBO}.distributed.ep_plan.apply_efsdp_modules=['model.language_model.layers.{*}.mlp.experts']"
    "+${REF_TURBO}.memory.recompute=True"
    "+${REF_TURBO}.memory.recompute_plan=['model.language_model.layers.{*}','model.visual.blocks.{*}']"
    "+${REF_TURBO}.model.use_fused_causal_conv1d=True"
    "+${REF_TURBO}.model.use_fused_gdn=True"
    "+${REF_TURBO}.model.model_name_or_path=qwen3_5_moe"
    'actor_rollout_ref.ref.fsdp_config.reshard_after_forward=True'
    'actor_rollout_ref.ref.entropy_from_logits_with_chunking=True'
    'actor_rollout_ref.ref.use_torch_compile=False'
    'actor_rollout_ref.ref.fsdp_config.offload_policy=True'
    'actor_rollout_ref.ref.fsdp_config.param_offload=True'
)

ROLLOUT=(
    'actor_rollout_ref.rollout.name=vllm'
    'actor_rollout_ref.rollout.calculate_log_probs=True'
    'actor_rollout_ref.rollout.ignore_eos=True'
    'actor_rollout_ref.rollout.max_model_len=8192'
    'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1'
    "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=$dynamic_bsz"
    "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$ROLLOUT_LOGPROB_MAX_TOKENS"
    'actor_rollout_ref.rollout.dtype=bfloat16'
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP"
    "actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEM_UTIL"
    "actor_rollout_ref.rollout.n=$ROLLOUT_N"
    'actor_rollout_ref.rollout.enable_chunked_prefill=True'
    'actor_rollout_ref.rollout.free_cache_engine=True'
    'actor_rollout_ref.rollout.enforce_eager=False'
    'actor_rollout_ref.rollout.enable_prefix_caching=False'
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY'
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.enabled=true'
    "actor_rollout_ref.rollout.data_parallel_size=$ROLLOUT_DP"
    "actor_rollout_ref.rollout.expert_parallel_size=$ROLLOUT_EP"
    '++actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=True'
    'actor_rollout_ref.rollout.max_num_seqs=320'
    "actor_rollout_ref.rollout.max_num_batched_tokens=$ROLLOUT_MAX_NUM_BATCHED_TOKENS"
    '++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[4,12,24,48,64,96,128,152,182,200,256,300,320]'
)

TRAINER=(
    'trainer.critic_warmup=0'
    'trainer.logger=[console]'
    'trainer.project_name=GRPO-Qwen3_5'
    "trainer.experiment_name=Qwen35-Geo3K-2K6K-MXFP8"
    'trainer.n_gpus_per_node=8'
    'trainer.nnodes=1'
    'trainer.balance_batch=True'
    'trainer.resume_mode=disable'
    'trainer.val_before_train=False'
    'trainer.save_freq=-1'
    'trainer.test_freq=-1'
    'trainer.total_epochs=100'
    "trainer.total_training_steps=$TOTAL_TRAINING_STEPS"
    "trainer.default_local_dir='$OUT_DIR/checkpoints'"
)


ACTOR+=(
    "+${ACTOR_TURBO}.quantization.quantization_plan.quant_recipe=mxfp8"
    "+${ACTOR_TURBO}.quantization.quantization_plan.quant_format=E4M3"
    "+${ACTOR_TURBO}.quantization.quantization_plan.converters=['quantize.linear.mx','quantize.moe.mx']"
    "+${ACTOR_TURBO}.quantization.quantization_plan.quant_apply_modules=['model.language_model.layers.{*}']"
    "+${ACTOR_TURBO}.quantization.quantization_plan.quant_ignored_modules=['model.language_model.layers.{*}.linear_attn.*']"
    "+${ACTOR_TURBO}.quantization.quantization_plan.enable_fsdp_low_precision_all_gather=True"
    "+${ACTOR_TURBO}.quantization.quantization_plan.fsdp_low_precision_all_gather_mode=on-demand"
)
REF+=(
    "+${REF_TURBO}.quantization.quantization_plan.quant_recipe=mxfp8"
    "+${REF_TURBO}.quantization.quantization_plan.quant_format=E4M3"
    "+${REF_TURBO}.quantization.quantization_plan.converters=['quantize.linear.mx','quantize.moe.mx']"
    "+${REF_TURBO}.quantization.quantization_plan.quant_apply_modules=['model.language_model.layers.{*}']"
    "+${REF_TURBO}.quantization.quantization_plan.quant_ignored_modules=['model.language_model.layers.{*}.linear_attn.*']"
    "+${REF_TURBO}.quantization.quantization_plan.enable_fsdp_low_precision_all_gather=True"
    "+${REF_TURBO}.quantization.quantization_plan.fsdp_low_precision_all_gather_mode=on-demand"
)
ROLLOUT+=('++actor_rollout_ref.rollout.engine_kwargs.vllm.quantization=ascend')

if [[ $dynamic_bsz == False ]]; then
    ROLLOUT+=('++actor_rollout_ref.rollout.engine_kwargs.vllm.mm_device_do_normalize=False')
fi

RUNTIME=('+ray_kwargs.ray_init.address=local')
for key in VERL_MXFP8_QKV_REUSE VERL_EXPERT_REFIT_INDEX VERL_EP_LOCAL_EXPERT_EXPORT VERL_MOE_PRE_H2D_CACHE \
           CPU_AFFINITY_CONF VLLM_ASCEND_CPU_AFFINITY_CONF VLLM_ASCEND_HCCL_BUFFSIZE \
           VLLM_RL_HANDSHAKE_TIMEOUT_MINS VLLM_DP_COORDINATOR_READY_TIMEOUT_S VLLM_ENGINE_READY_TIMEOUT_S; do
    RUNTIME+=("++ray_kwargs.ray_init.runtime_env.env_vars.$key='${!key}'")
done

mkdir -p "$OUT_DIR"
python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" "${MODEL[@]}" "${ACTOR[@]}" "${REF[@]}" "${ROLLOUT[@]}" \
    "${TRAINER[@]}" "${RUNTIME[@]}" "hydra.run.dir='$OUT_DIR/hydra'" \
    "$@" 2>&1 | tee "$OUT_DIR/run.log"
