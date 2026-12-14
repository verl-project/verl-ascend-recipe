#!/usr/bin/env bash
# Qwen3-30B-A3B GRPO on GSM8K, one Ascend 950 node with eight NPUs.
set -eo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    cat <<'USAGE'
Usage: MODEL_PATH=... DATA_DIR=... bash run-qwen3-30b-a3b-gsm8k.sh [--dry-run] [Hydra overrides...]
MODEL_PATH must contain the Hugging Face model. DATA_DIR must contain
train.parquet and test.parquet, or set TRAIN_FILE and TEST_FILE individually.
Use VERL_REPO to select a local verl checkout instead of the installed package.
USAGE
    exit 0
fi

# Use the current environment unless an explicit setup script is provided.
if [[ -n ${CANN_ENV:-} ]]; then
    source "$CANN_ENV"
fi
if [[ -n ${ATB_ENV:-} ]]; then
    source "$ATB_ENV"
fi
PYTHON_BIN=${PYTHON_BIN:-python3}
if [[ -n ${VERL_REPO:-} ]]; then
    [[ -f "$VERL_REPO/verl/trainer/main_ppo.py" ]] || { echo "Invalid VERL_REPO" >&2; exit 2; }
    export PYTHONPATH="$(cd "$VERL_REPO" && pwd)${PYTHONPATH:+:$PYTHONPATH}"
fi

: "${MODEL_PATH:?Set MODEL_PATH to the Qwen3-30B-A3B model directory}"
export TRAIN_FILE=${TRAIN_FILE:-${DATA_DIR:?Set DATA_DIR or TRAIN_FILE}/train.parquet}
export TEST_FILE=${TEST_FILE:-${DATA_DIR:?Set DATA_DIR or TEST_FILE}/test.parquet}
export VLLM_ASCEND_QWEN3_DEVICE_TILING=true

RUN_ROOT=${RUN_ROOT:-"$PWD/runs"}
RUN_TAG=${RUN_TAG:-grpo-qwen3-30b-a3b-gsm8k}
RUN_DIR=${RUN_DIR:-${RUN_ROOT}/${RUN_TAG}-$(date +%Y%m%d-%H%M%S)}
LOG_DIR=${RUN_DIR}/logs
export RUN_DIR
mkdir -p "${LOG_DIR}"

# ---- 输出位置 ----
export CKPTS_DIR=${CKPTS_DIR:-${RUN_DIR}/checkpoints}
# Keep Ray socket paths short even when the run directory is deeply nested.
RAY_TMPDIR=${RAY_TMPDIR:-$(mktemp -d /tmp/qwen3-ray.XXXXXXXX)}
export RAY_TMPDIR
export RAY_DATA_HOME=${RAY_DATA_HOME:-${RUN_DIR}/ray}

# ---- 运行时环境 ----
export TRANSFORMERS_VERBOSITY=${TRANSFORMERS_VERBOSITY:-error}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export ASCEND_GLOBAL_LOG_LEVEL=${ASCEND_GLOBAL_LOG_LEVEL:-3}
export HYDRA_FULL_ERROR=${HYDRA_FULL_ERROR:-1}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-120}
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-1200}
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-1}
export VLLM_ASCEND_TASK_QUEUE_ENABLE=${VLLM_ASCEND_TASK_QUEUE_ENABLE:-1}

# ---- NPU 选择 ----
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
NNODES=${NNODES:-1}
NPUS_PER_NODE=${NPUS_PER_NODE:-$(awk -F',' '{print NF}' <<<"${ASCEND_RT_VISIBLE_DEVICES}")}

project_name=${PROJECT_NAME:-'GRPO-Qwen3-30B-A3B-GSM8K'}
exp_name=${EXPERIMENT_NAME:-'Qwen3-30B-A3B'}
TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")
LOG_PATH=${LOG_DIR}/${RUN_TAG}_${TIMESTAMP}.log
export ASCEND_PROCESS_LOG_PATH=${LOG_DIR}/ascend_log
cp "$(readlink -f "$0")" "${LOG_DIR}/" 2>/dev/null || true

# ============================================================================
# 超参（全部可用环境变量覆盖）
# ============================================================================
# 序列长度
max_prompt_length=${MAX_PROMPT_LENGTH:-1024}
max_response_length=${MAX_RESPONSE_LENGTH:-3072}

# batch
train_prompt_bsz=${TRAIN_BATCH_SIZE:-32}
train_prompt_mini_bsz=${PPO_MINI_BATCH_SIZE:-16}
n_resp_per_prompt=${ROLLOUT_N:-8}

# 算法（GRPO + KL loss）
adv_estimator=${ADV_ESTIMATOR:-grpo}
use_kl_in_reward=${USE_KL_IN_REWARD:-False}
kl_coef=${KL_COEF:-0.0}
use_kl_loss=${USE_KL_LOSS:-True}
kl_loss_coef=${KL_LOSS_COEF:-0.001}
actor_lr=${ACTOR_LR:-1e-6}

# 并行（单机 8 NPU：TP2 x PP2 x EP4 x DP2 数据并行，rollout 侧 TP2/DP1）
train_tp=${TRAIN_TP:-2}
train_pp=${TRAIN_PP:-2}
train_ep=${TRAIN_EP:-4}
train_etp=${TRAIN_ETP:-1}
train_cp=${TRAIN_CP:-1}
gen_tp=${GEN_TP:-2}
gen_dp=${GEN_DP:-1}
gen_ep=${GEN_EP:-1}

# 显存/offload
all_offload=${ALL_OFFLOAD:-True}
use_dynamic_bsz=${USE_DYNAMIC_BSZ:-False}
optimizer_offload_fraction=${OPTIMIZER_OFFLOAD_FRACTION:-1}
gpu_memory_utilization=${GPU_MEMORY_UTILIZATION:-0.6}
max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS:-8192}

# 训练长度 / 保存 / 测试
total_epochs=${TOTAL_EPOCHS:-15}
total_training_steps=${TOTAL_TRAINING_STEPS:-200}
SAVE_FREQ=${SAVE_FREQ:-30}
TEST_FREQ=${TEST_FREQ:-50}
MAX_ACTOR_CKPTS_TO_KEEP=${MAX_ACTOR_CKPTS_TO_KEEP:-2}
RESUME_MODE=${RESUME_MODE:-disable}
RESUME_FROM_PATH=${RESUME_FROM_PATH:-}

# Ray
RAY_NUM_CPUS=${RAY_NUM_CPUS:-128}
RAY_OBJECT_STORE_BYTES=${RAY_OBJECT_STORE_BYTES:-8589934592}

# Megatron dist-checkpoint 路径：仅在 use_dist_checkpointing=True 时生效
MCORE_MODEL_PATH=${MCORE_MODEL_PATH:-${MODEL_PATH}}

actor_ppo_max_token_len=$(((max_prompt_length + max_response_length) * 1))
infer_ppo_max_token_len=$((max_prompt_length + max_response_length))
max_model_len=$((max_prompt_length + max_response_length))

# ---- resume 模式校验 ----
case "${RESUME_MODE}" in
    disable | auto) ;;
    resume_path)
        if [ -z "${RESUME_FROM_PATH}" ]; then
            echo "[run] RESUME_MODE=resume_path 时必须给出 RESUME_FROM_PATH=.../checkpoints/global_step_N" >&2
            exit 2
        fi
        ;;
    *)
        echo "[run] RESUME_MODE 只支持 disable / auto / resume_path（当前 ${RESUME_MODE}）" >&2
        exit 2
        ;;
esac

# ---- --dry-run 映射为 Hydra 的 --cfg job --resolve ----
if [ "${1:-}" = "--dry-run" ]; then
    shift
    set -- --cfg job --resolve "$@"
fi
DRY_RUN=0
for _a in "$@"; do
    if [ "${_a}" = "--cfg" ]; then DRY_RUN=1; fi
done

# ============================================================================
# Hydra 配置
# ============================================================================
DATA_CONFIG=(
    data.train_files="${TRAIN_FILE}"
    data.val_files="${TEST_FILE}"
    data.prompt_key=prompt
    data.train_batch_size=${train_prompt_bsz}
    data.max_prompt_length=${max_prompt_length}
    data.max_response_length=${max_response_length}
    data.filter_overlong_prompts=False
    data.truncation='left'
    data.validation_shuffle=False
    data.shuffle=False
)

MODEL_CONFIG=(
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.model.use_remove_padding=True
)

ALGORITHM_CONFIG=(
    algorithm.adv_estimator=${adv_estimator}
    algorithm.use_kl_in_reward=${use_kl_in_reward}
    algorithm.kl_ctrl.kl_coef=${kl_coef}
)

ACTOR_CONFIG=(
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz}
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss}
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef}
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.ppo_epochs=1
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len}
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz}
    actor_rollout_ref.actor.optim.lr=${actor_lr}
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=${train_tp}
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=${train_pp}
    actor_rollout_ref.actor.megatron.context_parallel_size=${train_cp}
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=${train_ep}
    actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=${train_etp}
    actor_rollout_ref.actor.megatron.param_offload=${all_offload}
    actor_rollout_ref.actor.megatron.optimizer_offload=${all_offload}
    actor_rollout_ref.actor.megatron.dist_checkpointing_path="${MCORE_MODEL_PATH}"
    actor_rollout_ref.actor.megatron.use_dist_checkpointing=False
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_flash_attn=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_rmsnorm=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_swiglu=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.apply_rope_fusion=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_rotary_pos_emb=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.position_embedding_type=rope
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_permute_fusion=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.sequence_parallel=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_dtype=fp32
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_token_dispatcher_type="alltoall"
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_grouped_gemm=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.tensor_model_parallel_size=${train_tp}
    actor_rollout_ref.actor.megatron.use_mbridge=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.hccl_op_mode=\"tp:6,pp:6,tp_dp:2,cp:2,ep:2,tp_ep_mp:2,dp:2,tp_cp:2,dp_cp:2,default_group:2\"
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1
)

REF_CONFIG=(
    actor_rollout_ref.ref.use_torch_compile=False
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz}
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len}
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=${train_tp}
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=${train_pp}
    actor_rollout_ref.ref.megatron.context_parallel_size=${train_cp}
    actor_rollout_ref.ref.megatron.expert_model_parallel_size=${train_ep}
    actor_rollout_ref.ref.megatron.expert_tensor_parallel_size=${train_etp}
    actor_rollout_ref.ref.megatron.param_offload=${all_offload}
    actor_rollout_ref.ref.megatron.dist_checkpointing_path="${MCORE_MODEL_PATH}"
    actor_rollout_ref.ref.megatron.use_dist_checkpointing=False
)

ROLLOUT_CONFIG=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.n=${n_resp_per_prompt}
    actor_rollout_ref.rollout.top_p=1.0
    actor_rollout_ref.rollout.top_k=-1
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz}
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len}
    actor_rollout_ref.rollout.gpu_memory_utilization=${gpu_memory_utilization}
    actor_rollout_ref.rollout.max_num_batched_tokens=${max_num_batched_tokens}
    actor_rollout_ref.rollout.max_model_len=${max_model_len}
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp}
    actor_rollout_ref.rollout.data_parallel_size=${gen_dp}
    actor_rollout_ref.rollout.expert_parallel_size=${gen_ep}
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.enable_prefix_caching=True
    actor_rollout_ref.rollout.enforce_eager=False
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.val_kwargs.n=1
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0
    actor_rollout_ref.rollout.val_kwargs.top_k=-1
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes="[1,8,16,24,32,48,64,128,256]"
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode="FULL_DECODE_ONLY"
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.enable_cpu_binding=True
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=True
)

TRAINER_CONFIG=(
    trainer.logger='["console"]'
    trainer.project_name="${project_name}"
    trainer.experiment_name="${exp_name}"
    trainer.nnodes="${NNODES}"
    trainer.n_gpus_per_node="${NPUS_PER_NODE}"
    trainer.device='npu'
    trainer.total_epochs=${total_epochs}
    trainer.total_training_steps=${total_training_steps}
    trainer.rollout_data_dir="${RUN_DIR}/rollouts"
    trainer.val_before_train=False
    trainer.test_freq=${TEST_FREQ}
    trainer.save_freq="${SAVE_FREQ}"
    trainer.resume_mode=${RESUME_MODE}
    trainer.del_local_ckpt_after_load=False
    trainer.max_actor_ckpt_to_keep="${MAX_ACTOR_CKPTS_TO_KEEP}"
    trainer.default_local_dir="${CKPTS_DIR}"
    ray_kwargs.ray_init.num_cpus=${RAY_NUM_CPUS}
    +ray_kwargs.ray_init.object_store_memory=${RAY_OBJECT_STORE_BYTES}
)
if [ "${RESUME_MODE}" = "resume_path" ]; then
    TRAINER_CONFIG+=("trainer.resume_from_path=${RESUME_FROM_PATH}")
fi

# ============================================================================
# 启动
# ============================================================================
if [ "${DRY_RUN}" = "0" ]; then
    for _required in "${MODEL_PATH}/config.json" "${TRAIN_FILE}" "${TEST_FILE}"; do
        if [ ! -f "${_required}" ]; then
            echo "[run] 缺少必需文件：${_required}" >&2
            exit 2
        fi
    done
    # Check only the process table, since the device table also contains numeric columns.
    npu-smi info | awk -F'|' -v devices="$ASCEND_RT_VISIBLE_DEVICES" '
        BEGIN { split(devices, ids, ","); for (i in ids) selected[ids[i]] = 1 }
        /Process id/ { processes = 1; next }
        processes && $2 ~ /^[[:space:]]*[0-9]+[[:space:]]*$/ && $3 ~ /^[[:space:]]*[0-9]+[[:space:]]*$/ {
            if (($2 + 0) in selected) {
                print "NPU " ($2 + 0) " is busy" > "/dev/stderr"
                exit 2
            }
        }
        END { if (!processes) { print "Missing npu-smi process table" > "/dev/stderr"; exit 2 } }
    '
fi

mkdir -p "${RAY_TMPDIR}" "${CKPTS_DIR}" "${RUN_DIR}/rollouts"
printf '%s\n' "${RAY_TMPDIR}" >"${RUN_DIR}/ray-tmpdir.txt"
printf '%s\n' "${RESUME_MODE}" >"${RUN_DIR}/resume-mode.txt"
unset RAY_ADDRESS

echo "[run] RUN_DIR  = ${RUN_DIR}"
echo "[run] 日志      = ${LOG_PATH}"
echo "[run] ckpt      = ${CKPTS_DIR} (save_freq=${SAVE_FREQ}, keep=${MAX_ACTOR_CKPTS_TO_KEEP})"
echo "[run] resume    = ${RESUME_MODE}${RESUME_FROM_PATH:+ (${RESUME_FROM_PATH})}"
echo "[run] steps     = ${total_training_steps} (test_freq=${TEST_FREQ})"
echo "[run] NPU       = ${ASCEND_RT_VISIBLE_DEVICES} (n=${NPUS_PER_NODE})"
echo "[run] parallel  = TP${train_tp}/PP${train_pp}/EP${train_ep}/CP${train_cp}, rollout TP${gen_tp}/DP${gen_dp}"

echo "[run] VLLM_ASCEND_QWEN3_DEVICE_TILING=$VLLM_ASCEND_QWEN3_DEVICE_TILING"

# 主训练命令
"${PYTHON_BIN}" -m verl.trainer.main_ppo \
    --config-path=config \
    --config-name='ppo_megatron_trainer.yaml' \
    "${DATA_CONFIG[@]}" \
    "${MODEL_CONFIG[@]}" \
    "${ACTOR_CONFIG[@]}" \
    "${REF_CONFIG[@]}" \
    "${ROLLOUT_CONFIG[@]}" \
    "${ALGORITHM_CONFIG[@]}" \
    "${TRAINER_CONFIG[@]}" "$@" 2>&1 | tee "${LOG_PATH}"
