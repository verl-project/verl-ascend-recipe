#!/usr/bin/env bash
# Native Uni-Agent does not start this two-node Ascend cluster or its SSH links.
# Load private settings, keep API tunnels alive and run the native verl trainer.
set -euo pipefail
# Keep the deployed version when private settings are sourced again in _train.
deployed_relay_script=${RELAY_NETWORK_SCRIPT:-}
set +x
umask 077
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ROOT
cd "$ROOT"
# Load the operator's private settings before filling in defaults.
if [[ -n "${SANDBOX_ENV_FILE:-}" ]]; then
    [[ -r "$SANDBOX_ENV_FILE" ]] || { echo 'Cannot read SANDBOX_ENV_FILE' >&2; exit 2; }
    set -a; source "$SANDBOX_ENV_FILE"; set +a
fi
# Ray workers read the same private configuration before creating sandboxes.
export VPN_CONFIG="${SANDBOX_ENV_FILE:-$ROOT/private/config.env}"
export UNI_AGENT_ROOT="${UNI_AGENT_ROOT:-$ROOT/.runtime/uni-agent}"
: "${VERL_SOURCE:?Set VERL_SOURCE to the compatible Ascend verl checkout}"
# Import the relay module from the shared recipe directory on every worker.
export PYTHONPATH="$ROOT/../relay:$UNI_AGENT_ROOT:$ROOT:$VERL_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
export GATEWAY_COUNT="${GATEWAY_COUNT:-8}"
export EXP_NAME="${EXP_NAME:-kasandbox_qwen35_9b}"
export VLLM_USE_V2_MODEL_RUNNER=1 HCCL_HOST_SOCKET_PORT_RANGE=auto HCCL_NPU_SOCKET_PORT_RANGE=auto WANDB_MODE=disabled
[[ -d "$UNI_AGENT_ROOT/uni_agent" ]] || { echo 'Run preparation/prepare.py setup first' >&2; exit 2; }

export NNODES="${NNODES:-2}" NGPUS_PER_NODE="${NGPUS_PER_NODE:-16}"
set -a
REPO_ROOT="${REPO_ROOT:-$ROOT}"
cd "${REPO_ROOT}"

# Use shared model/data paths so both nodes see the same inputs.
RUNTIME_DIR="${RUNTIME_DIR:-$ROOT/.artifacts}"
MODEL_PATH="${MODEL_PATH:-${HOME}/models/Qwen3.5-9B}"
TRAIN_FILE="${TRAIN_FILE:-$ROOT/.artifacts/data/train.parquet}"
TEST_FILE="${TEST_FILE:-$ROOT/.artifacts/data/validation.parquet}"
TASK_CONFIG="${TASK_CONFIG:-$ROOT/task.yaml}"

# Group checkpoints, agent logs and rollout records by experiment.
PROJECT_NAME="${PROJECT_NAME:-Uni-Agent-Qwen3.5-9B-megatron}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNTIME_DIR}}"
CKPTS_DIR="${CKPTS_DIR:-${OUTPUT_ROOT}/ckpts/${PROJECT_NAME}/${EXP_NAME}}"
AGENT_LOG_DIR="${AGENT_LOG_DIR:-${OUTPUT_ROOT}/logs/${PROJECT_NAME}/${EXP_NAME}}"
ROLLOUT_DATA_DIR="${ROLLOUT_DATA_DIR:-$REPO_ROOT/.artifacts/rollouts/$EXP_NAME}"

FILTER_GROUPS_ENABLE="${FILTER_GROUPS_ENABLE:-False}"

case ":${PYTHONPATH:-}:" in
    *":$REPO_ROOT:"*) ;;
    *) export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}";;
esac
export TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT="${TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT:-2400}"

# Select vLLM execution and host scheduling settings for rollout workers.
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
# Set host CPU placement and allocator behavior for the Ascend workers.
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-1}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-false}"
export VLLM_ASCEND_ENABLE_TOPK_OPTIMIZE="${VLLM_ASCEND_ENABLE_TOPK_OPTIMIZE:-1}"
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"
export VLLM_LOG_STATS_INTERVAL="${VLLM_LOG_STATS_INTERVAL:-10}"

# The rollout allocation shares the two-node, 32-NPU training cluster.
ROLLOUT_NNODES="${ROLLOUT_NNODES:-2}"
ROLLOUT_NGPUS_PER_NODE="${ROLLOUT_NGPUS_PER_NODE:-16}"
PHYSICAL_NPUS="${PHYSICAL_NPUS:-32}"
NUM_WARMUP_BATCHES="${NUM_WARMUP_BATCHES:-1}"

# Each prompt produces multiple responses; PPO consumes them in minibatches.
TRAIN_PROMPT_BSZ="${TRAIN_PROMPT_BSZ:-32}"
N_RESP_PER_PROMPT="${N_RESP_PER_PROMPT:-8}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-16}"

# The model context limit includes both the prompt and generated response.
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8000}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-131072}"
MAX_MODEL_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
MAX_NUM_BATCHED_TOKENS=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))

# Training and inference use separate tensor-parallel layouts.
ROLLOUT_TP="${ROLLOUT_TP:-4}"
TRAIN_TP="${TRAIN_TP:-4}"
TRAIN_PP="${TRAIN_PP:-2}"
TRAIN_CP="${TRAIN_CP:-4}" # Split the 139072-token context across 4 ranks.

# Bound concurrent sandbox sessions and configure the model name sent by Claude.
CONCURRENCY="${CONCURRENCY:-256}"
NUM_AGENT_WORKERS="${NUM_AGENT_WORKERS:-32}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3.5-9B}"
TOOL_PARSER="${TOOL_PARSER:-qwen3_coder}"
# Select how incomplete episodes and stored trajectories enter training.
MASK_UNFINISHED_EPISODE="${MASK_UNFINISHED_EPISODE:-True}"
TRAJECTORY_SELECTION="${TRAJECTORY_SELECTION:-longest}"
ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.6}"

# Use GRPO with the configured KL reward/loss settings.
ADV_ESTIMATOR="${ADV_ESTIMATOR:-grpo}"
USE_KL_IN_REWARD="${USE_KL_IN_REWARD:-False}"
KL_COEF="${KL_COEF:-0.0}"
USE_KL_LOSS="${USE_KL_LOSS:-False}"
KL_LOSS_COEF="${KL_LOSS_COEF:-0.0}"
# Set asymmetric PPO clipping and the actor learning rate.
CLIP_RATIO_LOW="${CLIP_RATIO_LOW:-0.2}"
CLIP_RATIO_HIGH="${CLIP_RATIO_HIGH:-0.28}"
CLIP_RATIO_C="${CLIP_RATIO_C:-10.0}"
ACTOR_LR="${ACTOR_LR:-1e-6}"
# Choose the rollout correction path and its importance-sampling controls.
BYPASS_MODE="${BYPASS_MODE:-True}"
BYPASS_LOSS_TYPE="${BYPASS_LOSS_TYPE:-ppo_clip}"
ROLLOUT_IS="${ROLLOUT_IS:-null}"
ROLLOUT_IS_THRESHOLD="${ROLLOUT_IS_THRESHOLD:-2.0}"
ROLLOUT_IS_BATCH_NORMALIZE="${ROLLOUT_IS_BATCH_NORMALIZE:-False}"
# Configure rejection sampling and token-loss reduction.
ROLLOUT_RS="${ROLLOUT_RS:-null}"
ROLLOUT_RS_THRESHOLD="${ROLLOUT_RS_THRESHOLD:-null}"
LOSS_AGG_MODE="${LOSS_AGG_MODE:-seq-mean-token-mean}"
LOSS_MODE="${LOSS_MODE:-vanilla}"

# Stop at the step/epoch limit and save or validate at these intervals.
TOTAL_EPOCHS="${TOTAL_EPOCHS:-10}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-10}"
SAVE_FREQ="${SAVE_FREQ:-10}"
TEST_FREQ="${TEST_FREQ:-10}"

# Divide long-context token budgets by the context-parallel factor.
ACTOR_PPO_MAX_TOKEN_LEN=$((MAX_MODEL_LEN / TRAIN_CP))
LOG_PROB_MAX_TOKEN_LEN=$((MAX_MODEL_LEN / TRAIN_CP))
TOTAL_NPUS=$((NNODES * NGPUS_PER_NODE))
TRAIN_MODEL_PARALLEL_SIZE=$((TRAIN_TP * TRAIN_PP * TRAIN_CP))
ROLLOUT_NPUS=$((ROLLOUT_NNODES * ROLLOUT_NGPUS_PER_NODE))
set +a

# Build one native verl command. Argument groups below configure data/vLLM,
# Uni-Agent sessions, GRPO loss, Megatron parallelism, then trainer outputs.
# "$@" stays last so callers can override the recipe profile.
run_training() {

if (( TOTAL_NPUS != PHYSICAL_NPUS )); then
    echo "Colocated trainer and rollout request ${TOTAL_NPUS} NPUs, but PHYSICAL_NPUS=${PHYSICAL_NPUS}" >&2
    exit 1
fi
# Model-parallel groups must partition the available training ranks.
if (( TOTAL_NPUS % TRAIN_MODEL_PARALLEL_SIZE != 0 )); then
    echo "Total NPUs (${TOTAL_NPUS}) must be divisible by TP*PP*CP (${TRAIN_MODEL_PARALLEL_SIZE})" >&2
    exit 1
fi
if (( ROLLOUT_NPUS % ROLLOUT_TP != 0 )); then
    echo "Rollout NPUs (${ROLLOUT_NPUS}) must be divisible by ROLLOUT_TP (${ROLLOUT_TP})" >&2
    exit 1
fi
# PPO minibatches must partition the prompt batch.
if (( TRAIN_PROMPT_BSZ % PPO_MINI_BATCH_SIZE != 0 )); then
    echo "TRAIN_PROMPT_BSZ (${TRAIN_PROMPT_BSZ}) must be divisible by PPO_MINI_BATCH_SIZE (${PPO_MINI_BATCH_SIZE})" >&2
    exit 1
fi
[[ -r "$TASK_CONFIG" ]] || { echo 'TASK_CONFIG is unreadable' >&2; exit 2; }
local -a training_command=(
    # Use the Megatron trainer with colocated asynchronous rollout workers.
    python3 -m verl.trainer.main_ppo
    --config-name=ppo_megatron_trainer
    trainer.use_v1=True
    trainer.v1.trainer_mode=colocate_async
    # Set warmup batches, transfer-queue metrics and the Ascend device.
    trainer.v1.colocate_async.num_warmup_batches="${NUM_WARMUP_BATCHES}"
    transfer_queue.enable=True
    transfer_queue.metrics.enabled=True
    trainer.device=npu
    # Load the model and allow extra time for distributed initialization.
    actor_rollout_ref.nccl_timeout=9600
    actor_rollout_ref.hybrid_engine=True
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.model.use_remove_padding=True
    # Set the model context window and the two dataset inputs.
    +actor_rollout_ref.model.override_config.model_config.max_position_embeddings="${MAX_MODEL_LEN}"
    "data.train_files=['${TRAIN_FILE}']"
    "data.val_files=['${TEST_FILE}']"
    data.prompt_key=prompt
    # Preserve chat records and load data in the submitting process.
    data.truncation=error
    data.return_raw_chat=True
    data.trust_remote_code=True
    data.dataloader_num_workers=0
    # Reject overlong prompts and set the input batch size.
    data.filter_overlong_prompts=True
    data.max_prompt_length="${MAX_PROMPT_LENGTH}"
    data.max_response_length="${MAX_RESPONSE_LENGTH}"
    data.train_batch_size="${TRAIN_PROMPT_BSZ}"
    # Generate multiple responses per prompt with asynchronous vLLM.
    data.gen_batch_size="${TRAIN_PROMPT_BSZ}"
    actor_rollout_ref.rollout.n="${N_RESP_PER_PROMPT}"
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.mode=async
    # Allocate rollout ranks, tensor parallelism and the memory budget.
    actor_rollout_ref.rollout.nnodes="${ROLLOUT_NNODES}"
    actor_rollout_ref.rollout.n_gpus_per_node="${ROLLOUT_NGPUS_PER_NODE}"
    actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}"
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEMORY_UTILIZATION}"
    # Reserve token capacity for the full prompt and response.
    actor_rollout_ref.rollout.prompt_length="${MAX_PROMPT_LENGTH}"
    actor_rollout_ref.rollout.response_length="${MAX_RESPONSE_LENGTH}"
    actor_rollout_ref.rollout.max_model_len="${MAX_MODEL_LEN}"
    actor_rollout_ref.rollout.max_num_batched_tokens="${MAX_NUM_BATCHED_TOKENS}"
    # Allow chunked prefill and release rollout memory between workload phases.
    actor_rollout_ref.rollout.disable_log_stats=False
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    +actor_rollout_ref.rollout.enable_sleep_mode=True
    actor_rollout_ref.rollout.free_cache_engine=True
    # Batch log-probability calculation dynamically and set training sampling.
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${LOG_PROB_MAX_TOKEN_LEN}"
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.top_p=1.0
    # Validation has separate top-p and top-k sampling settings.
    actor_rollout_ref.rollout.top_k=-1
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95
    actor_rollout_ref.rollout.val_kwargs.top_k=-1
    # Sample one validation response and transfer model weights through NCCL.
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    actor_rollout_ref.rollout.val_kwargs.n=1
    actor_rollout_ref.rollout.checkpoint_engine.backend=nccl
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=2048
    # Enable multi-turn agent calls and select the tool parser and worker count.
    actor_rollout_ref.rollout.multi_turn.enable=True
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1
    ++actor_rollout_ref.rollout.multi_turn.format="${TOOL_PARSER}"
    actor_rollout_ref.rollout.agent.num_workers="${NUM_AGENT_WORKERS}"
    # Use the native agent loop with the VPN framework and its Gateway pool.
    ++actor_rollout_ref.rollout.agent.agent_loop_manager_class=uni_agent.framework.entry.AgentFrameworkRolloutAdapter
    ++actor_rollout_ref.rollout.custom.agent_framework.framework_class_fqn=framework.VPNFramework
    ++actor_rollout_ref.rollout.custom.agent_framework.gateway_count="${GATEWAY_COUNT}"
    ++actor_rollout_ref.rollout.custom.agent_framework.log_dir="${AGENT_LOG_DIR}"
    # Dispatch the native task runner as Ray tasks with bounded concurrency.
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_fqn=uni_agent.framework.task_runner.run_task
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.dispatch_mode=ray_task
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.max_concurrent_sessions="${CONCURRENCY}"
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.trajectory_selection="${TRAJECTORY_SELECTION}"
    # Pass the task file, model name and reward reporting settings to runners.
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.task_config_path="${TASK_CONFIG}"
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.model_name="${SERVED_MODEL_NAME}"
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.report_reward=True
    ++actor_rollout_ref.rollout.custom.agent_framework.mask_unfinished_episode="${MASK_UNFINISHED_EPISODE}"
    # Configure vLLM graph execution, recurrent-state cache and Ascend CPU binding.
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode="FULL_DECODE_ONLY"'
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mamba_cache_mode=align
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.enable_cpu_binding=true
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.enabled=true
    # Select GRPO and configure filtering of generated groups.
    +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=false
    algorithm.adv_estimator="${ADV_ESTIMATOR}"
    algorithm.filter_groups.enable="${FILTER_GROUPS_ENABLE}"
    algorithm.filter_groups.metric=acc
    # Limit queued generation batches and set KL reward and correction modes.
    algorithm.filter_groups.max_inflight_gen_batches=1
    algorithm.use_kl_in_reward="${USE_KL_IN_REWARD}"
    algorithm.kl_ctrl.kl_coef="${KL_COEF}"
    algorithm.rollout_correction.bypass_mode="${BYPASS_MODE}"
    # Set importance-sampling controls and the rejection-sampling mode.
    algorithm.rollout_correction.rollout_is="${ROLLOUT_IS}"
    algorithm.rollout_correction.rollout_is_threshold="${ROLLOUT_IS_THRESHOLD}"
    algorithm.rollout_correction.rollout_is_batch_normalize="${ROLLOUT_IS_BATCH_NORMALIZE}"
    algorithm.rollout_correction.rollout_rs="${ROLLOUT_RS}"
    # Choose correction thresholds, policy loss and checkpoint strictness.
    algorithm.rollout_correction.rollout_rs_threshold="${ROLLOUT_RS_THRESHOLD}"
    algorithm.rollout_correction.loss_type="${BYPASS_LOSS_TYPE}"
    actor_rollout_ref.actor.checkpoint.strict=False
    actor_rollout_ref.actor.policy_loss.loss_mode="${LOSS_MODE}"
    # Pass the same importance-sampling controls to the actor loss.
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.bypass_mode="${BYPASS_MODE}"
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is="${ROLLOUT_IS}"
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_threshold="${ROLLOUT_IS_THRESHOLD}"
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_batch_normalize="${ROLLOUT_IS_BATCH_NORMALIZE}"
    # Complete the actor correction settings and enable or disable KL loss.
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_rs="${ROLLOUT_RS}"
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_rs_threshold="${ROLLOUT_RS_THRESHOLD}"
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type="${BYPASS_LOSS_TYPE}"
    actor_rollout_ref.actor.use_kl_loss="${USE_KL_LOSS}"
    # Set KL loss strength and asymmetric PPO clipping bounds.
    actor_rollout_ref.actor.kl_loss_coef="${KL_LOSS_COEF}"
    actor_rollout_ref.actor.clip_ratio_low="${CLIP_RATIO_LOW}"
    actor_rollout_ref.actor.clip_ratio_high="${CLIP_RATIO_HIGH}"
    actor_rollout_ref.actor.clip_ratio_c="${CLIP_RATIO_C}"
    # Disable entropy regularization and select loss aggregation and dynamic batching.
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=False
    actor_rollout_ref.actor.loss_agg_mode="${LOSS_AGG_MODE}"
    actor_rollout_ref.actor.use_dynamic_bsz=True
    # Set PPO minibatches, token budgets and optimizer gradient precision.
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}"
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${ACTOR_PPO_MAX_TOKEN_LEN}"
    actor_rollout_ref.actor.optim.use_precision_aware_optimizer=True
    actor_rollout_ref.actor.optim.main_grads_dtype=bf16
    # Configure gradient reduction, learning rate and weight decay.
    '+actor_rollout_ref.actor.megatron.override_ddp_config={grad_reduce_in_fp32: false, overlap_grad_reduce: true, bucket_size: 50000000}'
    actor_rollout_ref.actor.optim.lr="${ACTOR_LR}"
    actor_rollout_ref.actor.optim.lr_decay_style=constant
    actor_rollout_ref.actor.optim.weight_decay=0.1
    # Offload optimizer state and overlap host/device transfers.
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_offload_fraction=1.0
    +actor_rollout_ref.actor.optim.override_optimizer_config.overlap_cpu_optimizer_d2h_h2d=True
    +actor_rollout_ref.actor.optim.override_optimizer_config.use_precision_aware_optimizer=True
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_cpu_offload=True
    # Enable mbridge and offload actor parameters and optimizer state.
    actor_rollout_ref.actor.megatron.use_mbridge=True
    actor_rollout_ref.actor.megatron.use_dist_checkpointing=False
    actor_rollout_ref.actor.megatron.param_offload=True
    actor_rollout_ref.actor.megatron.optimizer_offload=True
    # Partition the actor across tensor, pipeline and context parallel ranks.
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size="${TRAIN_TP}"
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size="${TRAIN_PP}"
    actor_rollout_ref.actor.megatron.context_parallel_size="${TRAIN_CP}"
    actor_rollout_ref.actor.megatron.use_remove_padding=True
    # Set sequence padding and the Ascend attention and recurrent kernels.
    actor_rollout_ref.actor.megatron.pad_bshd_to_minibatch_max=True
    ++actor_rollout_ref.actor.megatron.override_transformer_config.attention_backend=auto
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_flash_attn=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_ascend_gdn=True
    # Configure normalization and full-layer activation recomputation.
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_naive_l2norm=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1
    # Batch reference log probabilities and offload reference parameters.
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${LOG_PROB_MAX_TOKEN_LEN}"
    actor_rollout_ref.ref.megatron.param_offload=True
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size="${TRAIN_TP}"
    # Complete reference parallelism and select the reward manager.
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size="${TRAIN_PP}"
    actor_rollout_ref.ref.megatron.context_parallel_size="${TRAIN_CP}"
    actor_rollout_ref.ref.megatron.use_remove_padding=True
    reward.reward_manager.name=dapo
    # Read native runner rewards and name the logging project.
    reward.custom_reward_function.path=pkg://uni_agent.framework.task_runner
    reward.custom_reward_function.name=score_from_runner_result
    'trainer.logger=["console"]'
    trainer.project_name="${PROJECT_NAME}"
    # Set the experiment name and validation/checkpoint intervals.
    trainer.experiment_name="${EXP_NAME}"
    trainer.val_before_train=False
    trainer.save_freq="${SAVE_FREQ}"
    trainer.test_freq="${TEST_FREQ}"
    # Set the epoch limit, resume behavior and checkpoint directory.
    trainer.total_epochs="${TOTAL_EPOCHS}"
    trainer.resume_mode=auto
    trainer.log_val_generations=10
    trainer.default_local_dir="${CKPTS_DIR}"
    # Store rollout records and set the cluster size and step limit.
    trainer.rollout_data_dir="${ROLLOUT_DATA_DIR}"
    trainer.nnodes="${NNODES}"
    trainer.n_gpus_per_node="${NGPUS_PER_NODE}"
    trainer.total_training_steps="${TOTAL_TRAINING_STEPS}"
    # Pass public runtime settings, then caller overrides.
    "${RUNTIME_OVERRIDES[@]}"
    "$@"
)
if [[ "${TRAINING_DRY_RUN:-false}" == true ]]; then
    printf '%q ' "${training_command[@]}"; printf '\n'
else
    "${training_command[@]}"
fi
}

# Dry-run prints the command without starting Ray or opening SSH connections.
if [[ "${1:-}" == --dry-run ]]; then
    shift
    export TRAINING_DRY_RUN=true
    runtime_args="$(python3 "$ROOT/runtime.py" runtime-overrides)"
    mapfile -t RUNTIME_OVERRIDES <<< "$runtime_args"
    run_training ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.session_timeout_seconds=7500 "$@"
    exit
fi
: "${VC_WORKER_HOSTS:?Comma-separated head and worker hosts}" "${VC_TASK_INDEX:?Node index: 0 or 1}"
IFS=, read -ra hosts <<< "$VC_WORKER_HOSTS"
[[ ${#hosts[@]} == 2 && "$VC_TASK_INDEX" =~ ^[01]$ && -n ${hosts[0]} && -n ${hosts[1]} ]] || { echo 'Expected two workers and index 0 or 1' >&2; exit 2; }

# The API and guest client proxy use separate loopback ports on each node.
export API_PORT="${API_PORT:-9191}" PROXY_PORT="${PROXY_PORT:-9192}"
# Point the SDK at the local forward instead of the remote sandbox service.
export E2B_API_URL="http://127.0.0.1:$API_PORT" E2B_SANDBOX_URL="http://127.0.0.1:$PROXY_PORT"
export E2B_DOMAIN="${E2B_DOMAIN:-e2b.app}" E2B_DEBUG=false
: "${RELAY_TARGET:?Set user@relay-host}" "${SANDBOX_HOST:?Set sandbox host as reached by relay}"
# Re-enter under the API tunnel owner; _train prevents recursive forwarding.
if [[ "${1:-}" != _train ]]; then
    # Deploy this version before opening tunnels; Ray workers inherit its remote path.
    RELAY_NETWORK_SCRIPT="$(python3 "$ROOT/../relay/network.py" deploy)"
    export RELAY_NETWORK_SCRIPT
    exec python3 "$ROOT/../relay/network.py" api bash "$ROOT/launch.sh" _train "$@"
fi
shift
export RELAY_NETWORK_SCRIPT="$deployed_relay_script"
: "${E2B_API_KEY:?Inject E2B_API_KEY}"
# Validate dependencies and dataset bindings after the API forward becomes ready.
python3 "$ROOT/runtime.py" preflight
export NO_PROXY="127.0.0.1,localhost,$VC_WORKER_HOSTS" no_proxy="127.0.0.1,localhost,$VC_WORKER_HOSTS"
mkdir -p "$ROOT/logs_reproduce"
exec > >(tee "$ROOT/logs_reproduce/${EXP_NAME}.node${VC_TASK_INDEX}.log") 2>&1

# Choose the training-network interface for Ray and collective communication.
export LOCAL_IP="${LOCAL_IP:-$(hostname -I | awk '{print $1}')}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$(python3 -c 'import os,psutil,socket; ip=os.environ["LOCAL_IP"]; print(next(iface for iface,addrs in psutil.net_if_addrs().items() for addr in addrs if addr.family==socket.AF_INET and addr.address==ip))')}"
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES="${RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES:-true}"
# Expose all sixteen NPUs to this node before Ray registers its resources.
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export VLLM_ASCEND_ENABLE_NZ="${VLLM_ASCEND_ENABLE_NZ:-0}"
export VLLM_ALL2ALL_BACKEND="${VLLM_ALL2ALL_BACKEND:-flashinfer_all2allv}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
export VLLM_ASCEND_TASK_QUEUE_ENABLE="${VLLM_ASCEND_TASK_QUEUE_ENABLE:-1}"
export ASCEND_LAUNCH_BLOCKING="${ASCEND_LAUNCH_BLOCKING:-0}"
# Allow long collective setup and execution during distributed model initialization.
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-7200}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-7200}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
export HCCL_ASYNC_ERROR_HANDLING="${HCCL_ASYNC_ERROR_HANDLING:-0}"
# Keep communication timeouts and port ranges explicit for the training network.
export GLOO_CONNECT_TIMEOUT="${GLOO_CONNECT_TIMEOUT:-7200}"
export HCCL_IF_BASE_PORT="${HCCL_IF_BASE_PORT:-50000}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-60000-60050}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61050}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-100}"
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-1}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-max_split_size_mb:2048}"
# Allow long model calls and send process output directly to the launch log.
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-3600}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export SWE_REX_LOG_STREAM_LEVEL="${SWE_REX_LOG_STREAM_LEVEL:-ERROR}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-$GLOO_SOCKET_IFNAME}"

# Register each node once; the experiment platform owns worker cleanup.
HEAD_HOST="${VC_WORKER_HOSTS%%,*}"
export RAY_INIT_ADDRESS=auto RAY_ADDRESS="$HEAD_HOST:6766"
# Stop this node's Ray service when its launcher exits.
cleanup() { ray stop >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [[ "$VC_TASK_INDEX" == 0 ]]; then
    ray start --head --port=6766 --dashboard-port=8260 --dashboard-host=127.0.0.1 \
        --node-ip-address="$HEAD_HOST" --resources="{\"NPU\":$NGPUS_PER_NODE}"
    sleep 10
else
    ray start --address="$RAY_ADDRESS" --node-ip-address="$LOCAL_IP" \
        --resources="{\"NPU\":$NGPUS_PER_NODE}"
    sleep 5
fi
ray status --address="$RAY_ADDRESS"

# Only the head runs the trainer; workers wait for platform cleanup.
if [[ "$VC_TASK_INDEX" == 0 ]]; then
    runtime_args="$(python3 "$ROOT/runtime.py" runtime-overrides)"
    mapfile -t RUNTIME_OVERRIDES <<< "$runtime_args"
    run_training ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.session_timeout_seconds=7500 "$@"
else
    sleep infinity
fi
