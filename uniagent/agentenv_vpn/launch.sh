#!/usr/bin/env bash
# The native example does not start the Ascend cluster or VPN tunnels.
# This entry establishes VPN connectivity and starts the two-node Ray cluster.
set -euo pipefail
# Keep the deployed version when private settings are sourced again in _train.
deployed_relay_script=${RELAY_NETWORK_SCRIPT:-}
export ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Data preparation needs only Python and Parquet support, not training credentials.
if [[ "${1:-}" == prepare ]]; then
    shift
    exec python3 "$ROOT/preparation/prepare.py" "$@"
fi
export VPN_CONFIG="${VPN_CONFIG:-$ROOT/private/config.env}"
# Load public defaults first; private settings take precedence and are exported.
set -a
source "$ROOT/config.env.example"
source "$VPN_CONFIG"
set +a
export E2B_API_KEY="${E2B_API_KEY:-${AENV_API_KEY:-}}"
: "${E2B_API_KEY:?Set E2B_API_KEY in private/config.env}"
export REPO_ROOT="$ROOT/deps/uni-agent" TASK_CONFIG="$ROOT/task.yaml"
export VPN_KNOWN_HOSTS="${VPN_KNOWN_HOSTS:-$ROOT/private/known_hosts}"
# Import the relay module from the shared recipe directory on every worker.
export PYTHONPATH="$ROOT/../relay:$ROOT:$REPO_ROOT:$VERL_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
# Point the SDK at the local forward instead of the remote sandbox service.
export E2B_API_URL="http://127.0.0.1:$API_PORT" E2B_DEBUG=false
export E2B_SANDBOX_URL="$E2B_API_URL"
export NO_PROXY="127.0.0.1,localhost,${VC_WORKER_HOSTS:-}" no_proxy="127.0.0.1,localhost,${VC_WORKER_HOSTS:-}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
# Keep the first argument for launcher mode and pass the rest to training.
mode=${1:-train}
[[ $# == 0 ]] || shift
if [[ "$mode" == train || "$mode" == _train ]]; then
    # Both training nodes share this checkout; apply once under a file lock.
    (
        flock -x 9
        patch="$ROOT/../claude_local/claude-install.patch"
        if git -C "$REPO_ROOT" apply --reverse --check "$patch" 2>/dev/null; then
            : # Already applied.
        elif git -C "$REPO_ROOT" apply --check "$patch"; then
            git -C "$REPO_ROOT" apply "$patch"
        else
            echo "Dependency patch conflicts with the checkout: $patch" >&2
            exit 1
        fi
    ) 9>"$REPO_ROOT/.deployment-patches.lock"
fi
case "$mode" in
  # The outer process owns the API forward while _train runs the cluster setup.
  train)
    # Deploy this version before opening tunnels; Ray workers inherit its remote path.
    RELAY_NETWORK_SCRIPT="$(python3 "$ROOT/../relay/network.py" deploy)"
    export RELAY_NETWORK_SCRIPT
    exec python3 "$ROOT/../relay/network.py" api bash "$ROOT/launch.sh" _train "$@"
    ;;
  _train) export RELAY_NETWORK_SCRIPT="$deployed_relay_script" ;;
  *) echo 'Usage: bash launch.sh {train|prepare} [arguments]' >&2; exit 2 ;;
esac
# Require scheduler addresses before selecting the head and worker roles.
: "${VC_WORKER_HOSTS:?Platform must supply the two worker addresses}"
: "${VC_TASK_INDEX:?Platform must supply node index 0 or 1}"
IFS=, read -ra hosts <<< "$VC_WORKER_HOSTS"
[[ ${#hosts[@]} == "$NNODES" && "$VC_TASK_INDEX" =~ ^[01]$ ]] || { echo 'Expected two workers'; exit 2; }
[[ -f "$TRAIN_DATA" && -f "$VAL_DATA" && -d "$MODEL_PATH" ]] || { echo 'Check model and Parquet paths'; exit 2; }
[[ $(git -C "$REPO_ROOT" rev-parse HEAD) == 04d38d47b9085709c2e3700bd913020d601a82bc ]] || { echo 'Unexpected Uni-Agent revision'; exit 2; }
# Stop before cluster creation if Ray/NPU tools are missing or a Ray node already exists.
command -v ray >/dev/null
command -v npu-smi >/dev/null
if pgrep -x raylet >/dev/null; then
    echo 'A Ray cluster is already running on this node; use a fresh training container.' >&2
    exit 2
fi
# Choose the training-network interface for Ray and collective communication.
export LOCAL_IP="$(python3 -c 'import socket,sys; print(socket.gethostbyname(sys.argv[1]))' "${hosts[$VC_TASK_INDEX]}")"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$(python3 -c 'import os,psutil,socket; print(next(n for n,a in psutil.net_if_addrs().items() if any(x.family==socket.AF_INET and x.address==os.environ["LOCAL_IP"] for x in a)))')}"
export HCCL_SOCKET_IFNAME="$GLOO_SOCKET_IFNAME"
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=true
# Expose all sixteen NPUs to this node before Ray registers its resources.
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export CUDA_DEVICE_MAX_CONNECTIONS=1 VLLM_USE_V1=1 VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ASCEND_ENABLE_TOPK_OPTIMIZE=1
export TASK_QUEUE_ENABLE=1 VLLM_ASCEND_TASK_QUEUE_ENABLE=1
# Allow long collective setup and execution during distributed model initialization.
export HCCL_CONNECT_TIMEOUT=7200 HCCL_EXEC_TIMEOUT=7200 HCCL_OP_EXPANSION_MODE=AIV
export HCCL_HOST_SOCKET_PORT_RANGE=auto HCCL_NPU_SOCKET_PORT_RANGE=auto
# Set host CPU placement and allocator behavior for the Ascend workers.
export CPU_AFFINITY_CONF=1 OMP_PROC_BIND=false WANDB_MODE=disabled
export PYTORCH_NPU_ALLOC_CONF=max_split_size_mb:2048
export TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT=2400 PYTHONUNBUFFERED=1
export RAY_SUBMIT_MODE=local RAY_INIT_ADDRESS=auto RAY_ADDRESS="${hosts[0]}:$RAY_PORT"
# Keep temporary model/compiler files on local disk and persistent outputs on shared storage.
export HF_HOME="$LOCAL_RUNTIME/huggingface" TMPDIR="$LOCAL_RUNTIME/tmp"
export TRITON_CACHE_DIR="$LOCAL_RUNTIME/triton" XDG_CACHE_HOME="$LOCAL_RUNTIME/cache"
export CKPTS_DIR="$ROOT/runtime/$EXPERIMENT_NAME/checkpoints" AGENT_LOG_DIR="$ROOT/runtime/$EXPERIMENT_NAME/agents"
mkdir -p "$HF_HOME" "$TMPDIR" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME" "$AGENT_LOG_DIR"
case "$(stat -f -c %T "$LOCAL_RUNTIME")" in nfs*) echo 'LOCAL_RUNTIME must use node-local storage'; exit 2;; esac
# Stop this node's Ray service when its launcher exits.
cleanup() { ray stop >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# Start each Ray node once; the platform controls node startup and cleanup.
if [[ "$VC_TASK_INDEX" == 0 ]]; then
    echo '[info] start Ray head'
    ray start --head --port="$RAY_PORT" --dashboard-port=8261 --dashboard-host=127.0.0.1 \
        --node-ip-address="$LOCAL_IP" --resources="{\"NPU\":$N_GPUS_PER_NODE}" \
        --temp-dir="$LOCAL_RUNTIME/ray" --disable-usage-stats
    sleep 10
else
    echo "[info] join Ray head at $RAY_ADDRESS"
    ray start --address="$RAY_ADDRESS" --node-ip-address="$LOCAL_IP" \
        --resources="{\"NPU\":$N_GPUS_PER_NODE}" --disable-usage-stats
    sleep 5
fi
ray status --address="$RAY_ADDRESS"

# Append Ascend/task overrides to the native launcher; caller arguments come last.
TRAINING_OVERRIDES=(
    trainer.device=npu
    trainer.v1.colocate_async.num_warmup_batches=1
    actor_rollout_ref.hybrid_engine=True
    actor_rollout_ref.model.use_remove_padding=True
    +actor_rollout_ref.model.override_config.model_config.max_position_embeddings=139072
    # Keep long-context data limits consistent with the selected model window.
    data.truncation=error
    data.gen_batch_size=32
    ++actor_rollout_ref.rollout.enable_sleep_mode=True
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    # Use sampled validation and the Ascend rollout execution settings.
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=false
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.enabled=true
    # Disable batch filtering and set the profile's rollout correction controls.
    algorithm.filter_groups.enable=False
    algorithm.filter_groups.metric=acc
    algorithm.rollout_correction.rollout_is=null
    algorithm.rollout_correction.rollout_is_threshold=2.0
    algorithm.rollout_correction.rollout_is_batch_normalize=False
    # Keep rejection sampling disabled and use PPO clipping for correction.
    algorithm.rollout_correction.rollout_rs=null
    algorithm.rollout_correction.rollout_rs_threshold=null
    algorithm.rollout_correction.loss_type=ppo_clip
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.bypass_mode=True
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is=null
    # Match the actor loss correction values to the algorithm-level settings.
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_threshold=2.0
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_batch_normalize=False
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_rs=null
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_rs_threshold=null
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type=ppo_clip
    # Configure optimizer precision and gradient communication for the actor.
    actor_rollout_ref.actor.optim.use_precision_aware_optimizer=True
    actor_rollout_ref.actor.optim.main_grads_dtype=bf16
    +actor_rollout_ref.actor.megatron.override_ddp_config.overlap_grad_reduce=true
    +actor_rollout_ref.actor.megatron.override_ddp_config.bucket_size=50000000
    actor_rollout_ref.actor.megatron.use_dist_checkpointing=False
    # Remove padding and enable the Ascend transformer implementation.
    actor_rollout_ref.actor.megatron.use_remove_padding=True
    actor_rollout_ref.actor.megatron.pad_bshd_to_minibatch_max=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_ascend_gdn=True
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.megatron.use_remove_padding=True
    # Choose the saved trajectory and the trainer's resume/output behavior.
    +actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.trajectory_selection=longest
    trainer.resume_mode=auto
    trainer.log_val_generations=10
    "trainer.rollout_data_dir=$ROOT/artifacts/rollouts/$EXPERIMENT_NAME"
    "hydra.run.dir=$ROOT/artifacts/hydra/$EXPERIMENT_NAME"
)

# Only the head launches training; workers wait for platform cleanup.
if [[ "$VC_TASK_INDEX" == 0 ]]; then
    echo '[info] launch training on head'
    # Pass public settings to ray.init; each worker reads its own private config.
    runtime_args="$(python3 "$ROOT/runtime.py")"
    mapfile -t RUNTIME_OVERRIDES <<< "$runtime_args"
    export RAY_SUBMIT_MODE=local
    bash "$REPO_ROOT/examples/mini_swe_agent/run_train.sh" \
        "${TRAINING_OVERRIDES[@]}" \
        "${RUNTIME_OVERRIDES[@]}" \
        ++actor_rollout_ref.rollout.custom.agent_framework.framework_class_fqn=framework.VPNFramework \
        "$@"

else
    echo '[info] worker node: keep container alive'
    sleep infinity
fi
