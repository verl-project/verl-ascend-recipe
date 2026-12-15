#!/usr/bin/env bash
# Run inside one container per node. No host discovery or device management.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
export HY4_TOP64_RUN=$(dirname "$here")
action=${1:-help}
case "$action" in
    prepare|ray|train|config) ;;
    *) echo "Usage: bash $0 {prepare|ray|train|config}"; exit 2 ;;
esac
: "${NODE_IPS:?four space-separated IPv4 addresses}" "${NODE_RANK:?0..3}" "${IFACE:?network interface}"
: "${RUN_ID:?fresh run name}" "${OUTPUT_ROOT:?shared directory}" "${LOCAL_CKPT_ROOT:?per-host disk}"
: "${MODEL_PATH:?model directory}" "${TRAIN_FILE:?train parquet}" "${VAL_FILE:?validation parquet}"
[[ $NODE_RANK =~ ^[0-3]$ && $RUN_ID =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$ ]]
read -r -a nodes <<< "$NODE_IPS"
[[ ${#nodes[@]} == 4 ]]
export HY4_TOP64_HEAD="${nodes[0]}" HY4_TOP64_NODES="${nodes[*]}"
export HY4_TOP64_OUT="$OUTPUT_ROOT/$RUN_ID" HY4_TOP64_LOCAL="/tmp/hy4-$RUN_ID"
export HY4_TOP64_RL_EVIDENCE="$HY4_TOP64_OUT/evidence"
export MODEL_PATH TRAIN_FILE VAL_FILE LOCAL_CKPT_ROOT
if [[ $action == prepare || $action == train ]]; then [[ $NODE_RANK == 0 ]]; fi
python -I "$here/preflight.py" "$action"
if [[ $action == prepare ]]; then exit 0; fi
if [[ $action == config ]]; then
    export ASCEND_VISIBLE_DEVICES=void TORCH_DEVICE_BACKEND_AUTOLOAD=0
fi
if [[ -n ${HY4_ACTIVATE:-} ]]; then
    set +u
    source "$HY4_ACTIVATE"
    set -u
fi
export PYTHONPATH="$HY4_TOP64_RUN/runtime${PYTHONPATH:+:$PYTHONPATH}"
export HCCL_IF_IP="${nodes[NODE_RANK]}" VLLM_HOST_IP="${nodes[NODE_RANK]}"
export GLOO_SOCKET_IFNAME="$IFACE" HCCL_SOCKET_IFNAME="$IFACE" IP_SOCKET_IFNAME="$IFACE"
export HCCL_OP_EXPANSION_MODE=AIV HCCL_CONNECT_TIMEOUT=600 HCCL_EXEC_TIMEOUT=900
export HCCL_HOST_SOCKET_PORT_RANGE=55400-55499 HCCL_NPU_SOCKET_PORT_RANGE=55500-55599
export HCCL_DETERMINISTIC=true CLOSE_MATMUL_K_SHIFT=1 VERL_DISABLE_FLASH_ATTN_CE=1
export CUDA_DEVICE_MAX_CONNECTIONS=1 OMP_NUM_THREADS=4 HYDRA_FULL_ERROR=1
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1 RAY_DEDUP_LOGS=0
export RAY_enable_worker_prestart=0 RAY_prestart_worker_first_driver=0
export VLLM_ALLREDUCE_USE_SYMM_MEM=0 VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_USE_V2_MODEL_RUNNER=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export VLLM_CACHE_ROOT="$HY4_TOP64_LOCAL/vllm" TRITON_CACHE_DIR="$HY4_TOP64_LOCAL/triton"
export RAY_TMPDIR=/tmp/hr2 XDG_CACHE_HOME="$HY4_TOP64_LOCAL/cache"
export TORCH_EXTENSIONS_DIR="$HY4_TOP64_LOCAL/torch-ext" HF_HOME="$HY4_TOP64_LOCAL/hf"
unset HY4_RACK11_TRIAL HY4_TOP32_NATIVE_FP32_CHECK HY4_TOP32_RESTORE_FP32_SINK
unset PYTORCH_NPU_ALLOC_CONF HY4_TOP32_CONSISTENCY_DIR HY4_RL_AUDIT_DIR
unset HY4_TOP32_CPU_WEIGHT_SCATTER HY4_TOP32_ROLLOUT_ALLTOALL HY4_TOP32_ACTOR_HEAD_FP32
unset HY4_TOP32_SFA_ROLLOUT_ORDER HY4_TOP32_ALIGN_MOE HY4_TOP32_ORDERED_EXPERTS_MODE
unset HY4_TOP32_ROUTED_SWIGLU_MODE HY4_TOP64_SNAPSHOT HY4_TOP64_FULL_TAPS HY4_TOP64_MEMORY_DETAIL
export HY4_TOP32_ROUTING_REPLAY=1 HY4_TOP32_SHM_CPU=1 HY4_TOP32_VISION_SP=1
export HY4_TOP32_TRIM_SHM_CPU=1 HY4_TOP32_CPU_EXPORT=1 HY4_TOP32_ALIGN_VISION=1
export HY4_TOP32_SHARED_VISION=1 HY4_TOP32_HOT_SYNC_WITNESS=1 HY4_TOP32_ALIGN_MOE_ALLGATHER=1
export HY4_TOP32_GRAPH_WEIGHT_RELOAD=1 HY4_TOP32_COLD_GLOO=1 HY4_TOP32_COLD_GLOO_BROADCAST=1
export HY4_TOP32_CHECKPOINT_INDEX_SHA256=$(sha256sum "$MODEL_PATH/model.safetensors.index.json" | cut -d ' ' -f1)
export HY4_TOP64_DUAL_GRAPH=1 HY4_TOP64_FOUR_NODE=1 HY4_TOP64_DEFER_OPTIMIZER=1
export HY4_TOP64_DISABLE_ACTIVATION_OFFLOAD=1 HY4_TOP64_FULL_WEIGHT_SLEEP=2
export HY4_TOP64_DIRECT_GLOO=1 HY4_TOP64_CPU_WEIGHT_EXPORT=1 HY4_TOP64_FAST_RETRY=1
export HY4_TOP64_LONG_REWARD=1 HY4_TOP64_KEEP_ACTOR_SINK_FP32=1 HY4_TOP64_DENSE_SWIGLU=1
export HY4_TOP64_KV_NORMALIZE=split HY4_TOP64_ROUTING_WEIGHT_STAGE=late-fp32
export HY4_TOP64_EXPECT_PROMPTS=32 HY4_TOP64_EXPECT_N=8 HY4_TOP64_EP_SCOPED_IPC=1
export HY4_TOP64_DIRECT_ACTOR_EXPORT=1 HY4_TOP64_RL_MODE=reward-long HY4_RACK11_CONSISTENCY_VARIANT=graph-small
case "$action" in
    config) exec bash "$here/train.sh" --cfg job --resolve ;;
    ray)
        mkdir -p "$LOCAL_CKPT_ROOT/$RUN_ID/checkpoints" "$HY4_TOP64_LOCAL"
        limits=(--node-ip-address="$VLLM_HOST_IP" --num-gpus=8 --resources='{"NPU":8}' --num-cpus=64
            --object-store-memory=4294967296 --node-manager-port=55052 --object-manager-port=55053
            --dashboard-agent-grpc-port=55054 --runtime-env-agent-port=55055
            --dashboard-agent-listen-port=55056 --metrics-export-port=55057 --ray-client-server-port=55058
            --min-worker-port=55070 --max-worker-port=55250 --disable-usage-stats --block)
        if [[ $NODE_RANK == 0 ]]; then
            exec ray start --head --port=55051 --include-dashboard=false "${limits[@]}"
        fi
        exec ray start --address="$HY4_TOP64_HEAD:55051" "${limits[@]}" ;;
    train)
        python - <<'PY'
import os
import ray

ray.init(address=os.environ["HY4_TOP64_HEAD"] + ":55051")
seen = {n["NodeManagerAddress"]: n["Resources"].get("NPU") for n in ray.nodes() if n["Alive"]}
if seen != dict.fromkeys(os.environ["HY4_TOP64_NODES"].split(), 8):
    raise SystemExit(f"Expected four nodes with 8 NPUs each, found {seen}")
ray.shutdown()
PY
        mkdir "$HY4_TOP64_OUT/driver-started"
        exec bash "$here/train.sh" ;;
esac
