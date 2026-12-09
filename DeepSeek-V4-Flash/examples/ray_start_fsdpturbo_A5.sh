# fsdpturbo的环境安装遵循VeRL主线上的安装流程，然后 git clone https://gitcode.com/Ascend/FSDPTurbo.git

#!/usr/bin/env bash
# Prepared only: start after confirming exclusive machine allocation.
# No automatic ray stop: do not interrupt an existing cluster.
SELF_SCRIPT=$(readlink -f "$0") || exit 1

# Disable transparent huge pages only for this process tree.
# HP会尝试使用更大的内存页；禁用它通常是为了减少大页分配、整理造成的延迟波动。
if [[ "${_VERL_THP_DISABLED:-0}" != "1" ]]; then
    exec python3 - "$SELF_SCRIPT" "$@" <<'THP_PY'
import ctypes
import os
import sys

libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(41, 1, 0, 0, 0) != 0:  # PR_SET_THP_DISABLE
    err = ctypes.get_errno()
    raise OSError(err, os.strerror(err))
os.environ["_VERL_THP_DISABLED"] = "1"
os.execvp("bash", ["bash", *sys.argv[1:]])
THP_PY
fi
unset _VERL_THP_DISABLED

# 将每个进程的OpenMP默认并行线程数设为8，用于部分CPU算子，减少多rank同时启动大量CPU线程造成的争抢。
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OMP_PROC_BIND=false
export PYTHONUNBUFFERED=1
export ASCEND_LAUNCH_BLOCKING=0
WRAPPER_STARTED_NS=$(date +%s%N)

# CANN env
CANN_DIR=/usr/local/Ascend
source $CANN_DIR/ascend-toolkit/set_env.sh
source $CANN_DIR/nnal/atb/set_env.sh --cxx_abi=1

export DEVICE=npu
export LOG_DIR=${LOG_DIR:-/mnt/log/$(date -u -d "+8 hours" +%Y%m%d_%H%M%S)}
# Each node creates this module before Ray starts; no shared filesystem required.
MODEL_MODULE_DIR="/tmp/model_modules"
mkdir -p "$MODEL_MODULE_DIR" || exit 1
cat >"$MODEL_MODULE_DIR/register_deepseek_v4.py" <<'MODEL_PY'
from fsdp_turbo.models.deepseek.deepseek_v4.modeling import DeepseekV4ForCausalLM
from fsdp_turbo.models.utils import register_model
from transformers.conversion_mapping import get_checkpoint_conversion_mapping, register_checkpoint_conversion_mapping

register_model("deepseek_v4")(DeepseekV4ForCausalLM)
mapping = get_checkpoint_conversion_mapping("deepseek_v4")
if not mapping:
    raise RuntimeError("DeepSeek V4 checkpoint conversion rules are unavailable.")
register_checkpoint_conversion_mapping(DeepseekV4ForCausalLM.__name__, mapping, overwrite=True)
MODEL_PY
export PYTHONPATH="$MODEL_MODULE_DIR:${PYTHONPATH:-}"
ulimit -l unlimited || exit 1

export TRANSFORMERS_VERBOSITY=error
export VLLM_ASCEND_TASK_QUEUE_ENABLE=1

export CUDA_DEVICE_MAX_CONNECTIONS=1
export VLLM_USE_V1=1
export VLLM_VERSION=0.30.0
export PYTORCH_NPU_ALLOC_CONF="max_split_size_mb:512"

export RAY_memory_usage_threshold=0.98
export CPU_AFFINITY_CONF=1
export HYDRA_FULL_ERROR=1
export ASCEND_GLOBAL_LOG_LEVEL=2

# 修改为真实需要运行的路径
export PYTHONPATH=/vllm-ascend:${PYTHONPATH}
export PYTHONPATH=/verl:${PYTHONPATH}
export PYTHONPATH=/FSDPTurbo:${PYTHONPATH}

export VERL_DIST_TIMEOUT_SECONDS=7200
export HCCL_CONNECT_TIMEOUT=1500
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1


# 修改为当前需要跑的用例路径 和verl
cd /verl || exit 1
DEFAULT_SH=/train_deepseek_v4_grpo_fsdpturbo_vllm_A5.sh
echo "Use $DEFAULT_SH"

ulimit -n 65536 || exit 1

NNODES=2
NPUS_PER_NODE=8
# Head: 177.42.21.1 (172.27.9.101); worker: 177.42.26.1 (172.27.9.106).
MASTER_ADDR=""
export RAY_ADDRESS="$MASTER_ADDR:6766"
# 修改为当前节点的通信网卡
SOCKET_IFNAME=""
export HCCL_SOCKET_IFNAME=""
export GLOO_SOCKET_IFNAME=""
# 获取当前IP
CURRENT_IP=$(ifconfig $SOCKET_IFNAME | grep -Eo 'inet (addr:)?([0-9]{1,3}\.){3}[0-9]{1,3}' | awk '{print $NF}')
if [ "$MASTER_ADDR" = "$CURRENT_IP" ]; then
# 主节点启动
ray start --head --port 6766 --dashboard-host=$MASTER_ADDR --node-ip-address=$CURRENT_IP --dashboard-port=8260 --resources='{"NPU": '$NPUS_PER_NODE'}' || exit $?

while true; do
    ray_status_output=$(ray status)
    npu_count=$(echo "$ray_status_output" | grep -oP '(?<=/)\d+\.\d+(?=\s*NPU)' | head -n 1)
    npu_count_int=$(echo "$npu_count" | awk '{print int($1)}')
    device_count=$((npu_count_int / $NPUS_PER_NODE))

    # 判断device_count 是否与 NNODES 相等
    if [ "$device_count" -eq "$NNODES" ]; then
        echo "Ray cluster is ready with $device_count devices (from $npu_count NPU resources), starting Python script."
        ray status
        mkdir -p "$LOG_DIR" || exit 1
        export LOG_DIR
        cp -- "$0" "$DEFAULT_SH" "$LOG_DIR/"
        bash "$DEFAULT_SH" "$@" 2>&1 | tee "$LOG_DIR/train.log"
        train_status=${PIPESTATUS[0]}
        if [ "$train_status" -ne 0 ]; then exit "$train_status"; fi
        break
    else
        echo "Waiting for Ray to allocate $NNODES devices. Current device count: $device_count"
        sleep 5
    fi
done
else
# 子节点尝试往主节点注册 ray 直到成功
while true; do
    # 尝试连接 ray 集群
    ray start --address="$MASTER_ADDR:6766" --resources='{"NPU": '$NPUS_PER_NODE'}' --node-ip-address=$CURRENT_IP

    # 检查连接是否成功
    ray status
    if [ $? -eq 0 ]; then
        echo "Successfully connected to the Ray cluster!"
        break
    else
        echo "Failed to connect to the Ray cluster. Retrying in 5 seconds..."
        sleep 5
    fi
done
fi
