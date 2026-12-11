#!/usr/bin/env bash
set -eo pipefail

here=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$here/../.." && pwd)
PR=$R/verl
RECIPE=$PR/examples/ascend_extras/grpo_trainer/run_deepseek_v4_1_flash_fsdp_turbo.sh

# ---- 机器环境：python 3.11.18 / CANN / ATB ----
export PATH=/usr/local/python3.11.18/bin:$PATH
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ATB_HOME_PATH=/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1
export LD_LIBRARY_PATH=$ATB_HOME_PATH/lib:${LD_LIBRARY_PATH:-}

# ---- 机器环境：临时目录（根盘小，训练期临时/编译缓存全落本机 /dev/shm）----
export TMPDIR=${TMPDIR:-/dev/shm/m00899630/tmp}
export RAY_TMPDIR=${RAY_TMPDIR:-/dev/shm/m00899630/ray_tmp}
mkdir -p "$TMPDIR" "$RAY_TMPDIR" 2>/dev/null || true

# ---- 机器网络：LOCAL_IP + 网卡，注入给 example（ray --node-ip-address /
#      HCCL/Gloo 用）。example 不做任何 IP/网卡探测，只消费这里导出的：
#      LOCAL_IP / NIC / GLOO_SOCKET_IFNAME / HCCL_SOCKET_IFNAME / HCCL_IF_IP ----
LOCAL_IP=${LOCAL_IP:-$(hostname -I 2>/dev/null | awk '{print $1}')}
if [ -z "${LOCAL_IP}" ]; then
    echo "ERROR: no host IPv4 from hostname -I: [$(hostname -I 2>&1)]" >&2
    exit 60
fi
export LOCAL_IP
if [ -z "${NIC:-}" ]; then
    NIC=$(python3 -c 'import os, socket, psutil
ip = os.environ["LOCAL_IP"]
print(next(n for n, a in psutil.net_if_addrs().items()
           for x in a if x.family == socket.AF_INET and x.address == ip))
' 2>/dev/null || true)
fi
NIC=${NIC:-$(ls /sys/class/net | grep -vx lo | head -1)}
export NIC
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$NIC}
export HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-$NIC}
export HCCL_IF_IP=${HCCL_IF_IP:-$LOCAL_IP}

# ---- 机器环境：HF/XDG 缓存落 /efs_rl（沿用旧 env 脚本；默认 ~/.cache 会写根盘）----
export MY_ENV_CACHE_ROOT=${MY_ENV_CACHE_ROOT:-/efs_rl/m00899630/cache}
export HF_HOME=$MY_ENV_CACHE_ROOT/huggingface
export HF_DATASETS_CACHE=$MY_ENV_CACHE_ROOT/huggingface/datasets
export HF_HUB_CACHE=$MY_ENV_CACHE_ROOT/huggingface/hub
export TRANSFORMERS_CACHE=$MY_ENV_CACHE_ROOT/huggingface/transformers
export XDG_CACHE_HOME=$MY_ENV_CACHE_ROOT/xdg
mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$XDG_CACHE_HOME" 2>/dev/null || true

# ---- 机器环境：JIT 缓存每节点本地并预置共享种子（4 机不能共享 NFS 缓存：
#      file-baton 竞争/ESTALE；种子缓存键不匹配时自动忽略，只省首次编译）----
for cand in /dev/shm/m00899630 /var/tmp/m00899630; do
    mkdir -p "$cand" 2>/dev/null || continue
    avail_gb=$(df -Pk "$cand" 2>/dev/null | awk 'NR==2{print int($4/1048576)}')
    [ "${avail_gb:-0}" -ge 6 ] || continue
    CCROOT=$cand/cc_${LOCAL_IP:-noip}
    export TORCH_EXTENSIONS_DIR=$CCROOT/torch_extensions
    export TRITON_CACHE_DIR=$CCROOT/triton
    export TORCHINDUCTOR_CACHE_DIR=$CCROOT/torchinductor
    mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
    if [ ! -e "$TORCH_EXTENSIONS_DIR/.seeded" ]; then
        cp -a "$MY_ENV_CACHE_ROOT"/torch_extensions/. "$TORCH_EXTENSIONS_DIR/" 2>/dev/null || true
        cp -a "$MY_ENV_CACHE_ROOT"/triton/. "$TRITON_CACHE_DIR/" 2>/dev/null || true
        cp -a "$MY_ENV_CACHE_ROOT"/torchinductor/. "$TORCHINDUCTOR_CACHE_DIR/" 2>/dev/null || true
        touch "$TORCH_EXTENSIONS_DIR/.seeded" 2>/dev/null || true
    fi
    echo "MY_DEBUG_LOG [dsv41-ray-start] local_cc=$CCROOT torch_ext=$TORCH_EXTENSIONS_DIR" >&2
    break
done

# ---- 云道变量 → example 的通用 rank 契约（规则 7.9）----
# example 只认 NNODES / NODE_RANK / HEAD_HOST；云道提供 MA_NUM_HOSTS /
# VC_TASK_INDEX / VC_WORKER_HOSTS，在此完成映射。
export NNODES=${MA_NUM_HOSTS:-4}
export NODE_RANK=${VC_TASK_INDEX:-0}
export HEAD_HOST=${VC_WORKER_HOSTS%%,*}

# ---- 机器路径：代码树 + 版本补丁 ----
export PYTHONPATH=$R/vllm:$R/vllm-ascend:$R/FSDPTurbo:$PR:${PYTHONPATH:-}
export FSDPTURBO_ROOT=$R/FSDPTurbo
export RAY_ADDRESS=${RAY_ADDRESS:-local}    # local：不连残留旧集群、由 example 起 Ray；head:port：example 跳过 bootstrap 直连外部集群

# ---- 机器环境：清掉会改变 PR 默认行为的外部变量（旧启动器同样 unset）----
# HCCL_*_SOCKET_PORT_RANGE: verl 注入 "auto"（每进程独立端口段）的前提是外部未导出，否则 EI0020；
# MY_ENV_PR1206_*: site_v13 探针开关，训练口径必须关闭。
unset HCCL_HOST_SOCKET_PORT_RANGE HCCL_NPU_SOCKET_PORT_RANGE

# ---- 机器环境：host-memory recipe 开关（必须在 example 的 ray start 之前导出：
#      worker 继承的是 raylet env）----
export VERL_DSV41_RL_TND_DEBUG=1             # engine TND packing evidence line
export MY_ENV_DSV41_DISABLE_THP=1            # vllm-ascend host_numa prctl THP off
export MY_ENV_VLLM_SLEEP_PIN_MEMORY=0        # engine sleep: pages stay swappable (no devmm pin)
export MY_ENV_DSV41_ENGRAM_SHARE_MODEL=1     # actor/ref share the frozen Engram tables
export MY_ENV_DSV41_SWAP_HOST_PINNED=0       # host optimizer moments pageable, no devmm pin
export MY_ENV_VLLM_SLEEP_TRACE=1             # sleep/wake handshake trace
export MY_ENV_VLLM_VIT_ATTN_OP=fa            # vision tower attention: FA (not FIA)

# ---- 私有路径覆盖（example 的默认值在此覆盖）----
export MODEL_PATH=/efs_rl/weights/DeepSeek-V4.1-Flash-bf16
export TRAIN_FILE=/efs_rl/m00899630/dsv41/rl_data/dapo_math_17k/dapo-math-17k.parquet
export TEST_FILE=/efs_rl/m00899630/dsv41/rl_data/dapo_math_val_64.parquet
export CKPTS_DIR=$R/ckpts/4node_bs64_e3b_parity_wm1_hostmem_r2fix7d_liarch22_v1
export PROJECT_NAME=GRPO-DS41-FIX-4NODE
export EXPERIMENT_NAME=GRPO-DS41-FIX-4node-bs64-e3b-parity-wm1-hostmem-r2fix7d-liarch22-v1

# ---- 融合算子安装（只安装）----
bash "$here/install_ops.sh"

# ---- 启动校验（全部校验：树/md5/死 env/输入/导入/配置键/9 pin 门禁/LI 冒烟）----
bash "$here/check.sh"

echo "MY_DEBUG_LOG [dsv41-ray-start] start rank=$NODE_RANK/$NNODES host=$(hostname) ip=$LOCAL_IP head=$HEAD_HOST model=$(basename "$MODEL_PATH") data=$(basename "$TRAIN_FILE") exp=$EXPERIMENT_NAME trees verl=$(git -C "$PR" rev-parse --short HEAD 2>/dev/null || true) fsdpturbo=$(git -C "$R/FSDPTurbo" rev-parse --short HEAD 2>/dev/null || true) vllm=$(git -C "$R/vllm" rev-parse --short HEAD 2>/dev/null || true) vllm_ascend=$(git -C "$R/vllm-ascend" rev-parse --short HEAD 2>/dev/null || true) t=$(date -u +%FT%TZ)" >&2

# ---- 启动 example（便携配置 + 通用多机 bootstrap 都在 example 内）----
cd "$PR"
exec bash "$RECIPE"
