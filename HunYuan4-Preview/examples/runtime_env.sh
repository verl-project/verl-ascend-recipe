#!/usr/bin/env bash
# Source in every container before starting Ray or the trainer.
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0
unset PYTHONHOME
set +u
source "$ASCEND_HOME_PATH/set_env.sh"
for component in atb asdsip; do
    setup="/usr/local/Ascend/nnal/$component/set_env.sh"
    if [[ -r "$setup" ]]; then source "$setup"; fi
done
set -u
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}"
export PATH="/workspace/hy4-venv/bin:$PATH"
recipe_examples=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$recipe_examples:/workspace/MindSpeed-Bridge:/workspace/MindSpeed-Bridge/3rdparty/Megatron-LM:/workspace/MindSpeed-Bridge/3rdparty/Megatron-Bridge/src:/workspace/MindSpeed-Bridge/3rdparty/MegatronAdaptor:/workspace/MindSpeed-Bridge/3rdparty/MindSpeed:/workspace/MindSpeed-Bridge/3rdparty/MindSpeed-Ops:/workspace/MindSpeed-Bridge/3rdparty/TransformerEngineNPU:/workspace/verl:/workspace/vllm:/workspace/vllm-ascend:/usr/local/Ascend/cann-9.2.0/python/site-packages:/usr/local/Ascend/cann-9.2.0/opp/built-in/op_impl/ai_core/tbe"
export ACL_OP_INIT_MODE=1
export ARROW_USER_SIMD_LEVEL=NONE
export ASCEND_A3_ENABLE=1
export ASCEND_CUSTOM_OPP_PATH=/workspace/MindSpeed-Bridge/3rdparty/MindSpeed-Ops/mindspeed_ops/_cann_ops_custom/vendors/mindspeed_transformer:/workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
export CPU_AFFINITY_CONF=1
export GLOO_CONNECT_TIMEOUT=7200
export HCCL_ASYNC_ERROR_HANDLING=0
export HCCL_BUFFSIZE=200
export HCCL_CONNECT_TIMEOUT=7200
export HCCL_EXEC_TIMEOUT=7200
export HCCL_HOST_SOCKET_PORT_RANGE=63800-63880
export HCCL_IF_BASE_PORT=62000
export HCCL_NPU_SOCKET_PORT_RANGE=63800-63950
export HCCL_OP_EXPANSION_MODE=AI_CPU
export OMP_NUM_THREADS=8
export OMP_PROC_BIND=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export TASK_QUEUE_ENABLE=2
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export USE_MULTI_BLOCK_POOL=1
export VERL_TRAIN_ONLY_EXPERTS=1
export VLLM_ASCEND_TASK_QUEUE_ENABLE=1
export HY4_IHC_FP32_RESIDUAL=1
export HY4_RL_DENSE_GATE_CPU_STAGING=1
export HY4_RL_FUSED_KV_NORM_FIX=1
export HY4_RL_IHC_PP_PRESERVE=1
export HY4_RL_REGISTER=1
export HY4_RL_SINK_RELOAD_FIX=1
export HY4_ROLLOUT_ALL_MLA_OUTPUT_FP32=1
export HY4_SHARED_NO_CLAMP=0
export HY4_SHARED_NO_CLAMP_CONSTRUCTION=1
export HY4_DP_DRAIN_BARRIER=1
export HY4_DP_DRAIN_EXPECTED_ENGINES=4
export HY4_SPARSE_SINK_BACKWARD=1
export HY4_MOE_PRESERVE_GRAPH_STORAGE=1
export HY4_PIECEWISE_COMPILE=1
export HY4_EXPERT_ONLY_RL=1
