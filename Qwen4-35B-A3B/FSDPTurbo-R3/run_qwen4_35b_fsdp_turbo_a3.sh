#!/usr/bin/env bash
set -euo pipefail

# Qwen4-35B-A3B GRPO with FSDP-Turbo R3 on Ascend A3.
# 命令行参数优先于环境变量。设置 PROFILE_STEP= 可关闭采集。
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
dry_run=0
if [[ ${1:-} == --dry-run ]]; then dry_run=1; shift; fi
root=${VERL_DIR:-${WORKSPACE_DIR:-$HOME/qwen4-r3}/verl}
if [[ -z ${VERL_DIR:-} && -z ${WORKSPACE_DIR:-} && -f "$script_dir/verl/verl/trainer/main_ppo.py" ]]; then
    root=$script_dir/verl
fi
if (( !dry_run )); then
    if [[ ! -f "$root/verl/trainer/main_ppo.py" ]]; then
        echo "Set VERL_DIR to the patched verl checkout or run install.sh first." >&2
        exit 1
    fi
    cd "$root"
    root=$PWD
fi

export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-1000}
export PROFILE_STEP=${PROFILE_STEP-5}
export GEN_TP=${GEN_TP:-2}
GEN_DP=${GEN_DP:-2}
GEN_EP=${GEN_EP:-4}
GEN_PP=${GEN_PP:-1}

# 统一解析 rollout 并行度，确保校验、打印和传给 Hydra 的值一致。
extra_args=()
for arg in "$@"; do
    case "$arg" in
        actor_rollout_ref.rollout.tensor_model_parallel_size=*)   GEN_TP=${arg#*=} ;;
        actor_rollout_ref.rollout.data_parallel_size=*)           GEN_DP=${arg#*=} ;;
        actor_rollout_ref.rollout.expert_parallel_size=*)         GEN_EP=${arg#*=} ;;
        actor_rollout_ref.rollout.pipeline_model_parallel_size=*) GEN_PP=${arg#*=} ;;
        trainer.total_training_steps=*) TOTAL_TRAINING_STEPS=${arg#*=} ;;
        *) extra_args+=("$arg") ;;
    esac
done
if (( ${#extra_args[@]} )); then
    set -- "${extra_args[@]}"
else
    set --
fi

# Actor / Ref 并行参数独立于 rollout。
export NDEVICES_PER_NODE=16 NNODES=1 FSDP_SIZE=16 EP_SIZE=16 VP_SIZE=16
export MAX_PROMPT_LENGTH=1024 MAX_RESPONSE_LENGTH=2048

workspace=$(dirname -- "$root")
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$workspace/.cache/torch_extensions_cann930_py312_rl}
unset RAY_TMPDIR
export LOG_DIR=${LOG_DIR:-$root/logs}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen4-r3}
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
# Torch 2.13 broadcast indexes the capability tuple under transfer_to_npu.
export TORCH_NPU_DEVICE_CAPABILITY=${TORCH_NPU_DEVICE_CAPABILITY:-8.0}

# 模型、数据与 batch 配置
export MODEL_PATH="${MODEL_PATH:-$HOME/models/Qwen4-35B-A3B}"
export TRAIN_FILE="${TRAIN_FILE:-$HOME/data/dapo-math-17k/dapo-math-17k.parquet}"
export TEST_FILE="${TEST_FILE:-$HOME/data/AIME2025/test.parquet}"
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.5}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-$TRAIN_BATCH_SIZE}
ROLLOUT_N=${ROLLOUT_N:-5}
PROJECT_NAME=${PROJECT_NAME:-GRPO-Qwen4}

if (( !dry_run )); then
    : "${ASCEND_TOOLKIT_HOME:?请先在训练容器中加载 CANN 环境}"
    export PYTHONPATH="$root:$ASCEND_TOOLKIT_HOME/python/site-packages:$ASCEND_TOOLKIT_HOME/opp/built-in/op_impl/ai_core/tbe${PYTHONPATH:+:$PYTHONPATH}"
    ulimit -l unlimited
    python3 -c 'import importlib.util; print("verl source:", importlib.util.find_spec("verl").origin)'
    mkdir -p "$TORCH_EXTENSIONS_DIR" "$LOG_DIR"
    for path in "$MODEL_PATH/config.json" "$TRAIN_FILE" "$TEST_FILE"; do
        if [[ ! -f "$path" ]]; then
            echo "File not found: $path" >&2
            exit 1
        fi
    done
fi

if (( dry_run )) && [[ ! -f "$MODEL_PATH/config.json" ]]; then
    model_type=qwen4_moe
    has_ple=1
else
    model_info=$(python3 - "$MODEL_PATH/config.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    config = json.load(f)

model_type = config.get("model_type")
if model_type not in ("qwen4_exp", "qwen4_moe"):
    raise SystemExit(f"Expected qwen4_exp or qwen4_moe in {sys.argv[1]}, got {model_type!r}")

print(model_type, int(bool(config.get("text_config", {}).get("ple_layer_ids"))))
PY
    )
    read -r model_type has_ple <<< "$model_info"
fi
world_size=$((NNODES * NDEVICES_PER_NODE))

for size in "$GEN_TP" "$GEN_DP" "$GEN_EP" "$GEN_PP" "$FSDP_SIZE" "$EP_SIZE" "$VP_SIZE"; do
    if ! [[ "$size" =~ ^[1-9][0-9]*$ ]] || (( world_size % size != 0 )); then
        echo "Parallel size $size must be positive and divide world size $world_size" >&2
        exit 1
    fi
done

if (( world_size % (GEN_TP * GEN_DP * GEN_PP) != 0 )); then
    echo "Rollout TP x DP x PP must divide world size $world_size" >&2
    exit 1
fi
if (( GEN_EP > 1 && GEN_EP != GEN_TP * GEN_DP )); then
    echo "Rollout EP must equal TP x DP when EP > 1" >&2
    exit 1
fi

if (( VP_SIZE > 1 && !has_ple )); then
    echo "VP_SIZE=$VP_SIZE requires ple_layer_ids in the checkpoint's text_config" >&2
    exit 1
fi

# Ray workers import the checkpoint's tokenizer and processor when unpickling them.
if (( !dry_run )); then
    hf_modules_cache=$(python3 -c 'from transformers.utils import HF_MODULES_CACHE; print(HF_MODULES_CACHE)')
    export PYTHONPATH="$hf_modules_cache${PYTHONPATH:+:$PYTHONPATH}"
fi

export HCCL_CONNECT_TIMEOUT=1500
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export CPU_AFFINITY_CONF=1
export VLLM_ASCEND_TASK_QUEUE_ENABLE=1
export TASK_QUEUE_ENABLE=2
export MULTI_STREAM_MEMORY_REUSE=1
export HCCL_OP_EXPANSION_MODE=AIV

# 首跑用 CP=1。FSDP 和 EP 的模块匹配规则同时用于 actor 和 ref。
layers='model.language_model.layers.{*}'
ple_exclusion="$layers.ple.ple_embedding"
if [[ $model_type == qwen4_moe ]]; then
    ple_exclusion+=.ngram_embedding
fi
expert_list="['${layers}.mlp.experts']"
fsdp_modules='{model.visual.blocks.\{*\}:{},model.visual.patch_embed:{},model.visual.pos_embed:{},model.language_model.embed_tokens:{},model.language_model.layers.\{*\}:{},lm_head:{}}'

model_args=(
    "actor_rollout_ref.model.path=$MODEL_PATH"
    # Opt in only after reviewing the checkpoint code.
    "actor_rollout_ref.model.trust_remote_code=${TRUST_REMOTE_CODE:-False}"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=False
)

if [[ "$model_type" == qwen4_moe ]]; then
    model_args+=(+actor_rollout_ref.model.override_config.attn_implementation=sdpa)
fi

if [[ "$model_type" == qwen4_exp ]]; then
    model_args+=(
        +actor_rollout_ref.model.override_config.attn_implementation=sdpa
        +actor_rollout_ref.model.override_config.text_config.qsa_implementation=triton
        +actor_rollout_ref.model.override_config.text_config.gdn_implementation=triton
        +actor_rollout_ref.model.override_config.text_config.causal_conv1d_implementation=triton
        +actor_rollout_ref.model.override_config.text_config.use_grouped_expert_matmul=True
        +actor_rollout_ref.model.override_config.text_config.ple_embedding_on_cpu=False
    )
fi

turbo_args=()
for role in actor ref; do
    worker="actor_rollout_ref.$role"
    turbo="$worker.fsdp_config.turbo_config"

    turbo_args+=(
        "$worker.strategy=fsdp_turbo"
        "$turbo.distributed.fully_shard_parallel_size=$FSDP_SIZE"
        "$turbo.distributed.expert_parallel_size=$EP_SIZE"
        "$turbo.distributed.ulysses_parallel_size=1"
        "+$turbo.distributed.fsdp_plan.apply_modules=$fsdp_modules"
        "+$turbo.distributed.fsdp_plan.hook_modules=['$layers']"
        "+$turbo.distributed.ep_plan.apply_modules=$expert_list"
        "+$turbo.distributed.ep_plan.dispatcher=all2all"
        "+$turbo.distributed.ep_plan.use_fused_ops=True"
        "+$turbo.distributed.ep_plan.apply_efsdp_modules=$expert_list"
        "+$turbo.memory.recompute=True"
        "+$turbo.memory.recompute_plan=['$layers','model.visual.blocks.{*}']"
        "+$turbo.model.use_fused_causal_conv1d=True"
        "+$turbo.model.use_fused_gdn=True"
        "+$turbo.model.model_name_or_path=$model_type"
        "$worker.fsdp_config.reshard_after_forward=True"
        "$worker.fsdp_config.offload_policy=True"
        "$worker.fsdp_config.param_offload=True"
        "$worker.entropy_from_logits_with_chunking=True"
        "$worker.use_torch_compile=False"
    )

    if (( VP_SIZE > 1 )); then
        turbo_args+=(
            "+$turbo.distributed.vocab_parallel_size=$VP_SIZE"
            "+$turbo.distributed.vp_plan.apply_modules=['${layers}.ple.ple_embedding.ngram_embedding']"
            "+$turbo.distributed.fsdp_plan.ignored_modules=['$ple_exclusion']"
        )
    fi
done

run_name="${EXPERIMENT_NAME}-$(date +%Y%m%d_%H%M%S)"
log_file="$LOG_DIR/$run_name.log"

# 默认在第 5 步采集 rollout 的 rank 0，保留显式传入的 profiling 参数。
profile_args=()
profile_step=${PROFILE_STEP:-}
profile_dir=${PROFILE_DIR:-}
rollout_profile=false
vllm_profile_key=actor_rollout_ref.rollout.engine_kwargs.vllm.profiler_config
for arg in "$@"; do
    case "$arg" in
        global_profiler.save_path=*) profile_dir=${arg#*=} ;;
        actor_rollout_ref.rollout.profiler.enable=*) rollout_profile=${arg#*=} ;;
    esac
done
if [[ -n "$profile_step" ]]; then
    if [[ ! "$profile_step" =~ ^[1-9][0-9]*$ ]]; then
        echo "PROFILE_STEP must be a positive integer" >&2
        exit 1
    fi
    profile_args+=(
        global_profiler.tool=npu
        "global_profiler.steps=[$profile_step]"
        actor_rollout_ref.actor.profiler.enable=False
        actor_rollout_ref.rollout.profiler.enable=True
        actor_rollout_ref.rollout.profiler.all_ranks=False
        'actor_rollout_ref.rollout.profiler.ranks=[0]'
        actor_rollout_ref.rollout.profiler.tool_config.npu.discrete=True
    )
fi
if [[ -n "$profile_step" || "$rollout_profile" =~ ^[Tt]rue$ ]]; then
    profile_dir=${profile_dir:-$script_dir/profiles/$run_name}
    profile_args+=("global_profiler.save_path=$profile_dir")
    if [[ " $* " != *"$vllm_profile_key="* ]]; then
        profile_args+=("+$vllm_profile_key={profiler:torch,torch_profiler_dir:$profile_dir,delay_iterations:128,max_iterations:10,ignore_frontend:true,torch_profiler_with_stack:false,torch_profiler_with_memory:false,torch_profiler_record_shapes:false}")
    fi
    if (( !dry_run )); then echo "Profiling: $profile_dir"; fi
fi

# 训练主进程及其子进程继承 NUMA interleave 策略。
run_interleaved() {
    if command -v numactl >/dev/null 2>&1; then
        exec numactl --interleave=all "$@"
    fi

    # 部分容器仅安装了 libnuma。确认交错分配生效后再启动训练。
    exec python3 -IBS -c '
import ctypes as c
import os
import sys

try:
    numa = c.CDLL("libnuma.so.1")
except OSError as e:
    raise SystemExit(f"Cannot enable NUMA interleaving without numactl or libnuma: {e}")
if numa.numa_available() < 0:
    raise SystemExit("NUMA is unavailable")
nodes = c.c_void_p.in_dll(numa, "numa_all_nodes_ptr")
numa.numa_set_interleave_mask.argtypes = [c.c_void_p]
numa.numa_get_interleave_mask.restype = c.c_void_p
numa.numa_bitmask_equal.argtypes = [c.c_void_p, c.c_void_p]
numa.numa_set_interleave_mask(nodes)
if not numa.numa_bitmask_equal(nodes, numa.numa_get_interleave_mask()):
    raise SystemExit("Failed to set NUMA interleave=all")
os.execvp(sys.argv[1], sys.argv[1:])
' "$@"
}

args=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    "data.train_files=$TRAIN_FILE"
    "data.val_files=$TEST_FILE"
    "data.train_batch_size=$TRAIN_BATCH_SIZE"
    "data.max_prompt_length=$MAX_PROMPT_LENGTH"
    "data.max_response_length=$MAX_RESPONSE_LENGTH"
    data.filter_overlong_prompts=True
    data.filter_overlong_prompts_workers=null
    data.truncation=error
    data.image_key=images
    data.shuffle=False
    "${model_args[@]}"
    actor_rollout_ref.model.use_fused_kernels=False
    +actor_rollout_ref.model.override_config.head_dtype=float32
    "${turbo_args[@]}"
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.optim.optimizer=AdamW
    "actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.kl_loss_coef=0.01
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.actor.fsdp_config.qwen4_ple_sharded_load=True
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False
    '+actor_rollout_ref.actor.fsdp_config.router_replay={_target_:verl.workers.config.EngineRouterReplayConfig,mode:R3}'
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$GEN_TP"
    "actor_rollout_ref.rollout.data_parallel_size=$GEN_DP"
    "actor_rollout_ref.rollout.expert_parallel_size=$GEN_EP"
    "actor_rollout_ref.rollout.pipeline_model_parallel_size=$GEN_PP"
    "actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEM_UTIL"
    "actor_rollout_ref.rollout.n=$ROLLOUT_N"
    actor_rollout_ref.rollout.max_model_len=3072
    actor_rollout_ref.rollout.ignore_eos=False
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.max_num_batched_tokens=8192
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.enforce_eager=False
    actor_rollout_ref.rollout.enable_rollout_routing_replay=True
    actor_rollout_ref.rollout.enable_prefix_caching=True
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=2048
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[4,8,12,16,24,32,48,56,64]'
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0'
    +actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.head_dtype=float32
    trainer.device=npu
    trainer.critic_warmup=0
    "trainer.logger=['console']"
    "trainer.project_name=$PROJECT_NAME"
    "trainer.experiment_name=$EXPERIMENT_NAME"
    "trainer.n_gpus_per_node=$NDEVICES_PER_NODE"
    "trainer.nnodes=$NNODES"
    trainer.balance_batch=False
    trainer.resume_mode=disable
    trainer.val_before_train=False
    trainer.save_freq=-1
    trainer.test_freq=-1
    "trainer.total_training_steps=$TOTAL_TRAINING_STEPS"
    "trainer.default_local_dir=$workspace/checkpoints/$EXPERIMENT_NAME"
    "hydra.run.dir=$workspace/hydra/$EXPERIMENT_NAME"
    "++ray_kwargs.ray_init.runtime_env.env_vars.TORCH_EXTENSIONS_DIR=$TORCH_EXTENSIONS_DIR"
    '+ray_kwargs.ray_init.runtime_env.env_vars.USE_HUB_KERNELS="0"'
    "++ray_kwargs.ray_init.runtime_env.env_vars.TORCH_NPU_DEVICE_CAPABILITY=\"$TORCH_NPU_DEVICE_CAPABILITY\""
    '+ray_kwargs.ray_init.runtime_env.env_vars.VERL_TRACE_WEIGHT_SYNC="1"'
)
if (( ${#profile_args[@]} )); then args+=("${profile_args[@]}"); fi
args+=("$@")
if (( dry_run )); then
    printf '%s\n' "${args[@]}"
    exit 0
fi

echo "Model=$MODEL_PATH ($model_type), NPU=$NNODES x $NDEVICES_PER_NODE, FSDP=$FSDP_SIZE EP=$EP_SIZE VP=$VP_SIZE, rollout TP=$GEN_TP DP=$GEN_DP EP=$GEN_EP PP=$GEN_PP"
echo "Training steps=$TOTAL_TRAINING_STEPS, PROFILE_STEP=${PROFILE_STEP:-off}"
echo "TORCH_EXTENSIONS_DIR=$TORCH_EXTENSIONS_DIR"
echo "Log: $log_file"

run_interleaved python3 -m verl.trainer.main_ppo "${args[@]}" 2>&1 | tee "$log_file"
