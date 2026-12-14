#!/usr/bin/env bash
set -eo pipefail

umask 077
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
# The user sources CANN. Load ATB and the image venv before enabling nounset.
export WORKSPACE_DIR=${WORKSPACE_DIR:-/opt/qwen4}
if [[ ${1:-} != --dry-run ]]; then
    # shellcheck source=/dev/null
    source "$WORKSPACE_DIR/activate.sh" --cann-ready
fi
export PYTHONPATH="$WORKSPACE_DIR/verl:$WORKSPACE_DIR/FSDPTurbo:$WORKSPACE_DIR/vllm:$WORKSPACE_DIR/vllm-ascend${PYTHONPATH:+:$PYTHONPATH}"
export USE_HUB_KERNELS=0 VLLM_BATCH_INVARIANT=0
set -u

# 默认使用容器内的 /inputs 挂载，可通过同名环境变量覆盖。
MODEL_PATH=${MODEL_PATH:-/inputs/Qwen4-35B-A3B}
TRAIN_FILE=${TRAIN_FILE:-/inputs/dapo-math-17k/train.jsonl}
TEST_FILE=${TEST_FILE:-/inputs/AIME2025/test.parquet}

MODEL_PATH=$(realpath "$MODEL_PATH")
TRAIN_FILE=$(realpath "$TRAIN_FILE")
TEST_FILE=$(realpath "$TEST_FILE")
export MODEL_PATH TRAIN_FILE TEST_FILE

if [[ "${MODE:-train}" != train ]]; then
    echo "Only training is supported. Unset MODE before launching." >&2
    exit 2
fi
dry_run=0
if [[ ${1:-} == --dry-run ]]; then dry_run=1; shift; fi

NDEVICES_PER_NODE=${NDEVICES_PER_NODE:-8}
NNODES=${NNODES:-1}
FSDP_SIZE=${FSDP_SIZE:-$NDEVICES_PER_NODE}
EP_SIZE=${EP_SIZE:-$NDEVICES_PER_NODE}
VP_SIZE=${VP_SIZE:-8}
GEN_TP=${GEN_TP:-4}
GEN_PP=${GEN_PP:-1}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.5}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-$TRAIN_BATCH_SIZE}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-2048}
ROLLOUT_N=${ROLLOUT_N:-5}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-10}
PROJECT_NAME=${PROJECT_NAME:-GRPO-Qwen4}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen4-6645-train}
if ! [[ "$TOTAL_TRAINING_STEPS" =~ ^[1-9][0-9]*$ ]]; then
    echo "TOTAL_TRAINING_STEPS must be a positive integer" >&2; exit 2
fi
if [[ "$NNODES" != 1 || "$NDEVICES_PER_NODE" != 8 || "$GEN_TP" != 4 || "$GEN_PP" != 1 ]]; then
    echo "The 6645 example expects one 8-NPU node, TP=4 and PP=1." >&2; exit 2
fi

for path in "$MODEL_PATH/config.json" "$TRAIN_FILE" "$TEST_FILE"; do
    if [[ ! -f "$path" ]]; then
        echo "File not found: $path" >&2
        exit 1
    fi
done

model_info=$(python3 - "$MODEL_PATH/config.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    config = json.load(f)

model_type = config.get("model_type")
if model_type != "qwen4_moe":
    raise SystemExit(f"Expected qwen4_moe in {sys.argv[1]}, got {model_type!r}")

print(model_type, int(bool(config.get("text_config", {}).get("ple_layer_ids"))))
PY
)

read -r model_type has_ple <<< "$model_info"

if [[ "$VP_SIZE" != 8 || "$FSDP_SIZE" != 8 || "$EP_SIZE" != 8 || "$has_ple" != 1 ]]; then
    echo "Expected Qwen4 MoE with PLE, FSDP=EP=VP=8." >&2; exit 2
fi

# Use an independent local Ray instance.
unset RAY_ADDRESS
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 RAY_DEDUP_LOGS=0
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-$WORKSPACE_DIR/cache/modules}"
export PYTHONPATH="$HF_MODULES_CACHE:$PYTHONPATH"
if (( dry_run )); then
    run_dir="$WORKSPACE_DIR/preview"
    ray_tmp=/tmp/qwen4-preview
else
    # Fail before starting Ray if a mount hides the patched sources or native ops.
    python3 - <<'PY'
import importlib
import os
from pathlib import Path

import torch
import torch_npu
import triton

if not torch.npu.is_available():
    raise RuntimeError("No NPU available. Check device mounts and CANN.")
root = Path(os.environ["WORKSPACE_DIR"]).resolve()
for name, folder in (("verl", "verl"), ("fsdp_turbo", "FSDPTurbo"), ("vllm", "vllm"), ("vllm_ascend", "vllm-ascend")):
    path = Path(importlib.import_module(name).__file__).resolve()
    if path.parent != root / folder / name:
        raise RuntimeError(f"Unexpected import path for {name}: {path}")

from vllm_ascend.device.device_config import check_ascend_device_type
from vllm_ascend.utils import bootstrap_custom_op_env

check_ascend_device_type()
bootstrap_custom_op_env()
for name in ("vllm_ascend.vllm_ascend_C", "verl.trainer.main_ppo", "transfer_queue", "q4_chunk_gdn",
             "fsdp_turbo.models.qwen.qwen4_moe.modeling_qwen4_moe", "q4_phase_gdn", "q4_textgr_backward"):
    importlib.import_module(name)
chunks = importlib.import_module("q4_textgr_chunks")
if Path(chunks.__file__).resolve() != root / "vllm-ascend/q4_textgr_chunks.py" or not callable(chunks.forward):
    raise RuntimeError(f"Unexpected TextGR module: {chunks.__file__}")
for op in ("text_gated_residual", "_text_gated_residual_backward"):
    getattr(torch.ops.cann_ops_transformer, op)
PY
    mkdir -p "$WORKSPACE_DIR/runs" "$HF_MODULES_CACHE"
    run_dir=$(mktemp -d "$WORKSPACE_DIR/runs/$(date +%Y%m%d_%H%M%S)-train.XXXXXX")
    mkdir -p "$run_dir"/{cache,logs,tmp,ckpt,val}
    cd "$run_dir"
    # The shell stays in this directory while Ray uses its short Unix socket path.
    ray_tmp="/proc/$$/cwd/tmp"
    cp "$here/examples/run_qwen4_35b_a3b_fsdp_turbo.sh" "$run_dir/launch.sh"
fi
LOG_DIR="$run_dir/logs"
export TMPDIR="$ray_tmp" RAY_TMPDIR="$ray_tmp" VLLM_CACHE_ROOT="$run_dir/cache"
export TORCH_EXTENSIONS_DIR="$WORKSPACE_DIR/cache/torch" TRITON_CACHE_DIR="$WORKSPACE_DIR/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$WORKSPACE_DIR/cache/inductor" ASCEND_CACHE_PATH="$WORKSPACE_DIR/cache/ascend"
ray_args=(
    '++ray_kwargs.ray_init.address=local'
    "++ray_kwargs.ray_init._temp_dir=$ray_tmp"
    "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=\"$PYTHONPATH\""
    "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT=\"$VLLM_CACHE_ROOT\""
    '+ray_kwargs.ray_init.runtime_env.env_vars.USE_HUB_KERNELS="0"'
)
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
ple_exclusion="$layers.ple.ple_embedding.ngram_embedding"
expert_list="['${layers}.mlp.experts']"
fsdp_modules='{model.visual.blocks.\{*\}:{},model.visual.patch_embed:{},model.visual.pos_embed:{},model.language_model.embed_tokens:{},model.language_model.layers.\{*\}:{},lm_head:{}}'

model_args=(
    "actor_rollout_ref.model.path=$MODEL_PATH"
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=False
)

model_args+=(+actor_rollout_ref.model.override_config.attn_implementation=sdpa)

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

log_file="$LOG_DIR/${EXPERIMENT_NAME}-$(date +%Y%m%d_%H%M%S).log"

echo "Model=$MODEL_PATH ($model_type), NPU=$NNODES x $NDEVICES_PER_NODE, FSDP=$FSDP_SIZE EP=$EP_SIZE VP=$VP_SIZE, rollout TP=$GEN_TP PP=$GEN_PP"
echo "Run directory: $run_dir"

args=(
    "${ray_args[@]}"
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    "data.train_files=$TRAIN_FILE"
    "data.val_files=$TEST_FILE"
    "data.train_batch_size=$TRAIN_BATCH_SIZE"
    "data.max_prompt_length=$MAX_PROMPT_LENGTH"
    "data.max_response_length=$MAX_RESPONSE_LENGTH"
    data.filter_overlong_prompts=True
    data.truncation=error
    data.image_key=images
    data.shuffle=False
    "${model_args[@]}"
    "${turbo_args[@]}"
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.optim.optimizer=AdamW
    "actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=0.01
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$GEN_TP"
    "actor_rollout_ref.rollout.pipeline_model_parallel_size=$GEN_PP"
    "actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEM_UTIL"
    "actor_rollout_ref.rollout.n=$ROLLOUT_N"
    actor_rollout_ref.rollout.ignore_eos=False
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.max_num_batched_tokens=8192
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.enforce_eager=False
    actor_rollout_ref.rollout.enable_prefix_caching=False
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=2048
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[4,8,12,16,24,32,48,56,64]'
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0
    trainer.device=npu
    trainer.critic_warmup=0
    "trainer.logger=['console']"
    "trainer.project_name=$PROJECT_NAME"
    "trainer.experiment_name=$EXPERIMENT_NAME"
    "trainer.n_gpus_per_node=$NDEVICES_PER_NODE"
    "trainer.nnodes=$NNODES"
    trainer.balance_batch=False
    trainer.resume_mode=disable
    actor_rollout_ref.rollout.calculate_log_probs=True
    algorithm.rollout_correction.bypass_mode=False
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0
    "trainer.default_local_dir=$run_dir/ckpt"
    "trainer.validation_data_dir=$run_dir/val"
    "hydra.run.dir=$run_dir/hydra"
    trainer.val_before_train=False
    trainer.save_freq=-1
    trainer.test_freq=-1
    "trainer.total_training_steps=$TOTAL_TRAINING_STEPS"
    "$@"
)
if (( dry_run )); then
    printf '%q ' python3 -m verl.trainer.main_ppo "${args[@]}"
    echo
    exit 0
fi
printf '%q ' python3 -m verl.trainer.main_ppo "${args[@]}" > "$run_dir/command.sh"
echo >> "$run_dir/command.sh"
python3 -m verl.trainer.main_ppo "${args[@]}" 2>&1 | tee "$log_file"
