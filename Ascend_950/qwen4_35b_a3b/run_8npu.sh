#!/usr/bin/env bash
# Single-node, eight-rank Qwen4 GRPO with two independent FP32 score checks.
set -euo pipefail
umask 077
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${SOURCE_ROOT:?Set SOURCE_ROOT and run prepare.sh first}"
: "${MODEL_PATH:?Set MODEL_PATH to the Qwen4-35B-A3B checkpoint}"
: "${TRAIN_FILE:?Set TRAIN_FILE to the DAPO training file}"
: "${TEST_FILE:?Set TEST_FILE to the validation file}"

dry_run=0
if [[ ${1:-} == --dry-run ]]; then
    dry_run=1
    shift
fi
root=$(cd "$SOURCE_ROOT" && pwd)
launcher="$root/verl/run_qwen4.sh"
runtime="$root/runtime"
expected=$(awk -F= '$1 == "COMMIT" {print $2}' "$here/REQUIRED_VERL.txt")
[[ -f "$launcher" && $(git -C "$root/verl" rev-parse HEAD) == "$expected" ]] || {
    echo "Missing pinned verl launcher. Run prepare.sh first." >&2
    exit 1
}
git -C "$root/verl" diff --exit-code --quiet HEAD -- run_qwen4.sh
for path in "$MODEL_PATH/config.json" "$TRAIN_FILE" "$TEST_FILE"; do
    [[ $path == /* && -f $path && -r $path ]] || { echo "Expected a readable absolute path: $path" >&2; exit 1; }
done
python3 - "$MODEL_PATH/config.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    config = json.load(f)
if config.get("model_type") != "qwen4_moe" or not config.get("text_config", {}).get("ple_layer_ids"):
    raise SystemExit("Expected a Qwen4 MoE checkpoint with PLE layers")
PY

export MODEL_PATH TRAIN_FILE TEST_FILE
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-50}
[[ $TOTAL_TRAINING_STEPS =~ ^[1-9][0-9]*$ ]] || { echo "Invalid TOTAL_TRAINING_STEPS" >&2; exit 1; }
export NNODES=1 NDEVICES_PER_NODE=8 FSDP_SIZE=8 EP_SIZE=8 VP_SIZE=8 GEN_TP=4 GEN_PP=1
export TRAIN_BATCH_SIZE=16 PPO_MINI_BATCH_SIZE=16 ROLLOUT_N=5 ROLLOUT_GPU_MEM_UTIL=0.5
export MAX_PROMPT_LENGTH=1024 MAX_RESPONSE_LENGTH=2048
export VLLM_BATCH_INVARIANT=0 USE_HUB_KERNELS=0 HF_DEACTIVATE_ASYNC_LOAD=1 RAY_DEDUP_LOGS=0
export EXPERIMENT_NAME=qwen4-35b-a3b-grpo
export Q4_POLICY_STEPS="$TOTAL_TRAINING_STEPS"
out=${OUTPUT_DIR:-"$root/runs"}
[[ $out == /* ]] || { echo "Use an absolute OUTPUT_DIR" >&2; exit 1; }
run="$out/preview"
if (( ! dry_run )); then
    cmp -s "$here/REQUIRED_VERL.txt" "$runtime/REQUIRED_VERL.txt" || {
        echo "Runtime missing or pins changed. Run prepare.sh with a new SOURCE_ROOT." >&2
        exit 1
    }
    vendor="$runtime/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
    [[ -s "$vendor/op_api/lib/libcust_opapi.so" ]] || { echo "Missing Ascend custom operators" >&2; exit 1; }
    export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    export LD_LIBRARY_PATH="$vendor/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    mkdir -p "$out"
    run=$(mktemp -d "$out/grpo.XXXXXXXX")
    mkdir -p "$run/evidence"
    touch "$run/evidence/FAIL_ON_NONZERO"
    cd "$run"
fi
export Q4_EXACT_EVIDENCE="$run/evidence" LOG_DIR="$run/logs" VLLM_CACHE_ROOT="$run/cache"
export PYTHONPATH="$runtime${PYTHONPATH:+:$PYTHONPATH}"
if (( ! dry_run )); then
    hf_cache=$(python3 -c 'from transformers.utils import HF_MODULES_CACHE; print(HF_MODULES_CACHE)')
    export PYTHONPATH="$PYTHONPATH:$hf_cache"
    python3 - "$runtime" <<'PY'
import importlib
from pathlib import Path
import sys

root = Path(sys.argv[1])
for name in ("verl", "fsdp_turbo", "vllm", "vllm_ascend", "q4_accept34", "q4_textgr_chunks"):
    path = Path(importlib.import_module(name).__file__).resolve()
    if not path.is_relative_to(root):
        raise SystemExit(f"Unexpected module {name} at {path}")
    print(name, path)
PY
fi

# Encode paths as Hydra strings so Ray workers inherit the same runtime.
ray_var() {
    local value
    value=$(python3 -c 'import json, os, sys; print(json.dumps(os.environ[sys.argv[1]]))' "$1")
    printf '++ray_kwargs.ray_init.runtime_env.env_vars.%s=%s' "$1" "$value"
}
args=(
    ++ray_kwargs.ray_init.address=local
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.logprobs_mode=processed_logprobs
    actor_rollout_ref.rollout.seed=42
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.top_p=1.0
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0
    algorithm.rollout_correction.bypass_mode=False
    trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq=-1
    "trainer.default_local_dir=$run/checkpoints"
    "hydra.run.dir=$run/hydra"
)
for key in PYTHONPATH Q4_EXACT_EVIDENCE Q4_POLICY_STEPS HF_DEACTIVATE_ASYNC_LOAD USE_HUB_KERNELS VLLM_CACHE_ROOT; do
    args+=("$(ray_var "$key")")
done
if [[ -n ${REWARD_FILE:-} ]]; then
    [[ $REWARD_FILE == /* && -f $REWARD_FILE ]] || { echo "Invalid REWARD_FILE" >&2; exit 1; }
    args+=("reward.custom_reward_function.path=$REWARD_FILE" reward.custom_reward_function.name=compute_score)
fi
if (( dry_run )); then
    printf 'Steps=%s, prompts=16, responses=5, input=1024, output=2048, TP=4\n' "$TOTAL_TRAINING_STEPS"
    printf '%q ' bash "$launcher" "${args[@]}" "$@"
    printf '\n'
    exit 0
fi

echo "Run directory: $run"
bash "$launcher" "${args[@]}" "$@"
python3 "$here/verify_scores.py" "$Q4_EXACT_EVIDENCE" --steps "$TOTAL_TRAINING_STEPS"
