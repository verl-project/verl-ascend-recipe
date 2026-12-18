#!/usr/bin/env bash
# Single-node Qwen4-35B-A3B GRPO with FSDP-Turbo R3 on eight Ascend 950DT devices.
set -euo pipefail

launcher=examples/ascend_extras/grpo_trainer/run_qwen4_35b_fsdp_turbo.sh
if [[ -z ${VERL_DIR:-} && -z ${WORKSPACE_DIR:-} && -f "$launcher" ]]; then
    VERL_DIR=$PWD
fi
VERL_DIR=${VERL_DIR:-${WORKSPACE_DIR:-$HOME/qwen4-r3}/verl}
if [[ ! -f "$VERL_DIR/$launcher" ]]; then
    echo "Set VERL_DIR to the patched verl checkout or follow the recipe installation steps." >&2
    exit 1
fi

export MODEL_PATH=${MODEL_PATH:-$HOME/models/Qwen4-35B-A3B}
export TRAIN_FILE=${TRAIN_FILE:-$HOME/data/dapo-math-17k/train.jsonl}
export TEST_FILE=${TEST_FILE:-$HOME/data/AIME2025/test.parquet}
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-1}
# Opt in only after reviewing the checkpoint's custom tokenizer and processor.
export TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-False}
export VLLM_BATCH_INVARIANT=0 TORCH_NPU_DEVICE_CAPABILITY=8.0
unset PROFILE_STEP

# Keep the activated environment when no paths are supplied. FLA takes precedence.
if [[ -n ${MINDSPEED_OPS_DIR:-} ]]; then
    export PYTHONPATH="$MINDSPEED_OPS_DIR${PYTHONPATH:+:$PYTHONPATH}"
fi
if [[ -n ${VLLM_ASCEND_OPP_DIR:-} ]]; then
    export ASCEND_CUSTOM_OPP_PATH="$VLLM_ASCEND_OPP_DIR${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    export LD_LIBRARY_PATH="$VLLM_ASCEND_OPP_DIR/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if [[ -n ${FLA_OPP_DIR:-} ]]; then
    export ASCEND_CUSTOM_OPP_PATH="$FLA_OPP_DIR${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
fi

exec bash "$VERL_DIR/$launcher" a5 "$@" \
    trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq=-1 \
    '+ray_kwargs.ray_init.runtime_env.env_vars.TORCH_NPU_DEVICE_CAPABILITY="8.0"'
