#!/usr/bin/env bash
# Source this in the same image and Python environment used for installation.
: "${WORKSPACE_DIR:?Set WORKSPACE_DIR to the prepared workspace}"
WORKSPACE_DIR=$(cd -- "$WORKSPACE_DIR" && pwd -P) || return 1
export WORKSPACE_DIR
export PYTHONPATH="$WORKSPACE_DIR/textgr:$WORKSPACE_DIR/verl:$WORKSPACE_DIR/FSDPTurbo:$WORKSPACE_DIR/vllm:$WORKSPACE_DIR/vllm-ascend${PYTHONPATH:+:$PYTHONPATH}"
export USE_HUB_KERNELS=0 VLLM_BATCH_INVARIANT=0
