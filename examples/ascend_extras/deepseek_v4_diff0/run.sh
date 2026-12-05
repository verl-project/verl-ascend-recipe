#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export DIFF0_ROOT=${DIFF0_ROOT:-"$SCRIPT_DIR/../../../.deepseek_v4_diff0"}
source "$DIFF0_ROOT/env.sh"
set -u
export VLLM_BATCH_INVARIANT=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export ASCEND_CUSTOM_OPP_PATH="${VLLM_ASCEND_ROOT:-/vllm-ascend}/vllm_ascend/_cann_ops_custom/vendors/custom_transformer${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
exec python "$SCRIPT_DIR/run.py"
