#!/usr/bin/env bash
# Run inside the A3 image after preparing the four pinned checkouts.
set -euo pipefail
tag=${1:?Usage: bash run_grpo.sh NEW_RUN_NAME}
[[ "$tag" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$ ]] || exit 2
: "${ASCEND_TOOLKIT_HOME:?Load the Ascend toolkit environment first}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 USE_HUB_KERNELS=0
export PYTHONPATH="/vllm-workspace/vllm-ascend:/repos/VeOmni:/repos/verl:/rl-state/python:$ASCEND_TOOLKIT_HOME/python/site-packages:$ASCEND_TOOLKIT_HOME/opp/built-in/op_impl/ai_core/tbe:/vllm-workspace/vllm"
export HF_HOME=/rl-state/hf HF_HUB_OFFLINE=1 WANDB_MODE=offline
export XDG_CACHE_HOME=/rl-state/cache TMPDIR=/rl-state/tmp
export TORCH_EXTENSIONS_DIR=/rl-state/torch_extensions
export MODEL_PATH=/inputs/model TRAIN_FILE=/inputs/train.parquet TEST_FILE=/inputs/test.parquet
export RUN_DIR="/rl-state/run/$tag" RAY_TMPDIR="/rl-state/tmp/$tag"
export EXPERIMENT_NAME="qwen4-veomni-$tag"
export TOTAL_TRAINING_STEPS=500 TRAIN_MAX_SAMPLES=10000
ulimit -l unlimited
cd /rl-state

log="/work/logs/veomni-$tag"
mkdir -- "$log"
mkdir -- "$RUN_DIR" "$log/aime2025"
exec > >(tee "$log/console.log") 2>&1
trap 'rc=$?; echo "$rc" > "$log/exit_code"' EXIT
python3 - <<'PY'
from importlib.util import find_spec
from pathlib import Path

for name, folder in (
    ("veomni", "/repos/VeOmni"),
    ("verl", "/repos/verl"),
    ("vllm", "/vllm-workspace/vllm"),
    ("vllm_ascend", "/vllm-workspace/vllm-ascend"),
):
    module = Path(find_spec(name).origin).resolve()
    print(name, module)
    if not module.is_relative_to(folder):
        raise RuntimeError(f"Unexpected {name} installation at {module}")
PY

# The recorded wrapper selects TP2 / DP2 / EP4 and checks the A3 kernels.
# Disable its diagnostic defaults for ordinary training.
recipe=/repos/VeOmni/experiments/qwen4_veomni_rl
numactl --interleave=all bash "$recipe/run_tp2_dp2_ep4_pr4_rows16.sh" \
    "trainer.validation_data_dir=$log/aime2025" \
    'global_profiler.steps=[]' actor_rollout_ref.rollout.profiler.enable=False \
    actor_rollout_ref.rollout.profiler.all_ranks=False
