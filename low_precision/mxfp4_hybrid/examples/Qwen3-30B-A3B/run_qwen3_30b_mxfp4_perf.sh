#!/usr/bin/env bash
# Qwen3-30B-A3B DAPO 8K RL — Performance-First Recipe (H3+: W4A8 down_proj + MXFP8 wgrad + block24 recompute)
#   - Verified on 8x Ascend 950DT (96 GB HBM, CANN 9.2.1, 200 steps):
#       20K AIME avg 70.47% (#1 overall, +1.15 pp vs BF16-64 69.32%), gen 96.1 s (-10.2% vs BF16), peak 74.2 GB.
set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export W4A4_HYBRID_DOWN_PREC="${W4A4_HYBRID_DOWN_PREC:-w4a8}"
export W4A4_HYBRID_DOWN_BF16_LAYERS="${W4A4_HYBRID_DOWN_BF16_LAYERS:-0,1,3}"
export CKPTS_DIR="${CKPTS_DIR:-${HOME}/verl/ckpts/qwen3_30b_mxfp4_h3_perf}"

TF="actor_rollout_ref.actor.megatron.override_transformer_config"

exec bash "${SCRIPT_DIR}/run_qwen3_30b_mxfp4_acc.sh" \
  trainer.experiment_name="qwen3_30b_mxfp4_h3_perf" \
  ++"${TF}.recompute_method=block" \
  ++"${TF}.recompute_num_layers=24" \
  "$@"
