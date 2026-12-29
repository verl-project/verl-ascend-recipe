#!/usr/bin/env bash
# Qwen3.5-35B-A3B 20K RL — Performance-First Recipe (H3: 89.8% 4-bit)
#   - gate_up_proj : W4A4 (MXFP4) + RHT-32 + CX (scale_alg=2)
#   - down_proj    : W4A8 (FRACTAL_NZ_C0_16) + RHT-32 + CX (sensitive layers L1,2,5,6 in BF16;
#                    for long runs >=150-200 steps, consider adding tail layer L39 -> 1,2,5,6,39)
#   - dgrad/wgrad  : MXFP8 (no RHT)
#   - Rollout      : DP=8 / TP=1 / EP=1 (18.9 GiB weights vs BF16 64.6 GiB), ACLGraph FULL_DECODE_ONLY
#   - Verified on 8x Ascend 950DT (96 GB HBM, CANN 9.2.1):
#       S75 20K AIME avg 76.25% (-0.16 pp vs BF16), +26.8% vs BF16 TP=8, +13% S2 throughput vs BF16 TP=2/EP=1.
set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export W4A4_HYBRID_DOWN_PREC="${W4A4_HYBRID_DOWN_PREC:-w4a8}"
export W4A4_HYBRID_DOWN_BF16_LAYERS="${W4A4_HYBRID_DOWN_BF16_LAYERS:-1,2,5,6}"
export CKPTS_DIR="${CKPTS_DIR:-${HOME}/verl/ckpts/qwen3_5_35b_mxfp4_h3_perf}"

exec bash "${SCRIPT_DIR}/run_qwen3_5_35b_mxfp4_acc.sh" \
  trainer.experiment_name="qwen3_5_35b_mxfp4_h3_perf" \
  "$@"
