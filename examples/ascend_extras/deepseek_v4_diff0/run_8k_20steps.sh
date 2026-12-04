#!/usr/bin/env bash
set -euo pipefail
export DIFF0_STEPS=20
export DIFF0_RESPONSE_TOKENS=8192
export DIFF0_LENGTHS=129,65
export DIFF0_WAIT_TIMEOUT=86400
export DIFF0_RUN=${DIFF0_RUN:-response8k-20steps-$(date +%Y%m%d-%H%M%S)}
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$SCRIPT_DIR/run.sh"
