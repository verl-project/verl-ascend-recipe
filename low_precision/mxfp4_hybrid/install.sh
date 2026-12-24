#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_FILE="${SCRIPT_DIR}/patches/verl_mxfp4_mxfp8_reload.diff"
VERL_DIR="${VERL_DIR:-/verl}"

if [ ! -d "${VERL_DIR}" ]; then
  echo "ERROR: VERL_DIR=${VERL_DIR} does not exist. Set VERL_DIR=/path/to/verl and rerun." >&2
  exit 1
fi

if [ ! -f "${PATCH_FILE}" ]; then
  echo "ERROR: Missing patch file ${PATCH_FILE}." >&2
  exit 1
fi

cd "${VERL_DIR}"
if git apply --reverse --check "${PATCH_FILE}" >/dev/null 2>&1; then
  echo "[mxfp4_hybrid] verl_mxfp4_mxfp8_reload.diff is already applied in ${VERL_DIR}."
else
  echo "[mxfp4_hybrid] Applying ${PATCH_FILE} to ${VERL_DIR}..."
  git apply --whitespace=nowarn "${PATCH_FILE}"
fi

# Hard verification: confirm the in-place zero-copy MXFP4/MXFP8 reload path is present.
TARGET_FILE="${VERL_DIR}/verl/workers/rollout/vllm_rollout/utils.py"
if ! grep -q "Ascend MXFP8/MXFP4 prepared" "${TARGET_FILE}"; then
  echo "ERROR: Reload verification failed on ${TARGET_FILE}." >&2
  exit 1
fi

echo "[mxfp4_hybrid] Install & reload self-check PASSED."
echo "[mxfp4_hybrid] Prepend hooks before launch: export PYTHONPATH=${SCRIPT_DIR}/hooks:\${PYTHONPATH:-}"
