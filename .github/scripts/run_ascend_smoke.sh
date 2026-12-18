#!/usr/bin/env bash
set -euo pipefail

device_id=${NPU_DEVICE_ID:?Set NPU_DEVICE_ID to the reserved Ascend device number}
if [[ ! $device_id =~ ^(0|[1-9][0-9]*)$ || ! -c /dev/davinci$device_id ]]; then
    printf 'Invalid or missing Ascend device: %s\n' "$device_id" >&2
    exit 2
fi

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
image=${ASCEND_CI_IMAGE:-swr.cn-southwest-2.myhuaweicloud.com/base_image/ascend-ci/verl/verl:latest-vllm-a3-ubuntu}

exec docker run --rm --shm-size 16g \
    --device "/dev/davinci$device_id" \
    --device /dev/davinci_manager \
    --device /dev/devmm_svm \
    --device /dev/hisi_hdc \
    --mount type=bind,src=/usr/local/Ascend/driver,dst=/usr/local/Ascend/driver,readonly \
    --mount type=bind,src=/usr/local/dcmi,dst=/usr/local/dcmi,readonly \
    --mount type=bind,src=/usr/local/bin/npu-smi,dst=/usr/local/bin/npu-smi,readonly \
    --mount "type=bind,src=$repo_root,dst=/recipe,readonly" \
    --workdir /recipe \
    --env PYTHONDONTWRITEBYTECODE=1 \
    --env PYTHONPATH=/recipe \
    "$image" bash -c 'npu-smi info && python3 .github/scripts/ascend_smoke.py'
