#!/usr/bin/env bash
# Keep the command printed in the original tuning report usable.
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || exit 1
exec bash "$script_dir/../community-tasks/26-reinforce-plus-plus/run_qwen3_8b_rfpp_fsdp2_npu.sh" "$@"
