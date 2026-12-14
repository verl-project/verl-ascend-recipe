#!/usr/bin/env bash
set -euo pipefail

: "${HEAD_IP:?set the address reachable from both nodes}"
: "${NODE_IP:?set the local node address on the same network}"
: "${NODE_RANK:?set 0 for head or 1 for worker}"
recipe_examples=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$recipe_examples/runtime_env.sh"
peer=$HEAD_IP
if [[ $NODE_RANK == 0 ]]; then peer=${WORKER_IP:?set the worker address on the head}; fi
source "$recipe_examples/network_env.sh" "$peer"
[[ $MY_IP == "$NODE_IP" ]] || { echo 'NODE_IP differs from the selected peer route' >&2; exit 2; }
port=${RAY_PORT:-6379}
args=(--node-ip-address="$NODE_IP" --num-gpus=16 --resources='{"NPU":16}' --block)
case "$NODE_RANK" in
    0) exec ray start --head --port="$port" "${args[@]}" ;;
    1) exec ray start --address="$HEAD_IP:$port" "${args[@]}" ;;
    *) echo 'NODE_RANK must be 0 or 1' >&2; exit 2 ;;
esac
