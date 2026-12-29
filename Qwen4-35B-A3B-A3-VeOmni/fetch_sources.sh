#!/usr/bin/env bash
# Fetch only the pinned tip of each component, even when a branch moves.
set -euo pipefail

recipe=$(cd -- "$(dirname -- "$0")" && pwd)
lock="$recipe/REQUIRED_VERL.txt"
dest=${1:?Usage: bash fetch_sources.sh NEW_SOURCE_DIRECTORY}
mkdir -- "$dest"

field() {
    awk -F= -v key="$1" '$1 == key { print $2; found = 1; exit } END { if (!found) exit 1 }' "$lock"
}

url=$(field UPSTREAM)
fetch_component() {
    local name=$1 key=$2 pin=$3 dir="$dest/$1"
    local commit tree branch
    commit=$(field "$pin")
    tree=$(field "${key}_TREE")
    branch=$(field "${key}_BRANCH")
    [[ $commit =~ ^[0-9a-f]{40}$ && $tree =~ ^[0-9a-f]{40}$ ]]
    git init -q "$dir"
    git -C "$dir" config core.autocrlf false
    git -C "$dir" remote add -t "$branch" origin "$url"
    git -C "$dir" fetch -q --no-tags --depth=1 origin "$commit"
    git -C "$dir" checkout -q --detach FETCH_HEAD
    test "$(git -C "$dir" rev-parse HEAD)" = "$commit"
    test "$(git -C "$dir" rev-parse 'HEAD^{tree}')" = "$tree"
    test -z "$(git -C "$dir" status --porcelain)"
    printf '%-12s %s %s\n' "$name" "$commit" "$branch"
}

fetch_component verl VERL COMMIT
fetch_component VeOmni VEOMNI VEOMNI_COMMIT
fetch_component vllm VLLM VLLM_COMMIT
fetch_component vllm-ascend VLLM_ASCEND VLLM_ASCEND_COMMIT
