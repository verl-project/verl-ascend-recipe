#!/usr/bin/env bash
# Populate a fresh directory. Existing checkouts are left untouched.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
src=${1:?Specify a new source directory}
mkdir "$src"
src=$(realpath "$src")
field() {
    sed -n "s/^$1=//p" "$here/REQUIRED_VERL.txt"
}
for spec in "verl VERL" "FSDPTurbo FSDP_TURBO" "vllm VLLM" "vllm-ascend VLLM_ASCEND" "MindSpeed-Ops MINDSPEED_OPS"; do
    read -r folder key <<< "$spec"
    prefix="${key}_"
    if [[ $key == VERL ]]; then prefix=""; fi
    remote=$(field "${prefix}UPSTREAM")
    commit=$(field "${prefix}COMMIT")
    repo="$src/$folder"
    git init -q "$repo"
    git -C "$repo" remote add origin "$remote"
    git -C "$repo" fetch --depth=1 origin "$commit"
    git -C "$repo" checkout --detach FETCH_HEAD
    [[ $(git -C "$repo" rev-parse HEAD) == "$commit" ]]
    if [[ $key == MINDSPEED_OPS ]]; then continue; fi
    patch="$here/$(field "${key}_PATCH")"
    git -C "$repo" apply --check "$patch"
    git -C "$repo" apply --index "$patch"
    [[ $(git -C "$repo" write-tree) == "$(field "${key}_TREE")" ]]
done
printf 'Prepared verified sources in %s\n' "$src"
