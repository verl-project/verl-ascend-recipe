#!/usr/bin/env bash
# Apply the Qwen4 R3 snapshot to a fresh upstream verl checkout.
set -euo pipefail

if (( $# > 1 )) || [[ -n ${1:-} && $1 != --prepare-only ]]; then
    echo "Usage: WORKSPACE_DIR=/path/to/workspace bash $0 [--prepare-only]" >&2
    exit 2
fi

recipe=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
field() {
    local value
    value=$(sed -n "s/^$1=//p" "$recipe/REQUIRED_VERL.txt")
    if [[ -z $value || $value == *$'\n'* ]]; then
        echo "Expected exactly one $1 in REQUIRED_VERL.txt" >&2
        exit 1
    fi
    printf '%s' "$value"
}

workspace=${WORKSPACE_DIR:-$PWD}
mkdir -p -- "$workspace"
dest=$(cd -- "$workspace" && pwd)/verl
upstream=$(field UPSTREAM)
commit=$(field COMMIT)
patch="$recipe/$(field VERL_PATCH)"
expected=$(field PATCHED_TREE)

# Reserve an empty destination before any Git operation.
if ! mkdir -- "$dest"; then
    echo "Choose a WORKSPACE_DIR without an existing verl checkout." >&2
    exit 1
fi
git -C "$dest" init -q
git -C "$dest" remote add origin "$upstream"
git -C "$dest" fetch --no-tags --depth=1 origin "$commit"
git -C "$dest" checkout -q --detach FETCH_HEAD
test "$(git -C "$dest" rev-parse HEAD)" = "$commit"
git -C "$dest" apply --index --check "$patch"
git -C "$dest" apply --index "$patch"
actual=$(git -C "$dest" write-tree)
if [[ $actual != "$expected" ]]; then
    echo "Unexpected patched verl tree: $actual (expected $expected)" >&2
    exit 1
fi
echo "Verified verl tree $actual in $dest"

if [[ ${1:-} != --prepare-only ]]; then
    python3 -m pip install --no-deps --no-build-isolation -e "$dest"
fi
