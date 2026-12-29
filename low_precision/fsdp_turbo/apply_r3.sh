#!/usr/bin/env bash
# Apply the optional Python-only R3 backports after install.sh.
set -euo pipefail
recipe=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${WORK_DIR:-"$recipe/../../.."}
pending=()

check_patch() {
    local repo=$1 rev=$2 path="$root/$1" patch="$recipe/patch/${1,,}-r3.patch"
    if [[ $(git -C "$path" rev-parse HEAD) != "$rev" ]]; then
        echo "Unexpected $repo revision. Use the checkout from install.sh." >&2
        exit 1
    fi
    if git -C "$path" apply --reverse --check "$patch" 2>/dev/null; then
        echo "$repo already patched"
    else
        git -C "$path" apply --check "$patch"
        pending+=("$repo")
    fi
}

# Check all three trees before writing to any of them.
check_patch FSDPTurbo db33a84024bc263bb95f06e1353caf992060d4fe
check_patch verl 07ba1a854e57356ccf1c9d604898607a88e3da3e
check_patch vllm-ascend 59ebc4384b340065127e9b1e1bb73a257c51895e
for repo in "${pending[@]}"; do
    git -C "$root/$repo" apply "$recipe/patch/${repo,,}-r3.patch"
    echo "Patched $repo"
done
