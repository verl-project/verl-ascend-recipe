#!/usr/bin/env bash
# Assemble the four source packages with the installed native extensions.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
pins="$here/REQUIRED_VERL.txt"
if (( $# > 1 )) || [[ $# == 1 && $1 != --check-only ]]; then
    echo "Usage: bash prepare.sh [--check-only]" >&2
    exit 2
fi
: "${SOURCE_ROOT:?Set SOURCE_ROOT to a dedicated directory for the four repositories}"
mkdir -p "$SOURCE_ROOT"
root=$(cd "$SOURCE_ROOT" && pwd)

field() {
    awk -F= -v key="$1" '$1 == key {print $2}' "$pins"
}

checkout() {
    local dest="$root/$1" url revision
    url=$(field "${2}UPSTREAM")
    revision=$(field "${2}COMMIT")
    [[ $revision =~ ^[a-f0-9]{40}$ && $url == https://* ]] || exit 1
    if [[ ! -e "$dest" ]]; then
        git init -q "$dest"
        git -C "$dest" fetch --depth=1 "$url" "$revision" ||
            git -C "$dest" fetch --depth=1 "$url" refs/heads/feat/qwen4-align6645
        git -C "$dest" checkout -q --detach "$revision"
    fi
    if [[ $(git -C "$dest" rev-parse HEAD) != "$revision" ]] ||
       [[ -n $(git -C "$dest" status --porcelain --untracked-files=normal) ]]; then
        echo "Expected a clean $1 checkout at $revision. Use a fresh SOURCE_ROOT." >&2
        exit 1
    fi
    echo "$1 $revision"
}

checkout verl ""
checkout vllm VLLM_
checkout vllm-ascend VLLM_ASCEND_
checkout FSDPTurbo FSDP_TURBO_

cd "$root"
python3 verl/tools/qwen4_alignment/prepare.py "$root" "$root/runtime" "$@"
if [[ -d "$root/runtime" && $# == 0 ]]; then
    cp "$pins" "$root/runtime/REQUIRED_VERL.txt"
fi
