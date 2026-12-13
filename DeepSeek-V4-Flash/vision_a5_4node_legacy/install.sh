#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: bash install.sh <new-source-directory> [patch-archive.zip]\n'
    printf '       bash install.sh --verify-only <patch-archive.zip>\n'
}

if [[ $# -eq 1 && "$1" == --help ]]; then
    usage
    exit 0
fi
if [[ $# -lt 1 || $# -gt 2 ]]; then
    usage >&2
    exit 2
fi

recipe=$(cd -- "$(dirname -- "$0")" && pwd)
lock="$recipe/manifests/source-lock.json"
replay="$recipe/tools/replay_source_patches.py"

if [[ "$1" == --verify-only ]]; then
    if [[ $# -ne 2 ]]; then
        usage >&2
        exit 2
    fi
    exec python3 "$replay" "$lock" "$2"
fi

if [[ -e "$1" || -L "$1" ]]; then
    printf 'Choose a new source directory: %s\n' "$1" >&2
    exit 2
fi

if [[ $# -eq 2 ]]; then
    exec python3 "$replay" "$lock" "$2" --output "$1"
fi

archive=$(mktemp)
trap 'rm -f -- "$archive"' EXIT
release=https://github.com/RiceOnlyPig/verl-ascend-recipe/releases/download/c05-post4-draft-inputs-v1
curl --fail --location --silent --show-error "$release/c05-post4-source-patches.zip" --output "$archive"
python3 "$replay" "$lock" "$archive" --output "$1"
