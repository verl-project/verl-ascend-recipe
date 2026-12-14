#!/usr/bin/env bash
# Run inside a provisioned Ascend image. No system packages are replaced.
set -euo pipefail
umask 077
if [[ -n "${GIT_DIR:-}${GIT_WORK_TREE:-}${GIT_INDEX_FILE:-}" ]]; then
    echo "Unset GIT_DIR, GIT_WORK_TREE and GIT_INDEX_FILE before installing" >&2
    exit 1
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
recipe=$(cd -- "$here/.." && pwd)
: "${WORKSPACE_DIR:?Set WORKSPACE_DIR to a new dedicated directory}"
case "${1:-}" in
    ""|--source-only|--runtime-only) ;;
    *) echo "Usage: bash setup/install.sh [--source-only|--runtime-only]" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || exit 2
mkdir -p -- "$WORKSPACE_DIR"
export WORKSPACE_DIR
if [[ -n "${LOCAL_REPOS_DIR:-}" ]]; then LOCAL_REPOS_DIR=$(cd "$LOCAL_REPOS_DIR" && pwd -P); fi
WORKSPACE_DIR=$(cd -- "$WORKSPACE_DIR" && pwd -P)
cd "$WORKSPACE_DIR"
names=(verl FSDPTurbo vllm vllm-ascend)
keys=(VERL FSDP_TURBO VLLM VLLM_ASCEND)

field() {
    awk -F= -v k="$1" '$1==k {print $2; n++} END {exit n!=1}' "$recipe/REQUIRED_VERL.txt"
}

for i in "${!names[@]}"; do
    name=${names[i]}
    key=${keys[i]}
    prefix=${key}_
    if [[ "$key" == VERL ]]; then prefix=; fi
    urls[i]=$(field "${prefix}UPSTREAM")
    commits[i]=$(field "${prefix}COMMIT")
    trees[i]=$(field "${key}_TREE")
    patch=$(field "${key}_PATCH")
    patches[i]="$recipe/$patch"
    if [[ "${1:-}" != --runtime-only && ( -e "$name" || -L "$name" ) ]]; then
        echo "Refusing to overwrite $WORKSPACE_DIR/$name" >&2
        exit 1
    fi
done

if [[ "${1:-}" != --runtime-only ]]; then
    for i in "${!names[@]}"; do
        name=${names[i]}
        revision=${commits[i]}
        if [[ -n "${LOCAL_REPOS_DIR:-}" ]]; then
            # Local Git mirrors must contain the pinned commits. Ignore their working files.
            git clone --no-checkout --no-tags --local "$LOCAL_REPOS_DIR/$name" "$name"
        else
            git init -q "$name"
            git -C "$name" remote add origin "${urls[i]}"
            if ! git -C "$name" fetch --no-tags --depth=1 origin "$revision"; then
                # Some hosts only advertise named refs.
                git -C "$name" fetch --no-tags origin
            fi
        fi
        git -C "$name" -c advice.detachedHead=false checkout --detach "$revision"
        git -C "$name" -c apply.whitespace=nowarn apply --check --index "${patches[i]}"
    done
    for i in "${!names[@]}"; do
        git -C "${names[i]}" -c apply.whitespace=nowarn apply --index "${patches[i]}"
    done
fi

for i in "${!names[@]}"; do
    name=${names[i]}
    [[ "$(git -C "$name" rev-parse HEAD)" == "${commits[i]}" &&
       "$(git -C "$name" write-tree)" == "${trees[i]}" ]] ||
        { echo "Wrong base or patched tree in $name" >&2; exit 1; }
    git -C "$name" diff --exit-code --quiet -- || { echo "Unstaged changes in $name" >&2; exit 1; }
    echo "Verified $name  ${trees[i]}"
done
if [[ "${1:-}" == --source-only ]]; then exit 0; fi

# Keep the image's native libraries and plugin entry points. Only overlay the four Python source trees.
if [[ ${INSTALL_TRAINING_DEPS:-0} == 1 ]]; then
    python3 "$here/runtime.py" deps
fi
python3 "$here/runtime.py" prepare
# shellcheck source=/dev/null
source "$here/env.sh"
python3 "$here/runtime.py" verify
echo "Ready. Use WORKSPACE_DIR=$WORKSPACE_DIR with the example launcher."
