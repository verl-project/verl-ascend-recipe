#!/usr/bin/env bash
# Run inside the matching A3 build image with the new checkouts mounted at /job/src.
set -euo pipefail
recipe=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd /job
test ! -e runtime/python || { echo "Use a fresh runtime directory" >&2; exit 1; }
mkdir -p runtime/{cache,hf,run,tmp,torch_extensions} logs

source_git() {
    local path="/job/src/$1"
    shift
    git -c safe.directory="$path" -C "$path" "$@"
}

check_sources() {
    local name key pin expected tree
    for name in VeOmni verl vllm vllm-ascend; do
        key=${name^^}
        key=${key//-/_}
        pin=${key}_COMMIT
        if [[ $key == VERL ]]; then pin=COMMIT; fi
        expected=$(awk -F= -v k="$pin" '$1 == k {print $2}' "$recipe/REQUIRED_VERL.txt")
        tree=$(awk -F= -v k="${key}_TREE" '$1 == k {print $2}' "$recipe/REQUIRED_VERL.txt")
        test "$(source_git "$name" rev-parse HEAD)" = "$expected"
        test "$(source_git "$name" rev-parse 'HEAD^{tree}')" = "$tree"
        test -z "$(source_git "$name" status --porcelain)"
    done
}

check_sources
# These build products are ignored by Git, including the generated version modules.
# Copying Python source directories from the image would bypass the pinned code.
src=/vllm-workspace
cp -a "$src/vllm/vllm/"{_version.py,vllm-rs} src/vllm/vllm/
ascend="$src/vllm-ascend/vllm_ascend"
dest=src/vllm-ascend/vllm_ascend
cp -a "$ascend/"{_version.py,_build_info.py,include,lib64} "$ascend/"*.so "$dest/"
# The checkout already owns the placeholder in this directory.
mkdir -p "$dest/_cann_ops_custom"
cp -a "$ascend"/_cann_ops_custom/* "$dest/_cann_ops_custom/"
check_sources

options=()
if [[ -d /job/wheels ]]; then
    options+=(--no-index --find-links=/job/wheels)
fi
python3 -m pip install --disable-pip-version-check --no-cache-dir --no-compile \
    --no-deps --no-build-isolation --require-hashes --target /job/runtime/python \
    "${options[@]}" -r "$recipe/docker/requirements-a3.txt"
