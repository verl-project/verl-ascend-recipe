# syntax=docker/dockerfile:1.7
# Supply the Qwen4 training stack described in docker/README.md.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
ARG MAX_JOBS=6
ARG CARGO_BUILD_JOBS=4
ENV SRC=/opt/qwen4/src RECIPE=/opt/qwen4/recipe \
    SOC_VERSION=ascend950dt_9582 OMP_NUM_THREADS=1
WORKDIR /opt/qwen4/recipe

# Fail early on a mismatched PyTorch stack. Retain the image's CANN and Triton Ascend.
RUN test "$(uname -m)" = aarch64 && \
    python3 -c 'from importlib.metadata import version as v; import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and v("torch") == "2.13.0+cpu" and v("torch-npu") == "2.13.0.post1" else "Expected Python 3.12, torch 2.13.0+cpu and torch-npu 2.13.0.post1")'
COPY REQUIRED_VERL.txt ./
COPY patch/*.patch patch/
RUN <<'BASH'
#!/usr/bin/env bash
# Populate a fresh directory. Existing checkouts are left untouched.
set -euo pipefail
here="$RECIPE"
src="$SRC"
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
    git -C "$repo" fetch --no-tags --depth=1 origin "$commit"
    git -C "$repo" checkout --detach FETCH_HEAD
    [[ $(git -C "$repo" rev-parse HEAD) == "$commit" ]]
    if [[ $key == MINDSPEED_OPS ]]; then continue; fi
    patch="$here/$(field "${key}_PATCH")"
    git -C "$repo" apply --check --index "$patch"
    git -C "$repo" apply --index "$patch"
    tree=$(git -C "$repo" write-tree)
    if [[ $tree != "$(field "${key}_TREE")" ]]; then
        echo "$folder: unexpected tree after applying $patch ($tree)" >&2
        exit 1
    fi
    echo "$folder: verified $tree against $(field "${key}_REVIEW_COMMIT")"
    if [[ $key == VLLM_ASCEND ]]; then
        git -C "$repo" submodule update --init csrc/third_party/catlass
    fi
done
printf 'Prepared verified sources in %s\n' "$src"
BASH

# Build from the verified sources. Do not resolve another PyTorch or CUDA Triton.
RUN source /usr/local/Ascend/cann/set_env.sh && \
    source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 && \
    export CMAKE_BUILD_PARALLEL_LEVEL="$MAX_JOBS" && \
    VLLM_TARGET_DEVICE=empty python3 -m pip install --no-deps --no-build-isolation -e "$SRC/vllm" && \
    PYTHONPATH="$SRC/vllm:${PYTHONPATH:-}" VLLM_BATCH_INVARIANT=1 COMPILE_CUSTOM_KERNELS=1 \
        python3 -m pip install --no-deps --no-build-isolation -e "$SRC/vllm-ascend" && \
    test -f "$SRC/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash" && \
    python3 -m pip install --no-deps --no-build-isolation -e "$SRC/verl" -e "$SRC/FSDPTurbo"

ENV QWEN4_RL_ALIGNMENT=1 VLLM_BATCH_INVARIANT=0
ENV PYTHONPATH=$SRC/verl:$SRC/FSDPTurbo:$SRC/vllm-ascend:$SRC/vllm:$SRC/MindSpeed-Ops
RUN source /usr/local/Ascend/cann/set_env.sh && \
    source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 && \
    source "$SRC/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash" && \
    python3 "$SRC/vllm-ascend/vllm_ascend/qwen4_alignment/q4_textgr_chunks.py" && \
    python3 "$SRC/FSDPTurbo/fsdp_turbo/qwen4_alignment/q4_textgr_chunks.py" && \
    test -s "$SRC/vllm-ascend/vllm_ascend/qwen4_alignment/_vllm_ascend_textgr_chunks.so" && \
    test -s "$SRC/FSDPTurbo/fsdp_turbo/qwen4_alignment/_fsdp_turbo_textgr_chunks.so"
COPY examples/run_qwen4_35b_a3b_fsdp_turbo.sh examples/
CMD ["/bin/bash"]
