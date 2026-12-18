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
COPY scripts/prepare.sh scripts/
RUN bash scripts/prepare.sh "$SRC"

# Build from the verified sources. Do not resolve another PyTorch or CUDA Triton.
RUN source /usr/local/Ascend/cann/set_env.sh && \
    source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 && \
    export CMAKE_BUILD_PARALLEL_LEVEL="$MAX_JOBS" && \
    VLLM_TARGET_DEVICE=empty python3 -m pip install --no-deps --no-build-isolation -e "$SRC/vllm" && \
    PYTHONPATH="$SRC/vllm:${PYTHONPATH:-}" VLLM_BATCH_INVARIANT=1 COMPILE_CUSTOM_KERNELS=1 \
        python3 -m pip install --no-deps --no-build-isolation -e "$SRC/vllm-ascend" && \
    test -f "$SRC/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash" && \
    python3 -m pip install --no-deps --no-build-isolation -e "$SRC/verl" -e "$SRC/FSDPTurbo"

COPY scripts/ scripts/
COPY alignment/ alignment/
COPY examples/ examples/
ENV QWEN4_RL_ALIGNMENT=1 VLLM_BATCH_INVARIANT=0
ENV PYTHONPATH=$RECIPE/alignment:$RECIPE/runtime/q4_textgr_chunks:$SRC/verl:$SRC/FSDPTurbo:$SRC/vllm-ascend:$SRC/vllm:$SRC/MindSpeed-Ops
RUN source /usr/local/Ascend/cann/set_env.sh && \
    source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 && \
    source "$SRC/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash" && \
    python3 scripts/build_textgr_chunks.py "$RECIPE" && \
    test -s runtime/q4_textgr_chunks/q4_textgr_chunks.so
CMD ["/bin/bash"]
