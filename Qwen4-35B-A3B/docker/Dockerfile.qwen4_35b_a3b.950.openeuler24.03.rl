ARG BASE_IMAGE
FROM ${BASE_IMAGE}
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
WORKDIR /opt/qwen4/recipe
ENV SRC=/opt/qwen4/src RECIPE=/opt/qwen4/recipe
COPY REQUIRED_VERL.txt ./
COPY scripts/prepare.sh scripts/
RUN bash scripts/prepare.sh "$SRC"
RUN source /usr/local/Ascend/cann/set_env.sh && \
    source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 && \
    VLLM_TARGET_DEVICE=empty python3 -m pip install --no-deps --no-build-isolation -e "$SRC/vllm" && \
    COMPILE_CUSTOM_KERNELS=1 python3 -m pip install --no-deps --no-build-isolation -e "$SRC/vllm-ascend"
COPY scripts/ scripts/
COPY alignment/ alignment/
COPY examples/ examples/
ENV QWEN4_RL_ALIGNMENT=1
ENV PYTHONPATH=$RECIPE/alignment:$RECIPE/runtime/q4_textgr_chunks:$SRC/verl:$SRC/FSDPTurbo:$SRC/vllm-ascend:$SRC/vllm:$SRC/MindSpeed-Ops
RUN source /usr/local/Ascend/cann/set_env.sh && \
    source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 && \
    python3 scripts/build_textgr_chunks.py "$RECIPE"
CMD ["/bin/bash"]
