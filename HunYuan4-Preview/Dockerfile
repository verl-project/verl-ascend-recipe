ARG HY4_RUNTIME_IMAGE=hunyuan4-preview-ascend:deps-v19
FROM ${HY4_RUNTIME_IMAGE}
WORKDIR /workspace
COPY baseline.sha256 README.md REQUIRED_VERL.txt /opt/hunyuan4-preview/
COPY patch/ /opt/hunyuan4-preview/patch/
COPY examples/ /opt/hunyuan4-preview/examples/
RUN set -eu; \
    sha256sum --check /opt/hunyuan4-preview/baseline.sha256; \
    for mapping in verl:verl vllm:vllm mindspeed-bridge:MindSpeed-Bridge megatron-lm:MindSpeed-Bridge/3rdparty/Megatron-LM; do \
        repo="/workspace/${mapping#*:}"; delta="/opt/hunyuan4-preview/patch/${mapping%%:*}.patch"; \
        cd "$repo"; git apply --no-index --check "$delta"; git apply --no-index "$delta"; \
    done; \
    chmod 755 /opt/hunyuan4-preview/examples/*.sh
CMD ["bash", "/opt/hunyuan4-preview/examples/run_grpo.sh"]
