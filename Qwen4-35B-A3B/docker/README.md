# Qwen4 训练环境

从 `Qwen4-35B-A3B` 目录构建。将 `BASE_IMAGE` 设为已有的 ARM64 openEuler 24.03 训练开发镜像。镜像须包含 Git、编译工具链、CANN、ATB、两个 vLLM 仓库的构建依赖，以及 [环境检查脚本](../scripts/check_environment.py) 所列 Python 依赖。构建保留基础环境中的 PyTorch 和 Triton Ascend 版本，需要能访问 GitHub 和 GitCode。

```bash
docker build --build-arg BASE_IMAGE="${BASE_IMAGE:?set BASE_IMAGE}" -f docker/Dockerfile.qwen4_35b_a3b.950.openeuler24.03.rl -t qwen4-grpo:alignment-v2 .
```

按集群要求为容器分配八张卡，挂载驱动、BF16 模型、训练数据和可写输出目录。进入容器后执行以下检查。

```bash
cd /opt/qwen4/recipe
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
source "$SRC/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash"
python3 scripts/check_environment.py "$SRC"
```

检查通过后从 [准备 DAPO](../README.md#准备-dapo) 继续。请将 `OUT` 指向挂载的输出目录下的新子目录，保留逐步日志和一致性证据。
