# HunYuan4 Flash 在 Ascend 950DT 上的 GRPO 训练

本配方在单机 8 张 144 GiB 950DT 上训练完整的 42 层 HY4-Flash，使用 DAPO-Math-17k 文本题，每步 32 题，每题采样 8 次。训练端保留视觉塔、路由专家和 Host Engram。文本任务没有图像监督，推理端只加载语言模型。模型权重须包含 DFly 草稿层。

> **私有依赖**　需要获得授权的 vLLM-Ascend 私仓 HY4-Flash 运行时和配套的 vLLM 前置补丁。请向维护方获取适配此版本的 V2 runner、DFly 动态草稿长度、休眠唤醒时保留草稿权重、ND 专家布局以及 `rl_weight_loading_session` 支持。公开版插件无法单独复现。此目录不提供私仓源码、前置补丁、镜像、数据或模型权重。

## Required `verl` version

| 组件 | 版本及补丁 |
| --- | --- |
| 环境 | Linux arm64、Python 3.12、CANN 9.2.1、PyTorch 2.10.0、torch-npu 2.10.0.post7、Ray 2.60.0、MindSpeed |
| [verl](https://github.com/verl-project/verl/tree/07ba1a854e57356ccf1c9d604898607a88e3da3e) | [固定版本](REQUIRED_VERL.txt) 和 [verl.patch](patch/verl.patch) |
| [FSDPTurbo-hy](https://gitcode.com/wxy1105/FSDPTurbo-hy/commit/86cfa6305ecf0936417fb7570982ded38ef2e460) | `86cfa630` 和 [fsdpturbo.patch](patch/fsdpturbo.patch) |
| Transformers | HY4-Flash 快照 `c2ec850510a37978ea83df226589623d5f2be776`，tokenizers 0.23.3 |
| vLLM | `ba15685ab7f4f5fbed8630bbb7441f8837e76fbe`、配套前置补丁和 [vllm.patch](patch/vllm.patch) |
| vLLM-Ascend | 上述授权版本，与 vLLM、驱动及 CANN 配套安装 |

### 源码准备

在本目录执行。请先安装上述依赖，设置 `VLLM_SRC` 指向已经应用 HY4 前置补丁的 vLLM 源码根目录。前置补丁 SHA256 为 `8c2cbd19f847dafe1deb66902ce28fba0753cbcf38dae32b95802d62f8772120`。已集成三个补丁并设置 `HY4_RUNTIME` 的环境可直接准备数据。请勿重复打补丁。

```bash
set -e
recipe=$PWD
: "${VLLM_SRC:?set VLLM_SRC to the prepared source directory}"
src=$(mktemp -d)
git clone https://github.com/verl-project/verl.git "$src/verl"
git -C "$src/verl" checkout 07ba1a854e57356ccf1c9d604898607a88e3da3e
git clone https://gitcode.com/wxy1105/FSDPTurbo-hy.git "$src/turbo"
git -C "$src/turbo" checkout 86cfa6305ecf0936417fb7570982ded38ef2e460
git -C "$src/verl" apply --check "$recipe/patch/verl.patch"
git -C "$src/turbo" apply --check "$recipe/patch/fsdpturbo.patch"
git -C "$VLLM_SRC" apply --check "$recipe/patch/vllm.patch"
git -C "$src/verl" apply "$recipe/patch/verl.patch"
git -C "$src/turbo" apply "$recipe/patch/fsdpturbo.patch"
git -C "$VLLM_SRC" apply "$recipe/patch/vllm.patch"
export HY4_RUNTIME="$src/verl:$src/turbo:$VLLM_SRC"
export PYTHONPATH="$HY4_RUNTIME${PYTHONPATH:+:$PYTHONPATH}"
```

## 数据和启动

使用单机独占八卡，容器共享内存建议 64 GiB。CPU 保存 FP32 主权重和梯度，原运行环境启动前可用主机内存约 1.8 TiB。按本机网络设置 `RAY_HEAD` 和 `GLOO_SOCKET_IFNAME`。训练数据为 DAPO-Math-17k JSONL，每行包含单条 user 消息组成的 `prompt` 列表和整数字符串 `label`。已有同口径的 `train.parquet` 可跳过转换。

```bash
export MODEL_PATH=/model DATASET_DIR=/data OUTPUT_DIR=/output
python3 examples/prepare_dapo.py /datasets/dapo-math-17k.jsonl "$MODEL_PATH" "$DATASET_DIR"
bash examples/run_1node_950dt.sh
```

按 `no_think` 模板保留不超过 1024 token 的输入，最多生成 4096 token。训练使用 FSDP 8 和 EP 8，普通权重用 SGD（0.02），CPU 上的 Engram 表按行使用 AdamW（0.0003）。推理使用 TP 8 和 EP 8，保留参考采样配置的 DFly 11/7/4 档位。训练和推理按相同顺序分配专家。每次更新回传普通参数、本卡 64 个专家的权重和本步涉及的 Engram 行。首次加载检查完整权重，后续允许增量更新。

默认从头连续训练 60 步，不保存检查点。用 `TOTAL_STEPS=1` 可先试跑一步。按步读取 `$OUTPUT_DIR/grpo-*/verl.log` 中的 `critic/rewards/mean` 绘制训练奖励曲线。每个点代表 32 道题共 256 条回答的平均奖励，采样会导致曲线波动。
