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

### 补丁解决的问题

- **verl** 适配 HY4 处理器和 FSDPTurbo Actor。根据有效 token 划分微批，在各 rank 间对齐反向次数，避免长上下文填充放大显存占用。按分片保存和恢复模型、优化器、稀疏行、随机状态和调度器。
- **FSDPTurbo** 修正 FP32 主权重与 BF16 专家计算之间的类型转换，在 CPU 累积专家梯度，处理分片梯度范数。Host Engram 在 CPU 上保留 FP32 主表和 AdamW 状态，避免原地运算同时修改用于比较的旧值。
- **训推同步** 采用 896 MiB 双缓冲桶，超大张量走单独的共享内存段，接收确认后释放。按实际接口签名调用暂停方法。热更新只写目标模型，按本地专家布局更新权重，按行写回 Engram，检查草稿参数和绑定关系。vLLM 补丁对冷加载保留完整性校验，允许后续增量更新。

## 数据与启动

输入 JSONL 的每行含单条 user 消息组成的 `prompt` 列表和整数字符串 `label`。使用模型的 `no_think` 模板过滤超过 1024 token 的题目，保留负整数答案。参考数据共 17,398 题，过滤后为 17,390 题。已准备好相同结构的 `train.parquet` 时跳过转换。

```bash
export MODEL_PATH=/model DATASET_DIR=/data OUTPUT_DIR=/output
python3 examples/prepare_dapo.py /datasets/dapo-math-17k.jsonl "$MODEL_PATH" "$DATASET_DIR"
bash examples/run_1node_950dt.sh --cfg job --resolve
bash examples/run_1node_950dt.sh
```

使用独占的单机八卡和 64 GiB 共享内存，参考环境启动前主机可用内存超过 1,850,000,000 KiB。单个检查点约 960 GB，建议为每次保存预留至少 1.2 TB 可用本地磁盘。每次启动都会在 `OUTPUT_DIR` 下创建独立的 `grpo-*` 目录，包含 `verl.log`、`rollouts/` 和 `checkpoints/`。按实际网络设置 `RAY_HEAD` 为本机通信地址、`GLOO_SOCKET_IFNAME` 为对应网卡名。默认 CPU 亲和性适用于原 192 核拓扑，其他拓扑请设置 `HY4_RANK_LOCAL=0`。

默认从头跑 60 步，最后保存一次。复现两阶段流程时，用下列命令替代上面的训练命令。将第二条命令的路径换为第一次输出的真实目录。只加载可信检查点，保持模型、数据顺序、并行规模和优化器一致。

```bash
TOTAL_STEPS=30 bash examples/run_1node_950dt.sh
RESUME_FROM=/output/grpo-XXXXXXXX/checkpoints/global_step_30 TOTAL_STEPS=60 bash examples/run_1node_950dt.sh
```

`TOTAL_STEPS` 是目标总步数。续训前检查 `LOCAL_READY`、`data.pt` 及 `actor/hy4_rank_{0..7}.pt`，恢复后核对 8 条 `HY4 RESUMED_RANK`。快速验证可用 `TOTAL_STEPS=1 SAVE_FREQ=-1` 关闭保存。训练文件同时用作框架要求的验证输入，默认不执行验证。

## 配置与验收

训练端使用 FSDP 8、EP 8，普通参数使用无动量 SGD（0.02），Host Engram 使用稀疏 AdamW（0.0003）。推理端使用 TP 8、EP 8、BF16 eager，最大并发 256，回答上限 4096 token，KV 缓存每卡 20 GiB。DFly 按并发 1–64、65–192、193–256 分别提议 11、7、4 个 token。微批划分依赖每个 rank 的 32 条回答，请保持 32 × 8 的采样配置。

逐步检查 `HY4 GRPO optimizer` 和 `HY4 GRPO rollout sync acknowledged`，保存时确认 8 个分片和数据加载器状态完整。原开发环境从第 30 步续跑至第 60 步，续训期间采样显存峰值约 143.86 GiB，接近单卡容量。不同运行时、输入长度或并发设置可能导致显存不足。该记录来自开发环境，不能替代新环境的端到端验收。
