# HY4-Flash 在 Ascend 950DT 上的多模态 GRPO

本例在单机 8 张 96 GiB 950DT 上使用 Geometry3K 做 3 步训练，覆盖 42 层模型、视觉塔、路由专家和 Host Engram。默认关闭评估、保存和自动恢复，适合验证训练到推理的权重同步。不要把三步结果当作收敛指标。

> **私有依赖**　推理使用获得授权的 vLLM-Ascend 私仓 HY4-Flash 版本，包含预展开图像 token 处理、ND 权重加载和 `rl_weight_loading_session`。请向该实现的维护方获取匹配的运行时和配套 vLLM 前置补丁。这里不分发私仓代码、前置补丁或镜像。只安装公开版 vLLM-Ascend 无法复现。已集成这些修改的镜像可直接跳到「数据与启动」。

## Required `verl` version

版本以 [REQUIRED_VERL.txt](REQUIRED_VERL.txt) 为准。仓库根目录安装器只安装基础版本。使用源码时还需应用下表中的补丁。

| 组件 | 版本和用途 |
| --- | --- |
| 运行环境 | Linux arm64，Python 3.12，CANN 9.2.1，PyTorch 2.10.0，torch-npu 2.10.0.post7，Ray 2.60.0 |
| [verl](https://github.com/verl-project/verl/tree/07ba1a854e57356ccf1c9d604898607a88e3da3e) | `07ba1a85` + [verl.patch](patch/verl.patch)，适配处理器、FSDPTurbo actor、Host Engram 行更新、权重传输和推理暂停接口 |
| [FSDPTurbo-hy](https://gitcode.com/wxy1105/FSDPTurbo-hy/commit/86cfa6305ecf0936417fb7570982ded38ef2e460) | `86cfa630`，需要 HY4 模型、Host Engram 和稀疏 AdamW |
| Transformers | HY4-Flash 源码快照 `c2ec850510a37978ea83df226589623d5f2be776`，tokenizers 0.23.3 |
| vLLM | `ba15685ab7f4f5fbed8630bbb7441f8837e76fbe` + 配套 HY4 前置补丁 + [vllm.patch](patch/vllm.patch)，区分完整冷加载和增量同步 |
| vLLM-Ascend | 上述私有运行时，使用 V2 runner 和 FULL_DECODE_ONLY |

### 补丁范围

本配方已将两个运行时修复和回归测试合入 `patch/verl.patch`，只需在表中固定的 verl 版本上应用一次。FSDPTurbo-hy 直接使用表中提交。

| 触发条件 | 修复方式 |
| --- | --- |
| CPU offload 后单个权重超过传输桶容量，共享内存路径触发断言 | 用独立共享内存段传递大张量，保留接收端按本地专家分片加载的能力。发送端等接收确认后释放临时段，发送失败也清理。需为常驻桶和并发的大张量留出共享内存。 |
| vLLM 的包版本号和实际 `pause_generation` 接口不一致，导致权重更新前暂停失败 | 优先识别实际方法的 `mode` 或 `wait_for_inflight_requests` 参数。签名不可用或仅暴露通用参数时按版本选择，保留原有清缓存行为。 |

### 从源码准备

从本目录执行。先在匹配的 Ascend 环境中准备好已编译的 vLLM、私有插件、Transformers 快照及其依赖。将 `VLLM_SRC` 指向已经应用 HY4 前置补丁的源码根目录。前置补丁的 SHA256 为 `8c2cbd19f847dafe1deb66902ce28fba0753cbcf38dae32b95802d62f8772120`。若没有这些依赖，请先获取授权环境。

```bash
set -e
recipe=$PWD
: "${VLLM_SRC:?set VLLM_SRC to the prepared absolute source path}"
src=$(mktemp -d)
git clone https://github.com/verl-project/verl.git "$src/verl"
git -C "$src/verl" checkout 07ba1a854e57356ccf1c9d604898607a88e3da3e
git clone https://gitcode.com/wxy1105/FSDPTurbo-hy.git "$src/turbo"
git -C "$src/turbo" checkout 86cfa6305ecf0936417fb7570982ded38ef2e460
git -C "$src/verl" apply --check "$recipe/patch/verl.patch"
git -C "$VLLM_SRC" apply --check "$recipe/patch/vllm.patch"
git -C "$src/verl" apply "$recipe/patch/verl.patch"
git -C "$VLLM_SRC" apply "$recipe/patch/vllm.patch"
export HY4_RUNTIME="$src/verl:$src/turbo:$VLLM_SRC"
```

在安装好依赖的环境中，可以从当前终端运行补丁附带的回归测试。测试使用 CPU 张量和模拟的推理引擎，无需加载模型权重。

```bash
(
  cd "$src/verl"
  PYTHONPATH="$HY4_RUNTIME${PYTHONPATH:+:$PYTHONPATH}" python3 -m pytest -q \
    tests/utils/test_bucketed_weight_transfer.py \
    tests/workers/rollout/rollout_vllm/test_submitter_gate_on_cpu.py \
    -k 'oversized_shm or abort_prefers_explicit or abort_uses_compatible'
)
```

## 数据与启动

准备完整的 HY4-Flash 权重、配置、处理器和 tokenizer。使用 [Geometry3K](https://huggingface.co/datasets/hiyouga/geometry3k) 的原始 parquet，目录下应有 `data/train-*.parquet` 和 `data/validation-*.parquet` 各一个。已转换的数据可跳过第一条命令。

```bash
python3 examples/prepare_geometry3k.py /datasets/geometry3k /data
export MODEL_PATH=/model DATASET_DIR=/data OUTPUT_DIR=/output
bash examples/run_1node_950dt.sh --cfg job --resolve
bash examples/run_1node_950dt.sh
```

为容器提供 8 张空闲卡、匹配的驱动、足够的主机内存和至少 64 GiB 共享内存。模型与数据可只读挂载。每次运行在 `OUTPUT_DIR` 下新建 `grpo-*`，日志为 `verl.log`，样本在 `rollouts/`。脚本末尾可追加 Hydra 覆盖项，如 `trainer.total_training_steps=1`。

## 参数与验收

训练端使用 BF16、FSDP 8、EP 8 和 CPU offload。普通参数用 SGD（0.02），Host Engram 在 CPU 上用稀疏 AdamW（0.0003），仅同步更新行。推理端 TP 8、EP 8，保留 ND 权重和解码图地址。每步取 2 个问题，每题生成 4 条回答，提示和回答上限分别为 2048 和 256 token。评分使用 verl 的 Geometry3K 规则。

检查每步 `HY4 GRPO optimizer` 中专家、视觉和 Engram 的更新计数，以及 `HY4 GRPO rollout sync acknowledged`。组内奖励完全相同时，GRPO 优势和梯度可能为零。若权重加载缺项、图地址变化或回读不一致，请先核对私有运行时和两层 vLLM 补丁。

下表来自原始开发环境的三步训练。整理后的配方在八卡复验时于模型初始化阶段收到 `SIGTERM`，尚未完成端到端验证。表中数据仅供对照，复跑时会受采样影响。

| 步数 | 平均奖励 | 梯度范数 |
| --- | ---: | ---: |
| 1 | 0.3375 | 2.20965 |
| 2 | 0.1125 | 1.70891 |
| 3 | 0 | 0 |
