# Qwen4-35B-A3B 的 GRPO 训练与逐 token 一致性验证

本示例使用含逐层嵌入（Per-Layer Embedding，PLE）的 `qwen4_moe` 全层 BF16 权重。verl 负责组相对策略优化（Group Relative Policy Optimization，GRPO），FSDPTurbo 负责策略模型和参考模型，vLLM 与 vLLM-Ascend 负责生成。本方案面向这里的单机八卡、纯文本、单条序列微批次配置。请在独立源码目录中使用。

## Required `verl` version

本示例基于 [@xssty123](https://github.com/xssty123) 在 [#225](https://github.com/verl-project/verl-ascend-recipe/pull/225) 中贡献的 Qwen4 FSDPTurbo GRPO 训练方案，沿用其启动脚本和四仓补丁流程，并增加训推一致性校验。

三个 GitHub 评审来源于 `wangx700:feat/qwen4-rl-alignment-v2`，FSDPTurbo 来源于 GitCode 合并请求 !605。构建时仅拉取各评审的上游基线，应用本地补丁并校验 Git 树。无需拉取评审分支或额外应用 #252、verl #9281 的改动。

下表的文件数按各补丁统计。基线为补丁应用前的提交，评审提交链接指向对应补丁。完整版本与目标树见 [REQUIRED_VERL.txt](REQUIRED_VERL.txt)。仓库根目录的 `install_verl.sh` 仅安装未打补丁的 verl 基线。

| 组件与评审 | 文件数 | 上游基线 | 评审提交与补丁 | 负责的功能 |
| --- | ---: | --- | --- | --- |
| [vllm #75272](https://github.com/vllm-project/vllm/pull/75272) | 12 | `bc3fd8af` | [`ae533b49`](patch/vllm.patch) | 预填充调度、图选择与四路归约 |
| [vllm-ascend #26825](https://github.com/vllm-project/vllm-ascend/pull/26825) | 32 | `72a3fb8b` | [`988d7dac`](patch/vllm_ascend.patch) | 稀疏注意力、门控递推与图元数据 |
| [verl #9332](https://github.com/verl-project/verl/pull/9332) | 27 | `7335a578` | [`f65e2606`](patch/verl.patch) | PLE 分片加载、独立评分与权重发布审计 |
| [FSDPTurbo #605](https://gitcode.com/Ascend/FSDPTurbo/merge_requests/605) | 39 | `76ae2375` | [`2d17840f`](patch/fsdp_turbo.patch) | 专家分发与可求导前向 |

MindSpeed-Ops 固定为 `ad91dee6`，仅通过 Python 源码导入。训练入口在启动前为主进程和 Ray 工作进程设置 `QWEN4_RL_ALIGNMENT=1`。四仓通过各自包中的 `qwen4_alignment` 导入实现。vLLM 负责调度和图选择，vLLM-Ascend 读取同一份调度状态，FSDPTurbo 独立维护训练侧状态，verl 负责评分与发布审计。FSDPTurbo 和 vLLM-Ascend 各自携带 TextGR 分块扩展源码。安装各评审分支时无需额外检出 Recipe 的 Python 模块。

## 准备环境

按[镜像构建与启动指南](docker/README.md) 准备环境，进入容器后从 `/opt/qwen4/recipe` 执行后续命令。镜像内已应用四份补丁并预编译两个 TextGR 扩展。直接安装已含改动的四个评审提交时请跳过补丁步骤，未预编译的扩展首次导入时使用 PyTorch 扩展缓存构建，需配套 CANN 头文件、编译器和 Ninja。

## 准备 DAPO

训练集为 DAPO-Math-17k，使用数据快照 `65877096c24ffa7abc4e4fa5edb95cf3413a5674` 中含有 `data_source=math_dapo`、`prompt`、`reward_model.ground_truth` 和 `extra_info.index` 的训练 Parquet 文件。数据清单记录的源文件 SHA-256 为 `534375d6bb8630d22ab46a56e11f2ffec1d288d8f7d04099bc82d68948705941`。将 `DAPO_PARQUET` 设为本地文件路径。按题号去重后共 17,917 题。脚本保持原始顺序，将末尾 30 个题号单独留给末次策略的独立评分，其余 17,887 条用于构建训练集。分词后按 1,024 的提示上限过滤，关闭随机打乱。

```bash
bash examples/run_qwen4_35b_a3b_fsdp_turbo.sh --prepare-data "$DAPO_PARQUET" "$PWD/data"
export TRAIN_FILE="$PWD/data/dapo_train.jsonl"
export PROBE_FILE="$PWD/data/dapo_probe.jsonl"
```

## 启动与计分

将 `MODEL_PATH` 指向完整 BF16 检查点。每步使用 16 条提示，每条采样 5 次，输入和输出上限分别为 1,024 和 2,048 个 token。训练启用全分片数据并行、专家并行、词表并行，三者并行度均为 8。生成使用两个张量并行度为 4 的副本。学习率为 `1e-6`，KL 散度损失系数为 `0.01`。关闭前缀缓存及路由回放。

```bash
export MODEL_PATH=/path/to/Qwen4-35B-A3B
# 仅检查文件、模型类型、并行参数并打印命令。正式运行前可先用独立输出目录跑两步。
TOTAL_TRAINING_STEPS=2 bash examples/run_qwen4_35b_a3b_fsdp_turbo.sh --dry-run
OUT="/opt/qwen4/runs/smoke" TOTAL_TRAINING_STEPS=2 bash examples/run_qwen4_35b_a3b_fsdp_turbo.sh
export OUT="/opt/qwen4/runs/dapo-80"
TOTAL_TRAINING_STEPS=80 \
    bash examples/run_qwen4_35b_a3b_fsdp_turbo.sh
```

DAPO 使用 verl 内置奖励。默认关闭验证集评测和检查点保存。训练完成后对留出的 16 条提示做一次独立评分，仅检查最后发布的策略。保留原始证据需要额外存储空间。逐步指标、双链路审计、策略发布检查和训练奖励趋势的命令见[实验分析工具](https://github.com/wangx700/Transmission-Transfer-Station/tree/de55b41d1870774f9a89194effb334d1b15c815e/模型档案/qwen4/train-inference-consistency/grpo-tools)。训练入口独立生成证据，不依赖这些分析工具。

## 如何核对一致性

本示例将修改限制在单独检出的四个源码树内。训练端与生成端分别计算归一化、分块门控递推、稀疏注意力和专家输出。在该版本的 vLLM-Ascend 中，大批量预填充可能经原地通信绕过 vLLM 的归约封装。对四路并行、宽度 2,048 的 BF16 张量按行分块，约束加法次序。归约与算子实现见上表的 vLLM 和 vLLM-Ascend 评审。分块边界依赖通信实现，改变拓扑和运行库后需要重新核验。

生成结束时，verl 的同步采样路径收到完成通知后重新检查可用样本，保留原有超时检查。训练端使用 AscendC 门控递推与因果卷积，策略参数驻留，AdamWSwap 分配优化器状态。数据集使用 DAPO，训练目标为 GRPO，没有开启动态过滤。

1. 生成端返回采样 token 的对数概率。训练端对相同的提示与回答独立前向，在 `trainer_base._compute_old_log_prob` 处提取有效回答位置。禁用绕过独立评分的选项。
2. 在 `ppo_loss` 内比较同一批样本的独立评分与带梯度前向。校验直接比较 FP32 的 32 位表示，保留真实 mask 和因果位置。检测到差异时，原始张量和首个差异写入 `evidence/`，作业失败退出。原始文件包含模型输入，应保存在受控目录。
3. 每次更新后核对第 0 层的归一化和投影权重样本，检查生成副本的派生参数是否同步。此项抽查无法替代逐 token 检查。最后一次发布后额外对 16 条留出提示单独评分，不更新权重或计入训练奖励。

## 性能口径

`timing_s/gen` 是采集生成批次的墙钟耗时。`timing_s/update_actor` 包含带梯度前向、反向和优化器更新。独立评分、参考模型、发布权重分别记录在 `timing_s/old_log_prob`、`timing_s/ref` 和 `timing_s/update_weights`。稳态汇总排除首步及验证步骤。自然生成的长度会变化，需要同时查看有效输出 token 数。

固定负载对照使用[中转站的性能脚本](https://github.com/wangx700/Transmission-Transfer-Station/tree/de55b41d1870774f9a89194effb334d1b15c815e/模型档案/qwen4/train-inference-consistency/grpo-tools)，在独立的原生和配套分支环境中交叉测试。该测试固定每个请求输入 1,024、输出 2,048 个 token。仅固定负载测试忽略提前结束标记。每个并发点先预热一轮，核对输入摘要、完成数量和输出长度后比较耗时与吞吐。

## 历史实验与新版验收范围

以下数据来自 #252 的原始实验环境（verl `796b9570`、FSDPTurbo `d911e5bd`、vLLM `ebf0f0c0`、vLLM-Ascend `0ec97ef2` 加配套补丁）。新版四个评审提交仍需重新验证两条链路、末次策略和性能。

另一次 GSM8K 训练每步 2 题、每题 4 条回答，最多生成 128 个 token，关闭验证集。200 步内，一致性版训练奖励均值 0.675，两条链路在 147,630 个有效位置均无差异。原生 align0000 + R3 训练奖励均值 0.664375，生成与旧策略评分在 149,253 个位置中有 85,087 个存在差异。该实验使用独立启动参数，不能与下文 DAPO 的奖励直接比较。

### DAPO 与固定负载

以下是一次训练中已完成的前 80 步。生成与旧策略独立评分、旧策略与更新前向分别比较 9,816,153 个有效回答位置，覆盖 6,400 条回答。两条链路的 FP32 位差数均为 0，未匹配行数为 0。训练奖励前 10 步均值为 −0.410，第 71–80 步为 +0.095。任务在第 81 步完成后手动停止，证据按已完成前缀检查。未执行该次运行的末次独立评分。复验时曾开启周期评测，本示例已关闭，使用相同的训练数据前缀。奖励反映训练题目的表现，不能据此推断泛化能力。

下表比较固定 1,024 输入和 2,048 输出时各请求批次的平均完成耗时，变化为一致性版相对原生版的耗时变化，负值表示更快。每点由两组四卡交叉测试，每组预热后测三轮。每步 80 个请求均分到两个副本时，对应每副本 40 个请求。

| 每副本请求数 | 原生（秒） | 一致性（秒） | 耗时变化 |
| ---: | ---: | ---: | ---: |
| 40 | 34.373 | 33.943 | −1.25% |
| 32 | 30.189 | 30.355 | +0.55% |
| 64 | 36.830 | 37.209 | +1.03% |

在相同训练批次设置下，两组均启用 AscendC 门控递推、因果卷积和 AdamWSwap。取两者都有的第 2–4 步，平均策略更新从 33.56 秒降到 24.81 秒，整步从 103.52 秒降到 83.96 秒。自然停止会改变输出长度，短窗口无法分离单个优化的贡献。固定负载结果只支持主测点耗时没有增加，另外两个并发点仍有小幅回退。
