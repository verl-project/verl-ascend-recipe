# Qwen4-35B-A3B 的 GRPO 训练与逐 token 一致性验证

本示例使用含逐层嵌入（Per-Layer Embedding，PLE）的 `qwen4_moe` 全层 BF16 权重。verl 负责组相对策略优化（Group Relative Policy Optimization，GRPO），FSDPTurbo 负责策略模型和参考模型，vLLM 与 vLLM-Ascend 负责生成。本方案面向这里的单机八卡、纯文本、单条序列微批次配置。请在独立源码目录中使用。

## Required `verl` version

本版沿用 [#225](https://github.com/verl-project/verl-ascend-recipe/pull/225) 的四仓补丁流程。三个 GitHub 评审来源于 `wangx700:feat/qwen4-rl-alignment-v2`，FSDPTurbo 来源于 GitCode 合并请求 !605。构建时仅拉取各评审的上游基线，应用本地补丁并校验 Git 树。无需拉取评审分支或额外应用 #252、verl #9281 的改动。

下表的文件数按各补丁统计。基线为补丁应用前的提交，评审提交链接指向对应补丁。完整版本与目标树见 [REQUIRED_VERL.txt](REQUIRED_VERL.txt)。仓库根目录的 `install_verl.sh` 仅安装未打补丁的 verl 基线。

| 组件与评审 | 文件数 | 上游基线 | 评审提交与补丁 | 负责的功能 |
| --- | ---: | --- | --- | --- |
| [vllm #75272](https://github.com/vllm-project/vllm/pull/75272) | 4 | `bc3fd8af` | [`5d5b545f`](patch/vllm.patch) | 预填充调度、图选择与四路归约 |
| [vllm-ascend #26825](https://github.com/vllm-project/vllm-ascend/pull/26825) | 10 | `72a3fb8b` | [`0fbbc6d9`](patch/vllm_ascend.patch) | 稀疏注意力、门控递推与图元数据 |
| [verl #9332](https://github.com/verl-project/verl/pull/9332) | 20 | `7335a578` | [`d41958e1`](patch/verl.patch) | PLE 分片加载、独立评分与权重发布审计 |
| [FSDPTurbo #605](https://gitcode.com/Ascend/FSDPTurbo/merge_requests/605) | 4 | `76ae2375` | [`6fab45e8`](patch/fsdp_turbo.patch) | 专家分发与可求导前向 |

MindSpeed-Ops 固定为 `ad91dee6`，仅通过 Python 源码导入。训练入口在启动前为主进程和 Ray 工作进程设置 `QWEN4_RL_ALIGNMENT=1`。保留本目录的 `alignment/` 和本地编译的分块算子。

## 准备环境

可按 [镜像构建指南](docker/README.md) 准备环境，或直接执行本节的源码安装步骤。

使用 Python 3.12、`torch==2.13.0+cpu`、`torch-npu==2.13.0.post1`、`transformers==5.26.0`，以及匹配的 CANN、fla_npu、cann_ops_transformer 与 Triton Ascend。先按相应版本的安装指南配置 CANN 和 ATB，再执行以下命令。两个 vLLM 仓库需要完成编译和安装，单独复制 Python 文件无法提供自定义算子。

```bash
cd Qwen4-35B-A3B
export RECIPE="$PWD"
export SRC="$PWD/../qwen4-sources"
bash scripts/prepare.sh "$SRC"
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
# 使用已满足下述依赖的独立环境，保持固定的 torch 与 torch-npu 版本。
export QWEN4_RL_ALIGNMENT=1
export SOC_VERSION=ascend950dt_9582
VLLM_TARGET_DEVICE=empty python3 -m pip install --no-deps --no-build-isolation -e "$SRC/vllm"
VLLM_BATCH_INVARIANT=1 COMPILE_CUSTOM_KERNELS=1 python3 -m pip install --no-deps --no-build-isolation -e "$SRC/vllm-ascend"
python3 -m pip install --no-deps --no-build-isolation -e "$SRC/verl" -e "$SRC/FSDPTurbo"
source "$SRC/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash"
export PYTHONPATH="$RECIPE/alignment:$RECIPE/runtime/q4_textgr_chunks:$SRC/verl:$SRC/FSDPTurbo:$SRC/vllm-ascend:$SRC/vllm:$SRC/MindSpeed-Ops:${PYTHONPATH:-}"
python3 scripts/build_textgr_chunks.py "$RECIPE"
python3 scripts/check_environment.py "$SRC"
```

`prepare.sh` 创建新的源码目录，核对完整基线提交，应用四份补丁并校验结果与评审的 Git 树一致，校验失败时退出。扩展 `q4_textgr_chunks` 在本地编译，训练入口将其和 [alignment](alignment) 加入工作进程的导入路径。扩展只负责按约定的分块调用文本门控残差算子。

复验使用 CANN 9.3、已编译的 vLLM-Ascend 扩展及配套的自定义算子。上面的编辑安装命令适用于已具备编译依赖的环境。若已有同一源代码和二进制接口的扩展，可以复用。检查脚本列出验证时的库版本，包括 `flash-linear-attention-npu-a5`、`cann-ops-transformer`、`triton-ascend` 和 `TransferQueue`，并检查实际导入位置。MindSpeed-OPS 只需要 Python 源码。

## 准备 DAPO

训练集为 DAPO-Math-17k，使用数据快照 `65877096c24ffa7abc4e4fa5edb95cf3413a5674` 中含有 `data_source=math_dapo`、`prompt`、`reward_model.ground_truth` 和 `extra_info.index` 的训练 Parquet 文件。数据清单记录的源文件 SHA-256 为 `534375d6bb8630d22ab46a56e11f2ffec1d288d8f7d04099bc82d68948705941`。将 `DAPO_PARQUET` 设为本地文件路径。按题号去重后共 17,917 题。脚本保持原始顺序，将末尾 30 个题号单独留给末次策略的独立评分，其余 17,887 条用于构建训练集。分词后按 1,024 的提示上限过滤，关闭随机打乱。

```bash
python3 scripts/prepare_data.py "$DAPO_PARQUET" "$PWD/data"
export TRAIN_FILE="$PWD/data/dapo_train.jsonl"
export PROBE_FILE="$PWD/data/dapo_probe.jsonl"
```

## 启动与计分

将 `MODEL_PATH` 指向完整 BF16 检查点。每步使用 16 条提示，每条采样 5 次，输入和输出上限分别为 1,024 和 2,048 个 token。训练启用全分片数据并行、专家并行、词表并行，三者并行度均为 8。生成使用两个张量并行度为 4 的副本。学习率为 `1e-6`，KL 散度损失系数为 `0.01`。关闭前缀缓存及路由回放。

```bash
export MODEL_PATH=/path/to/Qwen4-35B-A3B
# 仅检查文件、模型类型、并行参数并打印命令。正式运行前可先用独立输出目录跑两步。
TOTAL_TRAINING_STEPS=2 bash examples/run_qwen4_35b_a3b_fsdp_turbo.sh --dry-run
OUT="$PWD/runs/smoke" TOTAL_TRAINING_STEPS=2 bash examples/run_qwen4_35b_a3b_fsdp_turbo.sh
export OUT="$PWD/runs/dapo-80"
TOTAL_TRAINING_STEPS=80 \
    bash examples/run_qwen4_35b_a3b_fsdp_turbo.sh
python3 scripts/metrics.py "$OUT"
python3 scripts/audit_run.py "$OUT" 80 "$OUT/audit.json" --final-policy-probe
python3 scripts/audit_policy.py "$OUT/evidence" "$OUT/policy.json" --steps 80
python3 scripts/trend.py "$OUT"
```

DAPO 使用 verl 内置奖励。默认关闭验证集评测和检查点保存。训练完成后对留出的 16 条提示做一次独立评分，仅检查最后发布的策略。保留原始证据需要额外存储空间。`audit_run.py` 检查双链路逐位一致性、覆盖率和每一步的梯度。`audit_policy.py` 检查权重发布。`trend.py` 按 10 步汇总训练奖励，改变步数时请同步修改三个脚本的步数参数。

## 如何核对一致性

本示例将修改限制在单独检出的四个源码树内。训练端与生成端分别计算归一化、分块门控递推、稀疏注意力和专家输出。在该版本的 vLLM-Ascend 中，大批量预填充可能经原地通信绕过 vLLM 的归约封装。对四路并行、宽度 2,048 的 BF16 张量按行分块，约束加法次序。归约与算子实现见上表的 vLLM 和 vLLM-Ascend 评审。分块边界依赖通信实现，改变拓扑和运行库后需要重新核验。

生成结束时，verl 的同步采样路径收到完成通知后重新检查可用样本，保留原有超时检查。训练端使用 AscendC 门控递推与因果卷积，策略参数驻留，AdamWSwap 分配优化器状态。数据集使用 DAPO，训练目标为 GRPO，没有开启动态过滤。

1. 生成端返回采样 token 的对数概率。训练端对相同的提示与回答独立前向，在 `trainer_base._compute_old_log_prob` 处提取有效回答位置。禁用绕过独立评分的选项。
2. 在 `ppo_loss` 内比较同一批样本的独立评分与带梯度前向。校验直接比较 FP32 的 32 位表示，保留真实 mask 和因果位置。检测到差异时，原始张量和首个差异写入 `evidence/`，作业失败退出。原始文件包含模型输入，应保存在受控目录。
3. 每次更新后核对第 0 层的归一化和投影权重样本，检查生成副本的派生参数是否同步。此项抽查无法替代逐 token 检查。最后一次发布后额外对 16 条留出提示单独评分，不更新权重或计入训练奖励。

## 性能口径

`timing_s/gen` 是采集生成批次的墙钟耗时。`timing_s/update_actor` 包含带梯度前向、反向和优化器更新。独立评分、参考模型、发布权重分别记录在 `timing_s/old_log_prob`、`timing_s/ref` 和 `timing_s/update_weights`。稳态汇总排除首步及验证步骤。自然生成的长度会变化，需要同时查看有效输出 token 数。

固定负载对照使用 [bench_fixed.py](scripts/bench_fixed.py)。在各自独立的原生环境和配套分支环境运行，每次使用相同四卡。原生环境执行 `unset QWEN4_RL_ALIGNMENT`，候选环境执行 `export QWEN4_RL_ALIGNMENT=1`，还需将 `$RECIPE/alignment` 与 `$RECIPE/runtime/q4_textgr_chunks` 加入 `PYTHONPATH`。

```bash
# 在原生环境设置 ARM=native，一致性环境设置 ARM=aligned。
# 第一轮原生用 0–3，一致性用 4–7。第二轮交换卡组，同时修改 GROUP。
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export GROUP=0   # 4–7 设为 4
python3 scripts/bench_fixed.py "$OUT/fixed/$ARM-$GROUP" --sizes 32 40 64 --repeat 3
# 四组结果齐备后执行
python3 scripts/compare_fixed.py "$OUT/fixed"
```

该测试固定每个请求输入 1,024、输出 2,048 个 token。仅固定负载测试忽略提前结束标记。每个并发点先预热一轮，核对输入摘要、完成数量和输出长度后比较耗时与吞吐。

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
