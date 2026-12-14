# Qwen4-35B-A3B 在 Ascend 上的 GRPO 训练

使用 verl 编排 GRPO，FSDPTurbo 负责 actor 和 reference，vLLM 与 vLLM-Ascend 负责 rollout。示例基于 `qwen4-rl-6645`，面向含 PLE 的 `qwen4_moe` 文本训练，默认单机 8 个可见 NPU 逻辑设备。

[A5 实测结果](#a5-实测结果) · [安装与自检](#2-安装与自检) · [四仓技术说明](docs/patches.md) · [镜像与依赖](docs/images.md) · [训推一致性检查](docs/zero_mismatch.md) · [性能统计](docs/performance.md)

**A5 用户可直接[构建并运行 RL 镜像](docker/README.md)**。镜像已在 ARM64 单机 8 卡上完成 3 步 GRPO 验证，内置打好补丁的四仓源码、原生扩展和 Python 环境。使用该镜像时无需重复执行下文的手工安装步骤。

## A5 实测结果

以下为手工安装环境的长跑结果。在一台配备 8 张 Ascend 950DT 的 ARM64 服务器上，使用 [`745d2df`](https://github.com/xssty123/verl-ascend-recipe/tree/745d2dfab0be00703f40dab97ec41861cb2b3385/Qwen4-35B-A3B) 和本目录的 [Python TextGR 分块实现](ops/q4_textgr_chunks.py)，连续完成 **197 个 GRPO 训练步**。任务计划运行 500 步，在第 198 步 rollout 后收到 `SIGTERM`。以下结果只统计第 1–197 步。A3 仅核验了镜像及其构建记录，尚未完成训练验证。

### DAPO-Math-17K 训练与 AIME 2025 评测

每步取 16 条 prompt，每条采样 5 个回答，197 步共生成 15,760 个训练回答。训练使用的[数学评分函数](https://github.com/verl-project/verl/blob/a36088ec1cc5d5d7c5752876ce67df1a54da1adb/verl/experimental/reward_loop/reward_score/math_dapo.py#L252-L282)对正确回答给 +1，错误回答给 −1。下图仅在统计时换算为**答对 1 分、答错 0 分**，每步判对率为 `(critic/rewards/mean + 1) / 2`。深色线取当前步及前 9 步的平均值。

![DAPO 回答判对率及 10 步移动平均，前 10 步为 28.63%，最后 10 步为 65.75%](docs/images/dapo-reward-197-steps.png)

| 统计区间 | 答对数 / 训练回答数 | 判对率 |
| --- | ---: | ---: |
| 第 1–10 步 | 229 / 800 | 28.63% |
| 第 188–197 步 | 526 / 800 | 65.75% |
| 第 1–197 步 | 8,684 / 15,760 | 55.10% |

AIME 2025 固定使用同一组 30 道题，每题贪心生成一次。按验证文件中的 `acc` 统计，训练前及每 10 步评测一次，共 20 轮。第 197 步没有单独评测。

![AIME 2025 正确率与阶段均值，四个阶段的平均正确率依次为 36.67%、40.67%、41.33% 和 42.00%](docs/images/aime2025-stage-accuracy.png)

绿色实线表示每 5 轮的平均正确率，按时间顺序分组，覆盖全部 20 轮。蓝色虚线连接训练前的基线和各组代表点。代表点在评测结束后选取，每组取最接近均值的一轮，同分时取较晚的一轮。逐轮结果有波动，其中 7 轮的正确率低于上一轮。

| AIME 2025 评测 | 答对题数 | 正确率 |
| --- | ---: | ---: |
| 训练前 | 10 / 30 | 33.33% |
| 第 120 步（最高） | 15 / 30 | 50.00% |
| 第 190 步（最后一次） | 13 / 30 | 43.33% |

### 训推一致性与耗时

对已完成步的落盘证据运行 [check_evidence.py](check_evidence.py)，仅比较 `response_mask` 有效位置的 FP32 位模式。两组各覆盖 23,274,019 个回答 token，8 个 rank 各有 1,970 份 update 记录。

| 比较对象 | 证据文件数 | 逐位不一致的 token 数 | 最大绝对误差 |
| --- | ---: | ---: | ---: |
| rollout 与 actor 独立重算的 old log-prob | 197 | 0 | 0 |
| old 与 update 前向的 log-prob | 15,760 | 0 | 0 |

| 统计区间 | 平均单步耗时 | 区间吞吐（tokens/s/卡） |
| --- | ---: | ---: |
| 第 1–197 步 | 189.84 s | 86.16 |
| 第 2–197 步（排除首步） | 189.24 s | 86.38 |
| 第 188–197 步 | 185.24 s | 80.47 |

本次运行开启 `MODE=exact`，包含证据采集开销。区间吞吐按 prompt 与回答的总 token 数除以累计 `perf/time_per_step` 和 8 张卡计算。周期验证单独计时。以上结果限于本次配置，未对比原生 TextGR 封装的性能。

## Required `verl` version

在 verl 基线 `a36088ec1cc5d5d7c5752876ce67df1a54da1adb` 上应用 [verl.patch](patch/verl.patch)，并配套使用下表的三份补丁。四仓基线和打补丁后的 Git 树均由 [REQUIRED_VERL.txt](REQUIRED_VERL.txt) 锁定。根目录的 `install_verl.sh` 只安装 verl 基线，完整部署请按[安装与自检](#2-安装与自检)分阶段使用本目录的 [install.sh](install.sh)。

| 仓库 | 补丁基线 | 累计补丁 | 6645 原始快照 |
| --- | --- | --- | --- |
| verl | `a36088ec1c` | [verl.patch](patch/verl.patch) | [a7245f1](https://github.com/xssty123/verl-ascend-recipe/commit/a7245f1b00dd3b1dcb54e6b72a8cae7947767fff) |
| FSDPTurbo | `2c8a74732a` | [fsdp_turbo.patch](patch/fsdp_turbo.patch) | [a9c1f2f](https://github.com/xssty123/verl-ascend-recipe/commit/a9c1f2f2d3a197aac066d98b4f1a844c7e8a1aa3) |
| vLLM | `65ada0c40e` | [vllm.patch](patch/vllm.patch) | [7fb9e6c](https://github.com/xssty123/verl-ascend-recipe/commit/7fb9e6cdcdcef4dcc9460c3dc272f8297563006d) |
| vLLM-Ascend | `ba13f3affd` | [vllm_ascend.patch](patch/vllm_ascend.patch) | [4194a38](https://github.com/xssty123/verl-ascend-recipe/commit/4194a381feec5d1a3f07b24c55560a5c32fe5274) |

原始快照用于追溯来源。本目录已统一模块命名和代码格式，请在新的工作目录中从表中基线应用补丁。

[单机启动脚本](examples/run_qwen4_35b_a3b_fsdp_turbo.sh)通过 [env.sh](env.sh) 同时加载四仓源码。训练和推理会共用部分算子与布局代码，具体调用关系见[四仓技术说明](docs/patches.md)。

## 1. 选择镜像并启动容器

手工安装时，按服务器型号选择一个基础推理镜像。两款镜像均有 `linux/arm64` 和 `linux/amd64` 构建。实测使用 A5 ARM64，镜像摘要和依赖清单见[镜像与安装指导](docs/images.md)。

```bash
# A5
IMAGE=quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a5-openeuler
# A3 使用下一行替换上面的赋值
# IMAGE=quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3-openeuler
docker pull "$IMAGE"
```

从仓库根目录按[容器启动示例](docs/images.md#启动容器)挂载仓库、模型和数据。以下命令约定容器内 `/recipe` 指向仓库根目录，`/inputs` 存放模型和数据，`/work` 用来保存源码、日志和证据。

## 2. 安装与自检

本次 A5 验证在新容器内创建了可访问系统包的独立 venv，按 **vLLM → vLLM-Ascend → verl → FSDPTurbo** 顺序安装。前两仓使用已打补丁的独立副本重新构建。请按[完整 A5 安装步骤](docs/images.md#a5-安装步骤)执行，完成自检后再进入第 3 节。

| 组件 | 本次 A5 环境的处理 |
| --- | --- |
| Python / CANN | Python `3.12.13`，CANN `9.3.0.P253` |
| torch / torch-npu / triton-ascend | 沿用镜像的 `2.10.0+cpu` / `2.10.0.post7` / `3.6.0.post2` |
| Transformers | 从镜像的 `5.19.0` 升至 `5.26.0`，以加载 `transformers.models.qwen4_moe` |
| 训练依赖 | NumPy `2.5.5`，Ray `2.48.0`，TransferQueue `0.1.12`，tensordict `0.10.0`，PyArrow `24.0.0` |
| TorchCodec | 安装 FFmpeg 开发包后，从 `v0.10.0` 源码编译 ARM64 CPU 版本并验证解码 |

这些版本记录了本次可运行的组合。部分包的 Transformers 和 NumPy 版本声明仍有冲突，详见[版本差异与排查](docs/images.md#版本差异与排查)。在原始推理镜像中，仅执行 `INSTALL_TRAINING_DEPS=1 bash install.sh` 会保留缺少 `qwen4_moe` 的 Transformers，也不会重编译 vLLM-Ascend。

### TextGR 实现

本次使用默认的 [Python 实现](ops/q4_textgr_chunks.py)，无需额外的 `q4_textgr_chunks.so`。它在序列维以 128 行分块调用 CANN TextGatedResidual，依赖 `cann_ops_transformer` 提供前向和反向算子。

如需对照可信的原生封装，请在[运行时自检](docs/images.md#运行时自检)前设置以下变量之一。切换实现时使用新的工作目录。本仓库不分发原生封装源码或二进制。

- `TEXTGR_SO` 指向与当前 Python、PyTorch、CANN 及硬件匹配的 `q4_textgr_chunks.so` 绝对路径。
- `TEXTGR_SOURCE_ROOT` 指向包含 `scripts/build_textgr_chunks.py` 和 `scripts/q4_textgr_chunks.cpp` 的独立可写目录。脚本会在该目录下生成 `runtime/q4_textgr_chunks/q4_textgr_chunks.so`。

## 3. 准备权重与数据

准备可信的完整 checkpoint，包括配置、tokenizer、processor、模型代码及 PLE 权重。启动脚本开启 `trust_remote_code`，检查 `model_type=qwen4_moe` 和非空的 `text_config.ple_layer_ids`。actor 与 rollout 共用初始权重。

示例使用预处理后的 DAPO-Math-17K 和 AIME 2025。verl 可读取 JSONL 或 Parquet。每条记录需包含消息列表 `prompt`、`data_source` 和 `reward_model.ground_truth`。若原始 DAPO 只有 `label`，先将它转为字符串并填入 `ground_truth`。数学规则评分可使用 `math_dapo` 或以 `aime` 开头的数据源名。

```json
{"prompt":[{"role":"user","content":"Compute 2+3 and put the answer in a box."}],"data_source":"math_dapo","reward_model":{"style":"rule","ground_truth":"5"},"extra_info":{"index":0}}
```

## 4. 启动训练

本次使用默认并行配置，actor 和 reference 均为 FSDP=8、EP=8、PLE VP=8、CP=1。rollout 为 TP=4、PP=1。每步 16 条 prompt，每条采样 5 个回答，prompt 和 response 上限分别为 1024 和 2048 tokens。使用 GRPO 和 actor KL loss，系数为 0.01，学习率为 `1e-6`。训练数据按原顺序读取，每卡每个 micro-batch 处理 1 条序列。

```bash
export MODEL_PATH=/inputs/Qwen4-35B-A3B
export TRAIN_FILE=/inputs/dapo-math-17k/train.jsonl
export TEST_FILE=/inputs/AIME2025/test.parquet
export RUN="$RECIPE_DIR/examples/run_qwen4_35b_a3b_fsdp_turbo.sh"
bash "$RUN" --dry-run
# 确认设备空闲、路径和参数正确后，先跑一步
TOTAL_TRAINING_STEPS=1 bash "$RUN"
```

`--dry-run` 只检查路径、模型配置并打印命令。正式运行会启动本地 Ray，默认训练 10 步，不做验证、不保存 checkpoint、不开启 profiling。验证集路径仍需可读。

下面是本次 A5 实测的长跑参数。训练前先做一次 AIME 评测，此后每 10 步评测一次。

**长跑注意**　示例沿用 `trainer.save_freq=-1` 和 `trainer.resume_mode=disable`，中断后没有可恢复的 checkpoint。如果需要断点续训，请在启动前规划存储并配置保存和恢复策略。

```bash
MODE=exact TOTAL_TRAINING_STEPS=500 FAIL_ON_NONZERO=0 EXPERIMENT_NAME=qwen4-pr225-500steps-exact \
    bash "$RUN" trainer.val_before_train=True trainer.test_freq=10
```

`exact` 模式会保存 prompt、回答 token 和部分权重。请限制证据目录的访问权限。每次运行都会在 `$WORKSPACE_DIR/runs/` 下创建独立目录，保存启动脚本、解析后的命令、环境记录和实时日志。进一步检查请参阅[训推一致性](docs/zero_mismatch.md)与[耗时和吞吐统计](docs/performance.md)。
