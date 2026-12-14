# Qwen4-35B-A3B 在 Ascend 上的 GRPO 训练

本示例使用 verl 编排 GRPO，FSDPTurbo 负责 actor 和 reference，vLLM 与 vLLM-Ascend 负责 rollout。默认在单机 8 张 Ascend 950DT（A5）上运行含 PLE 的 `qwen4_moe` 文本训练。

## Required `verl` version

[REQUIRED_VERL.txt](REQUIRED_VERL.txt) 固定了四仓基线和应用补丁后的 Git 树。Docker 构建时自动准备四仓源码，容器内无需重新安装。

| 仓库 | 基线提交 | 补丁 |
| --- | --- | --- |
| verl | `a36088ec1c` | [verl.patch](patch/verl.patch) |
| FSDPTurbo | `2c8a74732a` | [fsdp_turbo.patch](patch/fsdp_turbo.patch) |
| vLLM | `65ada0c40e` | [vllm.patch](patch/vllm.patch) |
| vLLM-Ascend | `ba13f3affd` | [vllm_ascend.patch](patch/vllm_ascend.patch) |

## 环境安装

按 [Docker 指导](docker/README.md) 在 A5 ARM64 主机上构建 RL 镜像并创建容器。镜像内置训练脚本、已打补丁的四仓代码和已编译的算子。更新补丁后需要重新构建镜像，并用新镜像创建容器。

## 准备权重与数据

启动容器时将输入目录只读挂载到 `/inputs`。路径不同时，可在容器内用同名环境变量覆盖，例如 `export MODEL_PATH=/inputs/my-model`。

| 环境变量 | 默认路径 |
| --- | --- |
| `MODEL_PATH` | `/inputs/Qwen4-35B-A3B` |
| `TRAIN_FILE` | `/inputs/dapo-math-17k/train.jsonl` |
| `TEST_FILE` | `/inputs/AIME2025/test.parquet` |

- 权重需要包含配置、tokenizer、processor 和完整 PLE 表。脚本会检查 `model_type=qwen4_moe` 和非空的 `text_config.ple_layer_ids`。由于开启了 `trust_remote_code`，请使用可信的 checkpoint。
- 训练集和验证集支持 JSONL 或 Parquet。每条记录需要消息列表 `prompt`、`data_source` 和 `reward_model.ground_truth`。如果原始 DAPO 只有 `label`，请先将它转换为答案字符串。关闭评测时也要提供可读的验证集文件。

```json
{"prompt":[{"role":"user","content":"Compute 2+3 and put the answer in a box."}],"data_source":"math_dapo","reward_model":{"style":"rule","ground_truth":"5"},"extra_info":{"index":0}}
```

## 启动训练

进入新构建的 RL 容器，确认 8 张卡空闲、模型和数据已挂载后执行。启动脚本会自动加载镜像内的 Python 环境、ATB 和四仓源码。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash /opt/qwen4/recipe/examples/run_qwen4_35b_a3b_fsdp_turbo.sh
```

默认训练 10 步。只想检查路径和启动参数时，在命令末尾加 `--dry-run`。要先跑 3 步，可在启动前设置 `export TOTAL_TRAINING_STEPS=3`。

[启动脚本](examples/run_qwen4_35b_a3b_fsdp_turbo.sh) 默认 FSDP、EP、PLE VP 均为 8，CP 为 1，rollout TP 为 4、PP 为 1。每步 16 条 prompt，每条采样 5 个回答，输入和输出上限分别为 1024 和 2048 tokens。学习率为 `1e-6`，actor KL loss 系数为 0.01。

默认关闭评测。在启动命令末尾追加 `trainer.val_before_train=True trainer.test_freq=10`，可在训练前和每 10 步评测 AIME 2025。

每次运行在 `/opt/qwen4/runs/` 下保存独立日志和命令。默认不保存 checkpoint，也不自动恢复。长跑前请根据存储容量配置 `trainer.save_freq` 和 `trainer.resume_mode`。

## 验证结果

在 A5 单机 8 卡上，手工安装环境连续完成了 197 步 DAPO-Math-17K 训练，Reward 整体呈上升趋势。仅统计已完成的步骤，rollout 与 old、old 与 update 两组 FP32 log-prob 各比较 23,274,019 个有效回答 token，逐位差异均为 0。
