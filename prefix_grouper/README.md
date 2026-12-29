# Qwen3-8B 在昇腾 Megatron 上的共享前缀训练

此配方在 GSM8K 上运行 GRPO。vLLM-Ascend 为每条 prompt 采样多个回答，Megatron 的 actor 和 reference 在同一微批中复用 prompt 的前向计算，每条回答仍保留自己的 RoPE 位置、注意力分支和首 token 标签。训练目标按原回答逐条计算。

## 所需 verl 版本

本配方固定使用 `v0.10.0`（commit `769b3e600203af5257caad7b7cdb4588b75e4e2e`）。安装步骤见下文的「应用与运行」。[版本声明](REQUIRED_VERL.txt)

## 训练与性能结果

一次 100 步训练，在 Atlas 800T A2 的 8 个 Ascend 910B3 逻辑设备（64 GB HBM）上运行。每条 prompt 采样 2 个回答，prompt 和回答分别最多 512、384 个 token，全局 batch 与 PPO mini-batch 均为 256 个 prompt。actor、reference 和 rollout 均使用 TP=2，actor 的 DP=4。

| 训练步数 | 全局 batch（prompt 数） | 每设备 TPS（平均／最低） | 8 设备合计 TPS | 最大显存 | 核验结果 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 100 | 256 | 132.09 / 119.07 | 1,056.69 | 32.29 GB / 64 GB | 全部 100 步 > 100 TPS |

本次没有可比的 A100 实测基线。首 10 步平均 reward 为 **0.62461**，末 10 步为 **0.94629**。验证集取自 GSM8K 官方 test 划分，固定 128 题子集和种子，使用贪心解码。

| 训练步 | 0 | 25 | 50 | 75 | 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSM8K 答对数（固定 128 题） | 69 | 112 | 119 | 117 | 119 |
| 准确率 | 53.91% | 87.50% | 92.97% | 91.41% | 92.97% |

按 actor 训练微批的 rank 日志汇总，前缀打包节省约 **15.46%** 的输入 token，分子与分母取自同一组记录。[100 步逐步指标](https://github.com/autbuster/verl-ascend-recipe/blob/8a7ba4867a0906371ab182b1241d7fc0411980db/prefix_grouper/final100_batch256/metrics.jsonl) · [训练日志](https://github.com/autbuster/verl-ascend-recipe/blob/8a7ba4867a0906371ab182b1241d7fc0411980db/prefix_grouper/final100_batch256/console.log) · [核验结果](https://github.com/autbuster/verl-ascend-recipe/blob/8a7ba4867a0906371ab182b1241d7fc0411980db/prefix_grouper/evidence/100-step-verification.json) · [训练曲线与实践报告](../verl_ascend_practice/reports/prefix_grouper/README.md)

### 复现本次运行

按「应用与运行」一节准备好容器后，在新建的运行目录中启动 100 步训练。所有训练开关均可通过脚本中的环境变量覆盖。

```bash
export MODEL_PATH=/models/Qwen3-8B
export DATA_ROOT=/datasets/gsm8k
export NPUS_PER_NODE=8
export RUN_DIR=/experiment/prefix_grouper_100
TRAIN_BATCH_SIZE=256 PPO_MINI_BATCH_SIZE=256 \
ROLLOUT_MAX_NUM_SEQS=128 ROLLOUT_MAX_NUM_BATCHED_TOKENS=8192 \
RECOMPUTE_GRANULARITY=off OFFLOAD=False CPU_OPTIMIZER_OFFLOAD=True \
TOTAL_TRAINING_STEPS=100 TEST_FREQ=25 VAL_BEFORE_TRAIN=True SAVE_FREQ=-1 \
bash "$RECIPE/prefix_grouper/run_qwen3_8b_megatron_npu.sh"
```

## 算法与适用范围

- 使用 verl 的样本 UID 将同一 prompt 的回答分组，打包前核对有效 prompt token 和位置完全相同。一个微批里每个 prompt 只保留一份。
- 将每条回答的 RoPE 位置映射回原始序列。A2 的融合注意力使用 `sparse_mode=5` 和前缀长度，多组微批回退到完整布尔掩码；激活重计算使用相同掩码。
- 不同回答的首 token 从共享 prompt 末位的 logits 分别取各自标签的 log-prob，梯度按索引累加回共享位置，再沿用 verl 的 GRPO 损失和样本权重。
- 适配范围为稠密 Qwen3、BF16、静态微批、单节点数据并行、TP=1 或 2、PP=CP=1。关闭 sequence parallel、dynamic batching、remove padding、fused LM head 和 dropout。
- 同一 prompt 的回答必须落在同一 DP rank 和微批，否则前缀复用失效。分支掩码随打包后的 token 数平方增长，应控制最大回答长度和每组回答数。

## 软件与数据

运行环境记录的设备为 Ascend910B3，软件版本为 PyTorch `2.10.0+cpu`、torch-npu `2.10.0.post7`、vLLM `0.30.0+empty`、vLLM-Ascend `0.30.0`。训练使用 Qwen3-8B 的 BF16 权重，以及按 verl 的 GSM8K 示例处理的 `train.parquet`、`test.parquet`，字段包括 `prompt`、`data_source` 和 `reward_model.ground_truth`。默认关闭 Qwen3 thinking，使用包含 `####` 数值答案的 GSM8K 提示和上游规则奖励。[数据处理脚本](https://github.com/verl-project/verl/blob/v0.10.0/examples/data_preprocess/gsm8k.py)

## 应用与运行

在已加载 CANN 与 ATB 环境的训练容器内准备干净的 verl 工作树。`RECIPE` 指向此配方目录，`VERL` 指向新检出的 verl 源码。

```bash
export RECIPE=/path/to/verl-ascend-recipe
export VERL=/path/to/verl
git clone https://github.com/verl-project/verl.git "$VERL"
git -C "$VERL" checkout --detach v0.10.0
git -C "$VERL" apply --check "$RECIPE/prefix_grouper/patches/verl.patch"
git -C "$VERL" apply "$RECIPE/prefix_grouper/patches/verl.patch"
export PYTHONPATH="$VERL${PYTHONPATH:+:$PYTHONPATH}"
python "$RECIPE/prefix_grouper/test_megatron_prefix_grouper.py" --device=npu -v
torchrun --standalone --nproc-per-node=1 "$RECIPE/prefix_grouper/test_megatron_model_npu.py"
torchrun --standalone --nproc-per-node=2 "$RECIPE/prefix_grouper/test_megatron_model_npu.py" --tp 2
```

`actor_rollout_ref.actor.use_prefix_grouper` 已存在于 v0.10.0 上游，patch 只补充 Megatron 共享前缀前向、Ascend 注意力适配、按 UID 分组和 engine 配置透传。`run_qwen3_8b_megatron_npu.sh` 是唯一训练入口，负责参数校验、环境变量设置、Hydra 参数拼装和训练启动。

## A2 实测与调优

100 步配置相比 PR #178 的 A3 默认参数有三处关键调整：使用 `sparse_mode=5` 和 1024-token 的 logits gather；关闭激活重计算并把全局 batch 从 64 提高到 256；关闭参数与优化器 offload，仅保留 CPU optimizer offload。受控 10 步对照中，关闭重计算使 actor 单步减少约 13.5–16.9 秒，关闭 offload 再提升约 8.4 TPS/device；该配置在四个候选中稳态吞吐最高。显存峰值为 32.29 GB，无 OOM。

## 正确性测试与运行记录

配方附带打包与注意力单元测试，以及两层 Megatron GPTModel 在 TP=1 和 TP=2 下与逐条 causal 前向的 logits 和参数梯度对照测试，运行命令见「应用与运行」。逐步指标为 verl 写出的原始 JSONL，训练日志按原序保留设备型号、版本、每步关键指标和前缀 token 聚合，省略冗余进程前缀。[社区任务](https://www.hiascend.com/activities/task-center/details/806155ae38c64881978be705beae6d09) · [任务书](https://github.com/verl-project/verl-ascend-recipe/issues/24)
