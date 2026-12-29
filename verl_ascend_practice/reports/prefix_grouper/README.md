# 昇腾 A2 上的 Qwen3-8B 共享前缀训练实践

[对应社区任务 #24](https://github.com/verl-project/verl-ascend-recipe/issues/24) · [实现、环境和复现命令](../../../prefix_grouper/README.md)

在 GSM8K 上为每条 prompt 采样两个回答后，Megatron 的 actor 和 reference 都需要为两个回答计算 log-prob。此配方在一个微批内只计算一次共同的 prompt，用注意力掩码隔离两个回答，并把各自的首 token 都映射到共享 prompt 的末位。训练使用 BF16 和 GRPO，在 Atlas 800T A2 的 8 个 Ascend 910B3 逻辑设备上运行，actor、reference 和 rollout 均使用 TP=2。

## 一次 100 步运行的结果

| 测量项 | 100 步训练 |
| --- | ---: |
| 每步 prompt 数 | 256 |
| 每逻辑设备吞吐（token/s） | 132.09（最低 119.07） |
| 8 个设备合计吞吐（token/s） | 1,056.69 |
| 最大显存 | 32.29 GB / 64 GB |
| 首／末 10 步平均 reward | 0.62461／0.94629 |
| GSM8K 答对数（固定 128 题，step0／step100） | 69／119 |

按相同 rank 口径汇总，actor 更新记录的 token 中约 15.46% 是复用的共同前缀。逐步指标和日志见[运行记录](https://github.com/autbuster/verl-ascend-recipe/blob/8a7ba4867a0906371ab182b1241d7fc0411980db/prefix_grouper/final100_batch256/metrics.jsonl)与[训练日志](https://github.com/autbuster/verl-ascend-recipe/blob/8a7ba4867a0906371ab182b1241d7fc0411980db/prefix_grouper/final100_batch256/console.log)。

![100 步训练的 reward、GSM8K 准确率和每逻辑设备吞吐](./training_curves.png)

吞吐按各完整训练步的耗时（`perf/time_per_step`）对每步的每设备吞吐（`perf/throughput`）加权平均。首、末两组 reward 分别取第 1–10 步和第 91–100 步的 `critic/rewards/mean` 算术平均值。本次没有配套的 A100 对照数据。

## 正确性核对

配方附带打包、位置映射与分支隔离的单测，以及两层 Megatron GPTModel 在 TP=1 和 TP=2 下与逐条 causal 前向的 logits 和参数梯度对照测试。[逐步指标](https://github.com/autbuster/verl-ascend-recipe/blob/8a7ba4867a0906371ab182b1241d7fc0411980db/prefix_grouper/final100_batch256/metrics.jsonl) · [核验结果](https://github.com/autbuster/verl-ascend-recipe/blob/8a7ba4867a0906371ab182b1241d7fc0411980db/prefix_grouper/evidence/100-step-verification.json)
