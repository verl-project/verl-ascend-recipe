# Qwen3-8B PrefixGrouper — Ascend Megatron 共享前缀 GRPO

在 [verl](https://github.com/verl-project/verl) v0.10.0 上为 Qwen3-8B 补齐 `prefix_grouper`
对 Megatron 后端的支持，rollout 使用 vLLM-Ascend，训练使用 Megatron actor/reference。
同一 prompt 的多个 response 在打包序列中共享一次 prompt 前缀前向，各自保留独立的
response 分支、RoPE 位置与 logits 打分，训练目标仍按原始回答逐条计算。

## 目录

| 文件 | 说明 |
| --- | --- |
| `README.md` | 本说明 |
| `REQUIRED_VERL.txt` | verl 版本 pin（v0.10.0）与应用方式 |
| `run_qwen3_8b_megatron_npu.sh` | 训练入口脚本（100 步 GRPO，batch=256） |
| `plot_curves.py` | 训练曲线绘制（含 baseline 叠加与 100 TPS 参考线） |
| `patches/verl_prefix_grouper.patch` | 对 verl v0.10.0 的功能 patch（本 recipe 使用） |
| `patches/verl.patch` | PR #178 原始 patch，仅作参考，勿使用 |

完整实践与调优报告见 [`verl_ascend_practice/reports/prefix_grouper/README.md`](../verl_ascend_practice/reports/prefix_grouper/README.md)。

## 适用环境

| 项 | 值 |
| --- | --- |
| 硬件 | Atlas 800T A2，8 × Ascend 910B3（64 GB HBM） |
| 模型 | Qwen3-8B，BF16 |
| 算法 | GRPO，`rollout_n=2` |
| 训练后端 | Megatron actor/reference，TP=2，DP=4，PP=CP=1 |
| Rollout 后端 | vLLM-Ascend，TP=2 |
| 数据 | GSM8K |

约束：仅支持 dense Qwen3 + 普通 RoPE，TP=1/2、PP=CP=1；必须关闭 sequence
parallel、`use_dynamic_bsz`、`use_remove_padding`、fused LM head、dropout 与 FP8/FP4；
同一 prompt 的多个 response 必须落在同一 DP rank 与 microbatch，否则前缀复用失效。

## 应用与运行

```bash
# 1. 准备干净的 verl v0.10.0，并打上本 recipe 的 patch
export VERL=/path/to/verl
git clone https://github.com/verl-project/verl.git "$VERL"
git -C "$VERL" checkout --detach v0.10.0
git -C "$VERL" apply "$RECIPE/prefix_grouper/patches/verl_prefix_grouper.patch"
export PYTHONPATH="$VERL${PYTHONPATH:+:$PYTHONPATH}"

# 2. 100 步训练（推荐配置）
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

其中 `$RECIPE` 指向本 `verl-ascend-recipe` 仓库根目录。所有训练开关均可通过脚本中的
环境变量覆盖。

## 验收结果

两次 100 步运行（配置相同、seed 不同）：

| 指标 | 结果 |
| --- | --- |
| reward（末 10 步） | 0.946–0.953，稳定上升 |
| GSM8K 验证准确率 | 0.54 → 0.93（93.0%–93.75%） |
| 吞吐 | 平均 118–132 TPS/device，100/100 步 > 100 |
| 最大显存 | 32.29 GB / 64 GB，无 OOM |
| 前缀 token 节省 | 15.46%–16.83% |

满足任务验收：reward 上升、吞吐绝对值 > 100（无 GPU 标杆场景）。

### 可下载的验证记录

| 运行 | Step metrics | Actor 训练日志 | 核验结果 |
| --- | --- | --- | --- |
| 100 步训练 batch=256（主结果） | [metrics.jsonl](final100_batch256/metrics.jsonl) | [console.log](final100_batch256/console.log) | [verification.json](evidence/100-step-verification.json) |
| 100 步训练 batch=256（seed 复跑） | [metrics.jsonl](final100_batch256_after_prcheck/metrics.jsonl) | [console.log](final100_batch256_after_prcheck/console.log) | [verification.json](evidence/100-step-verification-rerun.json) |

JSONL 为 verl 逐步写出的原始指标；console.log 按原序保留设备型号、版本、token 节省聚合与
每步关键指标（省略进程前缀与冗余行）。训练曲线见
[`verl_ascend_practice/reports/prefix_grouper/figures/training_curves.png`](../verl_ascend_practice/reports/prefix_grouper/figures/training_curves.png)，
环境版本与文件哈希见 [`evidence/provenance.txt`](evidence/provenance.txt)。
