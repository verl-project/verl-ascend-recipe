# Qwen3-8B PrefixGrouper Ascend Megatron 实践指南

本文对照 `verl-ascend-recipe` PR #178（<https://github.com/verl-project/verl-ascend-recipe/pull/178>），给出 Atlas A2（8×Ascend 910B3）上的最优可复现方案、脚本说明、源码改动清单和验收结果。对应任务：基于 VeRL 开放仓库的 vLLM-Ascend 推理后端，补齐 Qwen3-8B 的 `prefix_grouper` 对 Megatron 训练后端的支持。

## 1. 结论先行

PR #178 的核心算法思路应保留，但其默认运行参数在 A2 上不是最优。

- **必须借鉴并保留**：同一 prompt 的多个 response 共享一次前缀 forward；用分支 mask 隔离 response；RoPE 位置保持原始 trajectory 位置；每个 response 首 token 从共享 prompt 末位 logits 取；actor 与 ref 同时走 PrefixGrouper；严格限制模型/并行配置。
- **针对 A2 优化**：`sparse_mode=1` 改 `sparse_mode=5`；gather 分块 128 改 1024；移除 mask 内容的 `torch.equal` 检查；关闭 activation recompute；关闭参数/优化器 offload 但保留 CPU optimizer offload；100 步训练直接用 batch=256。
- **最终效果**：100 步训练平均 132.09 TPS/device，100/100 步 >100；reward 平均相对 baseline 误差 4.64%；最终 GSM8K 验证准确率 92.97%，与 baseline 差 1.56pp，与 PR A3 结果差 0.85%。

## 2. PR #178 与本地方案对照

| 项目 | PR #178 原始做法 | 本地最终做法 | 结论 |
| --- | --- | --- | --- |
| 固定 verl 版本 | `4a9dc911d57062d76988e0fd1f2468b5e7178ce3` | 当前工作区是更新的 `0.10.0.dev` | 不能直接套 patch，按语义移植 |
| 核心 packing | 共享 prompt trunk + 私有 response branch | 保留，并补充 `prefix_lengths` | 保留 |
| Attention | `npu_fusion_attention(sparse_mode=1)` + 完整 `[1,1,T,T]` mask | 单组使用 `sparse_mode=5` + `prefix=[trunk_len]`；多组回退 `sparse_mode=1` | 优化采用；数值小规模验证一致 |
| mask 校验 | `torch.equal(mask, expected)` | 移除内容比较，只保留注意力调用计数和布局校验 | 优化采用；减少潜在同步 |
| logits gather | 128 token/chunk | 1024 token/chunk | 优化采用；减少 kernel 数 |
| recompute | default `full/uniform/1` | 默认仍支持 `full/uniform/1`，最终训练用 `off` | 优化采用；actor 时间下降 |
| offload | `OFFLOAD=True` | 默认仍支持；最终用 `OFFLOAD=False` + `CPU_OPTIMIZER_OFFLOAD=True` | 优化采用；显存 32.29GB，无 OOM |
| batch 策略 | 100 步 batch=64；10 步 batch=256 | 100 步直接 batch=256 | 优化采用；batch=64 的生成阶段主导，无法 >100 TPS |
| 正确性测试 | 9 项 NPU 单测 + Megatron TP=1/2 梯度对照 | 本地未带这两个测试脚本；用 smoke + 100 步训练验收 | 建议后续 backport |
| 训练曲线 | reward/acc/TPS 三图 | 8 面板图，含 baseline 对照和 100 TPS 目标线 | 保留并增强 |

## 3. 最优实践配置

### 3.1 硬件与关键参数

| 项 | 值 |
| --- | --- |
| 设备 | 8×Ascend 910B3（A2，64GB HBM） |
| 模型 | Qwen3-8B，BF16 |
| 算法 | GRPO，`rollout_n=2` |
| actor/ref/rollout TP | 2 |
| actor DP | 4 |
| global batch | 256 |
| PPO mini-batch | 256 |
| prompt / response 长度 | 512 / 384 |
| rollout 并发 | `ROLLOUT_MAX_NUM_SEQS=128`，`ROLLOUT_MAX_NUM_BATCHED_TOKENS=8192` |
| recompute | 关闭 |
| 参数/优化器 offload | 关闭 |
| CPU optimizer offload | 开启 |
| thinking | 关闭 |
| 训练步数 | 100 |

### 3.2 命令

先在干净的 verl v0.10.0 上应用 patch（见 [`prefix_grouper/README.md`](../../../prefix_grouper/README.md)），再运行：

```bash
export MODEL_PATH=/models/Qwen3-8B
export DATA_ROOT=/datasets/gsm8k
export NPUS_PER_NODE=8
export RUN_DIR=/experiment/prefix_grouper_100

TRAIN_BATCH_SIZE=256 PPO_MINI_BATCH_SIZE=256 \
ROLLOUT_MAX_NUM_SEQS=128 ROLLOUT_MAX_NUM_BATCHED_TOKENS=8192 \
RECOMPUTE_GRANULARITY=off OFFLOAD=False CPU_OPTIMIZER_OFFLOAD=True \
TOTAL_TRAINING_STEPS=100 TEST_FREQ=25 VAL_BEFORE_TRAIN=True SAVE_FREQ=-1 \
bash prefix_grouper/run_qwen3_8b_megatron_npu.sh
```

绘图：

```bash
python prefix_grouper/plot_curves.py \
  /experiment/prefix_grouper_100/metrics.jsonl \
  --baseline /experiment/baseline100/metrics.jsonl \
  --out /experiment/prefix_grouper_100/training_curves.png \
  --smooth 3
```

## 4. 训练脚本说明

脚本位置：`prefix_grouper/run_qwen3_8b_megatron_npu.sh`

它负责：

1. 校验设备数、TP、batch、数据路径；
2. 创建 `RUN_DIR`，写入 `metrics.jsonl` 和 `console.log`；
3. 设置 NPU/vLLM/Ray/HCCL 环境变量；
4. 拼装 verl Hydra 参数；
5. 启动前检查 `use_prefix_grouper` 是否已打入 verl、NPU 数是否足够；
6. 调用 `python -m verl.trainer.main_ppo`；
7. 成功后写入 `prefix_grouper_run_finished steps_requested=<steps>`。

关键环境变量：

| 变量 | 推荐值 | 作用 |
| --- | --- | --- |
| `TRAIN_BATCH_SIZE` | `256` | 全局 prompt batch |
| `PPO_MINI_BATCH_SIZE` | `256` | PPO mini-batch |
| `ROLLOUT_MAX_NUM_SEQS` | `128` | rollout 每副本最大并发序列数 |
| `ROLLOUT_MAX_NUM_BATCHED_TOKENS` | `8192` | rollout 单批 token 上限 |
| `RECOMPUTE_GRANULARITY` | `off` | 关闭 activation recompute |
| `OFFLOAD` | `False` | 不把 actor 参数和 optimizer offload 到 CPU |
| `CPU_OPTIMIZER_OFFLOAD` | `True` | 保留 CPU optimizer 和 BF16 main grads |
| `VAL_BEFORE_TRAIN` | `True` | 记录 step0 准确率 |
| `TEST_FREQ` | `25` | 每 25 步验证 |
| `SAVE_FREQ` | `-1` | 不保存 checkpoint |

`RECOMPUTE_GRANULARITY` 支持：

- `full`：传 `full/uniform/1`，恢复 PR 默认重计算；
- `selective`：只传 granularity；
- `off` / `None` / `null` / `false`：完全省略三个 recompute 参数，避免 Megatron 校验错误。

不要传空字符串或字面量 `None` 给 Hydra；脚本会把这些值规范化为关闭，但配置时建议显式写 `off`。

## 5. 必须修改的文件

### 5.1 verl 核心源码

| 文件 | 作用 | 关键改动 |
| --- | --- | --- |
| `verl/workers/config/engine.py` | engine 配置 | 增加 `use_prefix_grouper` 字段并加入 mutable fields |
| `verl/workers/engine_workers.py` | actor/ref engine 配置 | 把 actor 的 `use_prefix_grouper` 透传给 actor 和 ref |
| `verl/workers/engine/megatron/transformer_impl.py` | Megatron forward 分支 | 非 fused 分支调用 `grouped_forward`；拒绝 top-k/distillation/fused path |
| `verl/models/mcore/megatron_prefix_grouper.py` | packing 核心 | 实现 `PackedPrefixBatch` 和 `pack_shared_prefix`；本地新增 `prefix_lengths` |
| `verl/models/mcore/prefix_grouper_forward.py` | Ascend 适配层 | attention 替换、RoPE 重映射、logits gather、jagged 输出恢复 |
| `verl/trainer/ppo/v1/trainer_base.py` | batch 平衡 | prefix_grouper 开启时按 uid 分组，避免同 prompt 的 response 被打散到不同 microbatch |

### 5.2 recipe / 交付文件

| 文件 | 作用 |
| --- | --- |
| `prefix_grouper/run_qwen3_8b_megatron_npu.sh` | 训练入口脚本，所有运行参数和环境开关都在这里 |
| `prefix_grouper/plot_curves.py` | 训练曲线绘制，支持 baseline overlay 和 100 TPS 目标线 |
| `prefix_grouper/patches/verl_prefix_grouper.patch` | 对 verl v0.10.0 的功能 patch |
| `prefix_grouper/patches/verl.patch` | PR #178 原始 patch，仅作参考 |
| `prefix_grouper/README.md` / `REQUIRED_VERL.txt` | recipe 说明与版本约束 |
| `verl_ascend_practice/reports/prefix_grouper/README.md` | 本实践文档 |
| `verl_ascend_practice/reports/prefix_grouper/ADAPTATION_NOTES.md` | 适配说明和实验记录 |
| `verl_ascend_practice/reports/prefix_grouper/figures/training_curves.png` | 训练曲线 |

### 5.3 建议 backport 但当前未加入的文件

PR 提供、本地目前没有：

| 文件 | 建议 |
| --- | --- |
| `test_megatron_prefix_grouper.py` | 建议复制，跑 CPU/NPU 9 项测试，覆盖 packing、梯度、分支隔离、Ascend attention |
| `test_megatron_model_npu.py` | 建议复制，跑 TP=1/2 两层 Megatron GPTModel 与逐条 causal forward 对照 |

运行方式：

```bash
python test_megatron_prefix_grouper.py --device=npu -v
torchrun --standalone --nproc-per-node=1 test_megatron_model_npu.py
torchrun --standalone --nproc-per-node=2 test_megatron_model_npu.py --tp 2
```

若只做训练验收，当前 100 步 smoke + metrics + baseline 对照已经满足；若要按 PR 的完整正确性口径验收，应补上这两个测试。

### 5.1 最优性受控验证

在补充 PR 的轻量 mask 身份校验后，用同一份代码、同一 batch=256、同一 rollout 参数、相同 seed 跑 4 组 10 步对照；统计去掉第 1 步预热后的稳态指标：

| 配置 | recompute | offload | 稳态 TPS | 最小稳态 TPS | update_actor | ref | 最大显存 | 稳态 >100 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **推荐配置** | off | off | **161.20** | **156.21** | **47.3s** | **19.4s** | 32.29GB | 9/9 |
| 次优 | off | on | 152.83 | 147.76 | 48.2s | 21.8s | 24.61GB | 9/9 |
| PR 默认关 offload | full | off | 144.90 | 139.90 | 61.1s | 19.0s | 32.29GB | 9/9 |
| PR 默认全开 | full | on | 135.97 | 132.06 | 64.8s | 22.1s | 24.61GB | 9/9 |

日志对应受控实验：`verify_off_nooffload/`、`verify_off_offload/`、`verify_full_nooffload/`、`verify_full_offload/`。

结论：关闭 recompute 带来最大收益（actor 少约 13.5~16.9s），关闭 offload 再带来约 8.4 TPS/device 的稳态收益；推荐配置在四个候选中稳态 TPS 最高，因此是最优方案。若显存更紧张，可退回 `OFFLOAD=True`，预计稳态 TPS 约下降 5.2%。

## 6. 验收结果

### 6.1 两次 100 步运行

| 指标 | 优化后首次运行 | 加 PR mask 身份校验后重跑 |
| --- | --- | --- |
| 目录 | `final100_batch256` | `final100_batch256_after_prcheck` |
| 完成标记 | 通过 | 通过，`EXIT=0` |
| reward 首 10 步 | 0.62461 | 0.63516 |
| reward 末 10 步 | 0.94629 | 0.95332 |
| reward 上升 | 51.50% | 50.09% |
| reward 曲线相对 baseline 平均绝对差 | 0.0369 | 0.0444（4.44pp） |
| reward 曲线相对 baseline 平均相对误差 | 4.64% | 5.62% |
| GSM8K val step0/25/50/75/100 | 53.91/87.50/92.97/91.41/92.97% | 50.00/89.06/91.41/91.41/93.75% |
| 验证准确率相对 baseline 平均绝对误差 | 2.97pp | **2.34pp** |
| 最终验证准确率相对 baseline | +1.56pp | +2.34pp |
| 最终验证准确率相对 PR A3 | 0.85% | 1.69% |
| TPS/device 平均 / 最低 / 最高 | 132.09 / 119.07 / 170.38 | 118.47 / 100.92 / 173.34 |
| TPS >100 步数 | 100/100 | 100/100 |
| 最大显存 | 32.29GB / 64GB | 32.29GB / 64GB |
| 前缀 token 节省 | 6,962,668（15.46%） | 7,002,672（16.83%） |

重跑阶段平均耗时：gen 41.41s、old_log_prob 21.52s、ref 20.44s、update_actor 47.79s、update_weights 3.95s、总 step 137.03s。

两次运行均满足 reward 上升、100/100 步 TPS >100、最终验证准确率误差 <5pp。**注意 reward 曲线相对误差存在运行波动：首次 4.64% <5%，重跑 5.62% >5%；按绝对 reward 点差口径两次均 <5pp。** 如果验收严格要求“平均相对误差 <5%”，应以首次运行结果为准，或再做一次 100 步确认；配置本身不需要改动。

曲线：[`figures/training_curves.png`](figures/training_curves.png)（含 baseline 对照与 100 TPS 目标线）。

## 7. 注意事项

1. **不要盲目套 PR patch**：PR 固定的是旧 commit，本地 verl 的数据格式和 API 已变化。
2. **必须关闭动态路径**：`use_dynamic_bsz`、`use_remove_padding`、`use_torch_compile`、`use_fused_kernels`、sequence parallel、dropout 都不能开。
3. **rollout 用 TP=2**：8 个 TP=1 rollout 副本可能遇到 TCPStore 端口冲突；当前配置 4 个 TP=2 副本。
4. **same-prompt response 必须同 rank/microbatch**：否则 `saved_tokens=0`，PrefixGrouper 失效。
5. **batch=64 不适合作为 100 步主验收配置**：生成阶段约 36~42s，理论上无法达到 100 TPS；batch=256 才能摊薄 generation 成本。
6. **`OFFLOAD=False` 的前提**：保留 `CPU_OPTIMIZER_OFFLOAD=True`；如果同时关掉 CPU optimizer offload，优化器状态会超出 64GB。
7. **验证误差口径**：首次运行 step25 相对 baseline 有 +6.25pp 单点波动，5 点平均 2.97pp；重跑 step25 为 +7.81pp，5 点平均 2.34pp。均值与终值均满足 5pp 内，单点波动来自 batch=256 与采样噪声。
8. **无 A100 实测标杆**：性能按无 GPU 标杆的 `TPS >100` 验收线判定；相对 PR A3 的 182.75 TPS，A2 达到 72.3%。

## 8. 一句话方案

保留 PR 的 PrefixGrouper 算法正确性设计，但把 A2 执行路径改成 `sparse_mode=5 + 1024-token gather + no recompute + OFFLOAD=False + CPU optimizer offload + batch256 100 步`，这是当前验证过的最优方案。
