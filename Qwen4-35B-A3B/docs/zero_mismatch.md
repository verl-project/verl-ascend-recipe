# 检查 rollout、old 和 update 的 log-prob 一致性

训练前先完成[安装与自检](../README.md)，并设置 `RUN` 和 `WORKSPACE_DIR`。如果模型或数据不在[默认路径](../README.md#4-启动训练)，可设置 `MODEL_PATH`、`TRAIN_FILE` 或 `TEST_FILE` 覆盖。在空闲节点用默认的一次 PPO epoch 和一个完整 mini-batch 采集两步。

```bash
MODE=exact TOTAL_TRAINING_STEPS=2 bash "$RUN"
```

脚本开启 `calculate_log_probs=True` 并保持 `bypass_mode=False`，让 actor 独立重算 old log-prob。设置 `FAIL_ON_NONZERO=1` 可以在保存首个含差异的批次后中止，此时采集可能不完整。

| 证据 | 基准 | 独立计算 | 采集位置 |
| --- | --- | --- | --- |
| `old-*.pt` | rollout 返回的 `rollout_log_probs` | actor 的 `old_log_probs` | `verl/trainer/ppo/v1/trainer_base.py` |
| `update-*.pt` | `old_log_prob` | update 前向的 `log_prob` | `verl/workers/utils/losses.py` 中的 `ppo_loss` |

[verl 补丁](../patch/verl.patch)中的 `q4_logprob_evidence.capture` 仅保留 `response_mask` 有效位置。两侧必须是有限 FP32 值。比较时按 int32 查看每个 FP32 的位模式，正零与负零会计为一次差异。记录的 token 数为有效位置总数，`bad` 为位模式不同的位置数，`ratio = bad / tokens`。

训练正常结束后自动运行[复核脚本](../check_evidence.py)。也可在相同环境下对单次运行的可信本地目录复核。

```bash
RUN_DIR=/work/q4-6645/runs/替换为本次运行目录
python3 "$RECIPE_DIR/check_evidence.py" "$RUN_DIR/evidence" --steps 2
```

检查 `evidence/summary.json` 中两组 `tokens` 均大于零、总数相同且 `bad` 均为零。脚本会核对 old 的步号、每份文件的计数和两组总量。update 记录没有逐步 ID，不能仅凭总量确认每个 rank、每一步都无遗漏。结合原始日志确认训练完整结束、无 worker 重试或异常。更改 PPO epoch、mini-batch 或恢复训练后，需重新定义比较范围。

证据目录还可能包含 prompt、回答 token ID 和部分模型参数。请保存在受控目录，分享结果时只导出脱敏统计。采集涉及设备同步和写盘，性能测量请切回 `MODE=train`。
