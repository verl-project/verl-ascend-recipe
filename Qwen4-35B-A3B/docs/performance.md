# 测量单步耗时和吞吐

在同一模型、数据顺序、并行拓扑和采样参数下比较。记录镜像摘要、四仓 Git 树、TextGR 实现及实际依赖版本。不要混用 A3 与 A5、Python 与原生 TextGR 的测量结果。

按[安装指导](../README.md)设置路径后，在独占设备上关闭证据采集、验证、checkpoint 和 profiler，保留启动脚本的默认配置。

```bash
MODE=train TOTAL_TRAINING_STEPS=10 bash "$RUN"
```

从运行目录的 `logs/*.log` 逐步读取以下字段。先单列首步和含编译、预热的步骤，再对两个实验都稳定的相同步号区间做比较，明确起止步号和有效步数。

| 指标 | 计算口径 |
| --- | --- |
| `perf/time_per_step` | 单步秒数，来自 `timing_raw["step"]` |
| `perf/total_num_tokens` | 全局 batch 中各样本有效 prompt 与 response 长度之和 |
| `perf/throughput` | 全局 token 数 ÷ 单步秒数 ÷ 逻辑设备数，单位 tokens/s/设备 |
| `timing_s/gen` | rollout 生成阶段的墙钟时间 |
| `timing_s/old_log_prob`、`timing_s/ref` | actor 重算与 reference 前向各自耗时 |
| `timing_s/update_actor` | actor 更新阶段耗时 |

定义见固定版本的 [trainer_base.py](https://github.com/verl-project/verl/blob/a36088ec1cc5d5d7c5752876ce67df1a54da1adb/verl/trainer/ppo/v1/trainer_base.py) 与 [metric_utils.py](https://github.com/verl-project/verl/blob/a36088ec1cc5d5d7c5752876ce67df1a54da1adb/verl/trainer/ppo/metric_utils.py#L681-L689)。`perf/throughput` 是整步吞吐，单独计算生成速度时使用生成 token 数和生成耗时。

汇总时列出每步 token 数、耗时、吞吐和各阶段耗时。阶段耗时取算术均值，区间单设备吞吐取总 token 数 ÷ 总步耗时 ÷ 设备数。耗时降幅用 `(基线耗时 − 新耗时) / 基线耗时`，吞吐增幅用 `(新吞吐 − 基线吞吐) / 基线吞吐`。同时报告生成长度，避免把短回答造成的耗时下降误判为加速。

当前尚无本目录在这两款镜像上的实测性能数据。
