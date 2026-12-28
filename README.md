# verl 训推一体显存估算器

在同一组设备上运行 GRPO 时，第一轮生成能放进显存，第二轮还放得下吗？以 Kimi K3 为例，第一次更新参数后，AdamW 的两份优化器状态会留在卡上。推理引擎恢复缓存时，还要为这些数据留出空间。

[显存估算器](memory_estimator/README.md)在 CPU 上按两轮 GRPO 的执行顺序，分别计算每张卡上同时存在的参数、优化器状态、激活、通信缓冲区和推理缓存。当前支持 Kimi K3 的同步同卡训练，训练使用 FSDP Turbo，推理使用 vLLM-Ascend。设计与后续计划见 [RFC #260](https://github.com/verl-project/verl-ascend-recipe/issues/260)。

## 从训练配置开始

在[已应用 K3 补丁的 verl 环境](memory_estimator/README.md#附录一-适用范围与版本)中，从仓库根目录运行四机示例。估算器只读取配置，无须加载模型权重、启动 Ray 或访问 NPU。

```bash
bash memory_estimator/examples/kimi_k3/estimate.sh four +estimator.output=four.json
```

先看报告中的 `load.micro`，确认 Actor 更新、旧策略重算和参考模型前向各自的微批数。再看 `stages`，找到剩余显存最少的阶段。四机示例使用完整模型配置，仅 Actor 参数分片就已超过单卡容量，适合核对并行配置和分批结果。

缺少推理引擎启动时的空闲显存、缓存池大小或某个阶段的临时开销时，报告会在 `missing` 中列出缺项。此时仍可以查看每个阶段的已知用量与剩余预算，整轮峰值暂时未知。

[896 卡算例](memory_estimator/README.md#一复算-896-卡示例)给出了一组完整的开销假设，可以用来比较两轮生成的峰值。已有解析后的 verl 配置字典时，可直接调用 [estimate_from_config()](memory_estimator/README.md#从-python-调用)。命令行和 Python 都使用同一套估算流程。

## 在 CPU 上运行测试

```bash
python3 -m unittest discover -s memory_estimator/tests -q
```

在 K3 环境中，设置 `TEST_K3_VERL=1` 后再运行测试，可以将微批划分与 verl 的分批结果对照，并检查估算器读取的配置是否与训练入口一致。
