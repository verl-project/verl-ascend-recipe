# verl 训推一体显存估算器

在启动集群前，复用 verl 训练脚本的 Hydra 参数，在 CPU 上估算单卡显存。报告按执行顺序列出权重同步、生成、旧策略与参考模型前向、Actor 更新等阶段的开销，帮助判断哪个阶段最接近显存上限，以及调整并行度、微批大小或推理缓存后还剩多少空间。

当前支持 Kimi K3 的同步同卡 GRPO，训练使用 FSDP Turbo，推理使用 vLLM-Ascend。准备好[运行环境](memory_estimator/README.md#运行环境)后，从仓库根目录运行随附示例，无须启动 Ray、加载权重或连接 NPU。

```bash
bash memory_estimator/examples/kimi_k3/estimate.sh full +estimator.output=report.json
```

先用 `report.json` 中的 `mesh` 和 `load` 核对并行度和微批，再查 `stages` 中各阶段的已知用量。上面的命令只提供训练配置和显存预算，`missing` 会列出估算整轮峰值还需要的数据。

| 想了解的内容 | 对应文档 |
| --- | --- |
| 如何复用训练脚本、调用 Python 接口和读取报告 | [使用方式](memory_estimator/README.md#使用方式) · [解读报告](memory_estimator/README.md#解读报告) |
| 训练、推理和权重同步如何共同决定显存峰值 | [基础设计](memory_estimator/README.md#基础设计) · [目录结构](memory_estimator/README.md#目录结构) |
| 如何补充运行时开销、比较并行配置和缓存大小 | [Kimi K3 算例](memory_estimator/examples/kimi_k3/README.md) |
| 当前支持哪些配置，如何验证结果 | [适用范围与验证](memory_estimator/README.md#适用范围与验证) · [RFC #260](https://github.com/verl-project/verl-ascend-recipe/issues/260) |
