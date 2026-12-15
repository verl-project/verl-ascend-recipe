# 架构

保留原有 portable CLI 和模型。新增源配置与运行时入口 `python -m memory_estimator.verl_adapter`。Adapter 读取已解析的 Hydra JSON/YAML，使用本地模型 config 和设备清单构建现有 RLConfig。执行图与逐卡账本可消费 worker 观测数据；模拟值与真实 allocator/device counter 分开输出。

源映射以本仓库的 [VERL_SOURCE_MAPPING.md](VERL_SOURCE_MAPPING.md) 为准。分析代码独立于 verl 训练进程，只有调用方显式包裹 worker 方法时才采集数据。
