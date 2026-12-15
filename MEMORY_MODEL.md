# 显存模型

FSDPEngine 的模型包装和微批入口见 [源码映射](VERL_SOURCE_MAPPING.md)。沿用原有参数、激活、通信和 rollout 时间线模型。实际张量以 worker、设备及底层 storage 标识，并保存 view 的 shape、dtype 和 stride。观测到的同一 storage 只计一次，实际 allocator 延迟回收由快照或 allocator 历史确认。张量枚举给出可见存储，无法代表算子内部临时分配。

报告分别记录 Allocated、Reserved、Physical Used 及其采样覆盖率。只有共享采样时点才计算 allocator slack、外部占用及可用容量。Sandbox DDR 与 Disk 使用独立资源维度。
