# 执行模型

`PPOTrainer._step_once` 的实际代码顺序与可选角色见 [源码映射](VERL_SOURCE_MAPPING.md)。执行图使用显式依赖和同设备同流顺序；独立流允许重叠。开始/结束时间来自实际 span 或模型推算，并明确记录来源。训练初始化、恢复、验证和 checkpoint 从实际采样进入完整图。

Async rollout 的策略版本、排队和切换使用现有调度器估计。若有实际 trace，与估算 stage 对比。TransferQueue 的 `gen` 计时可能包含等队列时间，只作为控制器 span。
