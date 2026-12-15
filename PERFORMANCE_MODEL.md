# 性能模型

针对 [源码映射](VERL_SOURCE_MAPPING.md) 中的 worker、rollout 和 Weight Sync 操作记录工作量。若提供 FLOPs、HBM 访存量、通信字节和实测速率，算子模型取可重叠阶段的最大耗时加 launch cost。实际 trace 时长优先。拓扑竞争、带宽速率和内核效率无实测时标记为 UNVERIFIED。

配置 `performance_rates` 后，工作流单独输出 rollout、actor update 和权重同步的预测耗时。指定 `us_per_tick`、`actor_tokens_per_second_per_rank`、`prefill_tokens_per_second_per_replica`、`decode_tokens_per_second_per_replica`、`weight_transfer_bytes_per_second_per_rank` 及数据来源；其他阶段可通过实测的 `stage_durations` 覆盖。这里的 weight transfer rate 必须覆盖导出、传输和加载。

Hardware Profile 接受实际部署的 Ascend A5、Ascend 950、B200 或自定义设备。容量、带宽、算力、软件栈版本、来源及实测/理论属性必须由用户提供；项目不预装未经确认的设备数值。
