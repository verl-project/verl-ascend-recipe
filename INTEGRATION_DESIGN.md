# 集成设计

导出已解析的 Hydra 配置，并提供模型路径到本地 config.json 的映射。结合 [VERL_SOURCE_MAPPING.md](VERL_SOURCE_MAPPING.md) 检查 checkout 的符号，再运行估算 CLI。配置适配禁止静默处理未知引擎。Worker Observer 可按采样间隔工作，无需修改 Ray 注册方法。轻量采集只读取计数，深度采集可通过调用方传入 TensorDict 张量和硬件探针。采集错误与业务异常分离，默认关闭。

## 本地使用

```bash
python -m memory_estimator.verl_adapter examples/verl_resolved_tiny.json examples/verl_deployment_tiny.json \
  --source /path/to/verl --turbo-source /path/to/FSDPTurbo --output verl_execution_report.json
```

实际配置可用对应 checkout 的 Hydra `compose` 生成，再用 `OmegaConf.to_container(cfg, resolve=True)` 保存 JSON。传入本地 HF config 和实际物理卡拓扑。用于 native 适配的已核对范围为 v1 FSDP/FSDP2、训练和推理共卡及非混合分池，Turbo 分布式字段可映射，但实际 hook/stream 仍需 trace。旧版 trainer、原生教师与奖励推理实例的物理部署、Megatron 训练引擎等会明确返回 UNVERIFIED。现有 portable profile 可继续建模 OPD/MOPD 和 reward。

运行时通过 `WorkerObserver.call/acall` 包裹本地具体 worker 方法，`read_counters` 回调返回该 worker 当前 allocated/reserved 以及可选物理显存和 Sandbox 计数。将 sink 记录汇集成 JSON 数组后通过 `--observations` 输入。只有调用者确实独占并同步采样窗口时，才在数据中设置 `allocator_window_exclusive=true` 并提供 `after.peak_allocated_bytes`。通过 `--events` 输入带显式依赖的实际 stage/kernel/通信事件，`--storage-events` 输入包含 allocate、bind、unbind、free_requested、reusable 的生命周期记录。

实机运行时记录软件版本、节点及物理设备 ID、模型和并行设置。采集后使用 held-out 工作负载比较；一个设备的 allocator history 只能代表该进程可观测的分配。
