# 从显存估算结果查找 verl 中的对应代码

在 [Kimi K3 的 896 卡示例](memory_estimator/README.md) 中，每个混合专家层有 896 个路由专家。训练时，这些专家分布在 896 张卡上，每张卡负责其中一个。推理时，一个副本只用 448 张卡，每张卡就要保存该层中两个专家的权重。因此，在开始采样前，还要在卡间交换一部分专家权重。

交换 896 个专家的权重时，显存用量会达到同步阶段的峰值吗？打开示例生成的 `full.json`，可以看到 `stages.first_sync.operation` 的值是 `embedding`。峰值出现在导出词嵌入权重时。我们先算一算导出这两类权重各需要多少临时显存，再到 verl 中查看相应的代码。

## 一、权重同步时，哪些数据同时占用显存？

[权重同步模块](memory_estimator/rl/weight_sync.py) 分别计算两组专家矩阵的大小，以及每轮交换要发送和接收的数据量。以 `gate_up_proj` 为例，推理端每张卡需要接收两个专家的权重，合计 84 MiB，对应报告中的 `sync.gate_up_proj.target_bytes`。查看 `rounds`，可以看到第一次交换时发送和接收的数据各为 64 MiB，第二次各为 20 MiB。

如果第二次交换可以复用第一次的收发缓冲区，就只需要为两次交换中数据量较大的那次分配空间。算上还原后的矩阵，这一步需要的额外显存为 $84 + 64 + 64 = 212$ MiB。

再看词嵌入层。词表中有 163,840 个词元，每个词元对应一个 7,168 维的向量。用 BF16 保存这张表需要 $163{,}840 \times 7{,}168 \times 2$ 字节，即 2,240 MiB。虽然推理时按 TP=16 切分后每张卡只保留 140 MiB，训练引擎导出时却要先收集完整的矩阵。

[GRPO 估算器](memory_estimator/rl/grpo.py) 比较各组权重导出时的临时开销，取其中最大的一组，再加上训练端保留的参数分片（5.7854 GiB）、推理权重（27.9770 GiB）和用于传输小张量的缓冲区（256 MiB）。因此，第一次同步时，0 号卡上的已知用量为

$$
5.7854 + 27.9770 + \frac{2{,}240 + 256}{1{,}024} \approx 36.20\ \mathrm{GiB}.
$$

这个值对应 `stages.first_sync.base`。再加上示例假设的 4 GiB 其他开销，得到 `stages.first_sync.scenario` 中的 40.20 GiB。

要在训练环境中核对这一估算，可以从 `ActorRolloutRefWorker.update_weights` 开始，沿着参数导出、装入通信缓冲区和写入推理引擎的顺序，记录同一张卡上的内存分配和释放。尤其要检查下一轮交换开始时，上一轮的缓冲区是否已经可以复用。

K3 示例使用 [verl 3c6d9b43](memory_estimator/REQUIRED_VERL.txt) 和 [K3 配方中的补丁](https://github.com/verl-project/verl-ascend-recipe/tree/80eb4f0c31ebb79c87d2cccf9fa71f723a5d8673/Kimi-K3/patch)。使用 Hydra 配置时，如果训练和推理的专家并行度（EP）不同，估算器会尝试调用补丁中 `kimi_packed_weights.py` 的 `_reshard_plan()`。传入已解析的字典，或因缺少可选训练依赖而无法导入该函数时，估算器按均匀切分计算。报告中的 `transfer_source` 分别记为 `verl._reshard_plan` 和 `uniform layout`。

## 二、沿着一轮迭代查找源码

上面的例子从权重同步开始。要分析一轮迭代中其他阶段的显存，可以先在训练器中找到相应的调用，再看执行计算的工作进程（Worker）在何时分配和释放张量。例如，训练器可能只是在等待采样结果返回。此时，仅凭训练器日志中的 `gen` 用时，很难判断推理引擎在哪一刻占用了最多的显存。

下表以通用估算器对照过的 verl v1 版本 `c41d5ef947633efd9a6d94c3e84d6cbcd92856fd` 为例。训练器 `PPOTrainer` 位于 `verl/trainer/ppo/v1/trainer_base.py`，Worker 位于 `verl/workers/engine_workers.py`，训练引擎 `FSDPEngine` 位于 `verl/workers/engine/fsdp/transformer_impl.py`。具体执行哪些步骤取决于算法和部署方式。例如，K3 同步 GRPO 示例没有独立的 Critic。

| 阶段 | 从哪里看起 | 需要核对什么 |
| --- | --- | --- |
| 分配设备 | `main_ppo.py` 中的 `TaskRunnerV1.run`，以及 Ray 的 `ResourcePoolManager` 和 `RayWorkerGroup` | 每个进程的 rank 对应哪张物理卡，哪些角色共用同一张卡 |
| 初始化和恢复 | `TrainingWorker.reset`、`FSDPEngine.initialize`、`_build_fsdp_module`、`PPOTrainer._load_checkpoint` | 构造模型、切分参数和加载检查点时，完整权重和本地分片是否同时存在 |
| 采样 | `_submit_batch_to_rollout` 提交请求，`_step_once` 获取样本，推理服务的 `generate` 处理请求 | 同时处理的请求数、KV 缓存占用，以及仍在 TransferQueue 中等待取出的数据量 |
| 计算对数概率和价值 | `_compute_old_log_prob`、`_compute_ref_log_prob`、`_compute_values`，以及 `TrainingWorker.infer_batch` | 是否复用采样时的对数概率，参考模型是否和 Actor 共享权重，每次前向传播用了多大的微批 |
| 计算奖励和优势 | `_compute_reward_colocate`、`_compute_advantage` | 奖励模型是否也在这张卡上，哪些中间结果需要保留到参数更新时 |
| 更新参数 | `_update_actor` 或 `_update_critic` 调用训练 Worker，训练引擎执行 `forward_backward_batch` 和 `optimizer_step` | 后续微批开始时是否还保留梯度，优化器状态从哪次更新开始占用显存 |
| 同步权重 | `ActorRolloutRefWorker.update_weights`、`FSDPEngine.get_per_tensor_param` | 共卡时检查推理引擎如何接收权重。分池时还要检查 `CheckpointEngineManager.update_weights`，确认新旧权重是否同时驻留 |
| 保存和验证 | `_save_checkpoint`、`_validate` | 这两项通常隔若干步执行，单独记录其峰值，以便与常规训练步比较 |

同一批轨迹在不同阶段可能有不同的微批划分。对变长输入，可以从 `rearrange_micro_batches` 查看每张卡实际分到了哪些序列。对使用 `KVBatchMeta` 的流程，还要区分传给 Worker 的元数据和从 TransferQueue 取出的张量。旧版本使用的 `DataProto` 定义在 `verl/protocol.py` 中。统计显存时，同一块存储上的多个张量视图只计一次，主机内存和设备显存分开统计。

## 三、在本地版本中查找这些入口

不同版本的 verl 可能把同一步计算放在不同的文件中。例如，提交采样请求的 `_submit_batch_to_rollout` 在一些版本中属于 `PPOTrainer`，在另一些版本中则属于 `StreamingDataloader`。从仓库根目录运行下面的命令，将两个路径换成本地源码根目录，就能查到这些函数在当前版本中的位置。只检查 verl 时，可以省略 `--turbo-source`。

```bash
python3 -m memory_estimator.adapters.verl \
  examples/verl_resolved_tiny.json examples/verl_deployment_tiny.json \
  --source /path/to/verl --turbo-source /path/to/FSDPTurbo \
  --output verl_execution_report.json
```

这个命令用随仓库提供的小模型配置演示源码查找。报告中的 `source_mapping` 和 `turbo_source_mapping` 分别列出 verl 和 FSDP Turbo 的文件名、类名、函数名及行号。[查找程序](memory_estimator/adapters/verl/source.py) 只解析 Python 源文件。找到定义时，`confidence` 为 `SYMBOL_PRESENT`。如果文件无法读取或解析，或者在候选位置找不到定义，结果为 `UNVERIFIED`。

例如，要了解参数预取是否增加了显存峰值，可以从 FSDP Turbo 的 `FSDPParamGroup.unshard`、`wait_for_unshard` 和 `post_backward` 看起。专家分片和路由分别可以查看 `expert_fully_shard_modules` 和 `chunkmoe_experts_forward_fn`。启用上下文并行时，还可以查看 `kv_all_gather_forward_reduce_scatter_backward` 以及 GLM、DeepSeek V4 各自的注意力实现。

即使找到了函数定义，`memory.stages` 中相应阶段的 `confidence` 仍为 `UNVERIFIED`。以预取为例，只有把同一张卡上的通信记录和显存分配记录放在一起，才能判断下一层的参数到达时，上一层的存储是否已经释放。

## 四、怎样判断两个缓冲区是否同时占用显存？

假设上一层的计算已经结束，下一层的参数也已开始预取。上一层最后一个张量视图消失后，通信流可能仍在使用它的底层存储。要判断两层的显存是否重叠，需要知道这块存储何时可以再次分配。

在实际执行计算的 Worker 中，用 [WorkerObserver](memory_estimator/adapters/verl/observe.py) 的 `call` 或 `acall` 包裹待测操作。采样默认关闭。启用 `ObserverConfig(enabled=True)` 后，`read_counters` 在操作前后读取计数，`sink` 接收记录。将同一次运行的记录保存为 JSON 数组，在第三节的命令中按需加入以下参数。

| 参数 | 如何核对 |
| --- | --- |
| `--observations observations.json` | 按训练步、阶段和设备查找 Worker 的记录。只有在采样窗口内独占峰值计数器、重置计数并完成设备同步后，才可设置 `allocator_window_exclusive=true` 并用 `after.peak_allocated_bytes` 做校准。 |
| `--events events.json` | 用 `dependencies` 记录跨流依赖。同一设备、同一条流上的操作按输入顺序执行。不同流上的操作可能重叠。 |
| `--storage-events storage.json` | 按时间顺序记录分配、视图绑定和解绑、请求释放、可复用五类事件。多个视图共享的底层存储只统计一次。 |

例如，第一块缓冲区占 100 MiB。收到 `free_requested` 后、变为 `reusable` 前，若又分配了 30 MiB，峰值就达到 130 MiB。反过来，若第一块已经可以复用，峰值仍为 100 MiB。可以在报告的 `storage_lifetimes` 中核对这两个时刻。仅枚举 Worker 持有的张量，还可能漏掉算子内部的临时分配。

## 五、怎样用实测数据比较候选配置？

在第三节的部署文件中填写 [performance_rates](memory_estimator/adapters/verl/performance.py)，可以估算采样、参数更新和权重同步的耗时。用 `us_per_tick` 给出一个时间刻度对应的微秒数，训练速度用 `actor_tokens_per_second_per_rank`，预填充和解码速度分别用 `prefill_tokens_per_second_per_replica` 和 `decode_tokens_per_second_per_replica`。单卡权重传输速率 `weight_transfer_bytes_per_second_per_rank` 要覆盖导出、传输和加载。已知某个阶段的实际用时，可以换算成时间刻度后用 `stage_durations` 覆盖。

若要比较几组训练参数，在同一条命令中加上 `--search search.json`。用 `grid` 列出[允许调整的字段](memory_estimator/adapters/verl/tuning.py)及候选值，`max_candidates` 限制尝试的组合数。没有时间刻度与实测用时的换算关系时，只按容量和显存比较。

同一阶段的估算值如果总比实测值低，可以在部署文件中用 `calibration_profile` 标记硬件、软件版本和并行配置。在搜索文件的 `residual_samples` 中记录 `profile`、`stage`、`predicted_allocated_bytes` 和 `measured_allocated_bytes`。程序取同组同阶段实测值减去估算值的中位数作为修正量，并用修正前后较高的峰值判断容量。评估误差时应另取一批未参与校准的数据。

### 版本说明

通用估算器最初基于 Ascend Recipe `d186dec`。在 `80eb4f0` 的配方中，DAPO 的运行说明和复现说明分别使用 verl `bcb6386` 和 `4f80e46`，OPD 使用 `release/v0.8.0`，MOPD 使用 `bc72e38`。查找某个配方的执行路径时，应以它实际使用的代码和补丁为准。
