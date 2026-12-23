# verl RL显存估算框架

按物理卡估算verl的GRPO和PPO工作流显存，覆盖rollout、参考与奖励模型打分、actor/critic更新、权重同步和checkpoint。训练阶段复用FSDPTurbo显存模型，可单独运行。估算器使用抽象时序，核心只依赖Python标准库。

## Kimi K3 同步 GRPO

在配方指定的 verl 环境中运行 `bash memory_estimator/examples/kimi_k3/estimate.sh four`，可以在启动 Ray 之前核对四机配置。估算器沿用训练的 Hydra overrides，分别报告首次更新前后各阶段的单卡显存。详见 [K3 配置、算例与估算边界](memory_estimator/README.md)。

## verl工作流估算

在仓库根目录运行以下两个配置。安装本项目后，也可使用 `verl-memory` 命令。

```bash
python -m memory_estimator.rl examples/rl_grpo_colocated.json --output grpo.json --timeline grpo_timeline.csv --stages grpo_stages.csv
python -m memory_estimator.rl examples/rl_ppo_separate_async.json --output ppo.json --timeline ppo_timeline.csv --stages ppo_stages.csv
```

GRPO示例使用共卡同步调度，PPO示例使用分卡异步rollout。两个示例的资源规模和KV容量策略各自独立，适合验证配置和输出格式。

- `cluster` 配置设备数量、单卡容量、分配对齐和运行时预留。`actor`、`reference`、`critic`、`reward` 的 `devices` 映射到同一套物理卡编号，`config` 可以内嵌训练配置或引用同目录下的配置文件。同卡角色按存储生命周期叠加。
- `rollout` 配置TP/PP/EP、权重与KV精度、并发、Paged KV、缓存释放和图/工作区。`cache_mode` 支持需求、预算和固定容量三种模式。模型标签可选vLLM或SGLang，两者共用分析公式。
- `workflow` 控制阶段、规则/远端/本地奖励、优化器驻留、权重同步频率和桶大小、checkpoint与验证。`separate_async` 在独立设备池上模拟有界队列和权重版本滞后。`colocate_async` 使用阶段切换近似。`workload` 提供样本数、响应长度分布及minibatch参数。
- `device_results` 和 `stage_device_peaks` 展示逐卡、逐阶段归因。`stage_peaks` 汇总阶段内的最重卡。`controller_host_peak_bytes` 单独统计控制器轨迹队列。`feasible_candidate` 同时检查单卡容量和rollout缓存预算。

```python
from memory_estimator.rl import RLMemoryEstimator, load_rl_config

report = RLMemoryEstimator(load_rl_config("examples/rl_grpo_colocated.json")).estimate()
print(report["worst_device"], report["peak_device_estimate_bytes"] / 2**30)
print(report["feasible_candidate"], report["stage_peaks"])
```

`rl/config.py` 定义独立的估算清单。实际verl Hydra配置需要映射到上述字段。阶段时长为抽象tick，可用 `stage_durations` 覆盖。当前估算覆盖已配置的训练和推理驻留，实际动态packing、Ray数据复制、异步通信竞争和设备工作区需用运行时采样校准。

## 动态 RL 工作负载

```bash
python -m memory_estimator.rl examples/rl_mopd_agent_async.json --output agent.json --timeline agent_timeline.csv
```

| 能力 | 配置与输出 |
| --- | --- |
| Rollout / Agent RL | 开启 `rollout.dynamic_scheduling`，用 `max_num_seqs` 和 `max_num_batched_tokens` 限制每 tick 的连续批处理，用 `prefill_chunk_tokens` 开启 Chunked Prefill。 `workload.prefix_paths` 为每个 prompt 提供已匹配的完整 token block 标识，只有祖先一致的块共享。每次 rollout 从冷缓存开始，`prefix_cache_blocks` 限制该次 rollout 内保留的空闲块。 |
| 多轮轨迹 | `trajectory_profiles` 为每个样本依次提供 `[回复 token, 工具返回 token, 等待 tick]`。工具等待期间释放执行槽并保留 KV，工具返回后追加上下文。Demand 模式结合 `free_cache_engine` 输出逐调度区间的 KV 占用。 |
| RL Data | 角色配置 `data_layout=padded/remove_padding/packing`。`dynamic_batch` 和 `max_tokens_per_rank` 以 CP 后的 token 数约束微批。Packing 允许在同一 minibatch 内按长度重排并保留序列边界。报告在 `stage_parameters.per_device` 给出实际建模的批形状。 |
| Hybrid / Checkpoint | `wakeup_ticks`、`sleep_ticks`、`weight_restore_groups` 建模 HBM/Host 回迁；`sync_export_mode=streaming/layered` 建模 FSDP 物化、传输和转换暂存，`sync_transport=device/host` 配置缓冲位置。 |
| Async RL | `queue_batches` 限制当前批及预取批总数，`queue_low_watermark` 是允许恢复预取的未消费批数。分池下可开启 `partial_rollout`，用 `partial_replay_ticks` 给恢复前的重算留时间；`rollout_fragments` 记录每段的策略版本。 |
| OPD / MOPD | `workflow.algorithm=opd/mopd` 配置一个或多个教师。教师按样本轮转，或由 `workload.teacher_routes` 指定。支持 sampled-token KL 和 teacher top-k forward KL 的 LogProb、索引、队列及 KL 工作区估算。请使用相同 token ID 映射的教师和学生。 |

### 在 verl Worker 中采集真实权重同步

`memory_estimator.rl.runtime.VerlHybridRuntime` 使用调用方已初始化的 FSDP actor engine 和 verl rollout adapter。在所有参与 FSDP collective 的 rank 上调用 `await runtime.sleep()` 及 `await runtime.wake_and_sync(version, step=step)`。调用方负责暂停 rollout，并传入异步跨 rank barrier。权重由 verl 的 `get_per_tensor_param(layered_summon=True)` 导出并交由 vLLM/SGLang loader 转换和加载。分池使用 `sync_disaggregated(manager, version)` 调用已有 Checkpoint Engine 并等待 rollout commit。可传入 `NPUPhaseObserver` 采集每个阶段的实测峰值。

### 用 verl Trace 和 TorchNPU 快照校准

在对应 worker 内启用 TorchNPU allocator history，并用 `utils.profiler.npu_memory_profiler.export_torchnpu_snapshot(torch.npu.memory, path)` 导出带时间戳的 JSON。保留覆盖采集阶段的完整 history。以下 manifest 示例将 Chrome Trace 标签映射为估算阶段，`device` 为报告卡号，`snapshot_device` 为 worker 内的本地卡号。`clock_offset_us` 应由实际 trace 时钟与 allocator 时钟校对得到。Trace 已记录训练 step 时可省略 `first_step`。

```json
[
  {
    "trace": "worker_trace.json.gz",
    "snapshot": "npu_snapshot.json",
    "device": 8,
    "snapshot_device": 0,
    "clock_offset_us": 0,
    "first_step": 0,
    "stage_names": {"gen": "rollout"}
  }
]
```

```bash
python -m memory_estimator.rl examples/rl_mopd_agent_async.json --trace-manifest trace_manifest.json --output calibrated.json
```

CLI 也接受 `--measurements`，内容为含 `name`、`step`、`device`、`allocated_bytes` 及可选 `reserved_bytes` 的数组。报告保存按阶段拟合的 `calibration` 和应用后的 `calibrated`。将训练样本拟合得到的 `calibration` 对象保存为单独的 JSON，用 `--calibration` 应用于独立验证工作负载。同时提供独立实测数据时，报告在 `calibration_validation` 输出误差。快照校准覆盖 allocator allocated/reserved；设备侧 CANN/HCCL 等额外占用仍需独立采集。

### 按显存与吞吐搜索卡数配比

分池模式可用 `--search rates.json`。输入每张训练卡的 `train_tokens_per_second_per_device`、每个 rollout replica 的 `prefill_tokens_per_second_per_replica` 和 `decode_tokens_per_second_per_replica`，以及其他阶段的时间换算 `seconds_per_tick`。可用 `actor_counts` 限定候选卡数。报告给出有效配置、显存与吞吐的 Pareto 前沿，以及无法放置或容量不足的候选。速率应来自对应软硬件与模型实测。

## 用实际 verl 配置估算

`python -m memory_estimator.verl_adapter` 读取已解析的 verl v1 Hydra 配置，可同时检查 verl/FSDPTurbo 源码锚点、消费 worker 观测、计算事件关键路径并搜索候选配置。详见 [集成与部署](INTEGRATION_DESIGN.md)、[源码映射](VERL_SOURCE_MAPPING.md) 和 [验证报告](VALIDATION_REPORT.md)。

## 独立训练估算

Python 3.10+，JSON 配置不需要第三方依赖。

```bash
python -m memory_estimator examples/dense.json --output dense_report.json --timeline dense_timeline.csv
python -m memory_estimator examples/moe.json --compare --output moe_report.json --timeline moe_timeline.csv
python -m unittest discover -s memory_estimator/tests -v
```

可用 `--rank 0 --rank 3` 仅选择指定 rank。默认扫描所有 rank 后取最大 allocated，
并重新生成该 rank 的时序。YAML 可选依赖 PyYAML；配置 schema 是该估算器自己的，
不是 FSDPTurbo 原生 YAML。

## Python API

```python
from memory_estimator import MemoryEstimator, load_config
from memory_estimator.config import GIB
from memory_estimator.search import search_strategies
from memory_estimator.adapters import compare_measurement, from_hf_config

config = load_config("examples/moe.json")
result = MemoryEstimator(config).estimate()
peak = result["worst_rank"]
print(peak["rank"], peak["peak_allocated_bytes"] / GIB)
for category, size in peak["breakdown"].items():
    print(category, size/GIB)

# 提供实测 allocator 指标后评估误差（必须使用相同 workload/rank/step）。
# print(compare_measurement(result, allocated_bytes=measured_bytes))

# 仅按容量排序，不预测吞吐性能。
s = search_strategies(config, fsdp_values=[4,8], tp_values=[2],
                      ep_values=[4], efsdp_values=[2,4], cp_values=[1,2])
print(s["results"][:3])
```

## 目录与职责

[估算器目录和入口](memory_estimator/README.md#代码结构) 按 [RFC #260](https://github.com/verl-project/verl-ascend-recipe/issues/260) 组织。K3 配方在 `memory_estimator/examples/kimi_k3/`，原有 JSON 示例仍在仓库根目录的 `examples/`。

保留 `memory_estimator.config`、`layout`、`events`、`operators`、`scheduler`、`adapters` 和 `search` 的公开导入接口。原有 `python -m memory_estimator.verl_adapter` 命令转发到 `memory_estimator.adapters.verl`。直接使用内部模块的代码请按下表调整导入路径。

| 原模块 | 现模块 |
| --- | --- |
| `config`、`parallel` | `core.config`、`core.parallel` |
| `parser.module_graph`、`parser.dtensor_parser`、`parser.hf_model_parser` | `models.layers`、`core.tensor`、`adapters.hf_model_parser` |
| `simulator.event`、`simulator.tensor_lifecycle`、`simulator.memory_pool`、`simulator.stream` | `core.event`、`core.timeline`、`core.memory`、`core.stream` |
| `memory`、`optimization`、`simulator.scheduler` | `training.memory`、`training.optimization`、`training.scheduler` |
| `rl.rollout`、`rl.requests` | `rollout.estimator`、`rollout.requests` |
| `profiler.calibration`、其余 `profiler` 模块、`search` | `utils.calibration`、`utils.profiler`、`utils.search` |
| `verl_adapter` | `adapters.verl` |

### 测量接口

`utils.profiler.npu_memory_profiler.measure_peak(backend, workload, device=...)` 接受已初始化的内存统计接口和训练步骤，在同步并重置峰值后运行步骤，返回步骤结果和采样值。`snapshot_parser.load_snapshot` 可以读取同一格式的JSON，字段为 `allocated_bytes`、可选的 `reserved_bytes` 和 `device_bytes`。采样值可传给 `compare_measurement(report, **snapshot)`。同一设备上的采样窗口应独占峰值重置，并与报告的rank和训练步骤对齐。运行时原生allocator快照格式需要单独适配。

## 逐层Attention与CP

`parallel.cp` 设置全局CP组大小，`parallel.cp_strategy` 提供默认策略。`model.attention_layers` 可以设置一项以供所有层复用，或按层分别填写。每项可覆盖默认策略、Attention头数和kernel。已有Ulysses和KV All-Gather配置可以沿用原来的字段。

| Attention | 已接入的分析模型 |
|---|---|
| MHA、GQA、MQA | Ulysses、KV All-Gather、Ring和Hierarchical。Ulysses要求本地Q/KV头数可整除内层通信组 |
| MLA、DSA | expanded KV可做头维A2A，latent KV可走KV All-Gather或Ring。DSA额外计入索引器和TopK候选空间 |
| SWA | Halo按窗口估算相邻KV交换。其余策略使用对应的通用通信模型 |
| GDN、KDA | Ulysses或状态前缀，计入chunk状态和状态摘要交换 |
| KCP | 逐层将MLA分配给Ulysses、KDA分配给状态前缀。要求TP=1、batch=1，KDA的key head维度不超过256 |

```bash
python -m memory_estimator examples/hybrid_kcp.json --compare --output kcp_report.json
python -m memory_estimator examples/multi_attention.json --output mixed_report.json
```

启用逐层模型时，`worst_rank.attention_layers` 提供Attention类型、实际策略、Q布局、前向及反向CP缓冲区和循环状态明细。报告中的Ring驻留、Halo、索引器和状态摘要仍是分析近似，实机验收需要对齐后端实现和采样边界。

## 结果解释

- `peak_allocated_bytes`: 抽象时序中模拟的 HBM Storage 峰值（对齐计入）。
- `peak_reserved_estimate_bytes`: allocated × (1 + reserve_overhead)，不是 allocator snapshot。
- `peak_device_estimate_bytes`: reserved 估计 + runtime_gib。
- `peak_host_bytes`: Host DDR 模拟峰值，可能与 HBM 峰值发生在不同时间。
- `breakdown`: HBM 峰值当时的类别归因，求和等于 allocated。
- `live_storages_at_peak`: HBM 峰值时存活的 Storage，包括候选来源与 Stream。
- `timeline`: 每个抽象逻辑 tick 的驻留空间；时间不是毫秒。
- `rank_summaries`: 每个选定 rank 的峰值。
- `groups`: 每组本地 / 恢复参数数量、Padding 元素、分片度和复制度。
- `fits_estimated_capacity`: 估计值相对配置容量的判断，不代表必定可运行。

## 源码映射与近似边界

此前审查的公开 Fork:
https://gitcode.com/BOCHENGZHANG/FSDPTurbo-official/tree/main/fsdp_turbo

| FSDPTurbo 源码位置（相对 fsdp_turbo） | 本实现 | 证据/偏差 |
|---|---|---|
| distributed/parallel_state.py | core.parallel.fsdp.Mesh | 独立 Dense/Expert/CP Mesh；按规则 Rank 排列 |
| distributed/fully_shard_parallel/fully_shard_parallel.py | models.layers、training.scheduler | 通信 Group、Prefetch 思路；不解析任意原生 apply_modules |
| distributed/fine_grained_fully_shard/strategy.py | training.scheduler | Native/Custom 单独后端 |
| distributed/fine_grained_fully_shard/state.py | training.scheduler.CustomFSDPScheduler | Hook 和通信上下文的保留条件；未精确实现设备 Stream |
| distributed/fine_grained_fully_shard/param_group.py | training.memory.communication | AG/RS 候选 Buffer；实际别名和事件栅栏待实测 |
| distributed/expert_parallel/expert_parallel.py | core.tensor、core.parallel.ep | EP Shard(0)、负载近似 |
| distributed/expert_parallel/expert_fully_shard_parallel.py | core.tensor、core.parallel.efsdp | 普通 EFSDP Shard(1)、LP AG Shard(0)、BF16 计算 FP32 归约 |
| distributed/expert_parallel/dispatcher*.py | core.parallel.ep | 仅假设系数，未验证不同后端实际中间张量 |
| distributed/context_parallel/ | core.parallel.cp、training.memory.attention | 逐层CP布局、通信缓冲区和循环状态估算 |
| memory/recompute, chunk_batch, chunk_loss | training.optimization.recompute、chunk_mbs、chunk_loss | 候选边界、保存激活、分块 Logits |
| memory/swap*, quantization/ | training.optimization.swap_activation、swap_optimizer、quantization | 候选预取、Host HBM 区间、量化 Scale / 缓存 |

原始 Ascend 仓库先前无法访问，本工程未重新验证官方 HEAD 或 torch_npu 源码。
本代码不是对该 Fork 的复制；通过独立分析模型重建估算框架。

### 当前功能边界

- 权重清单采用通用decoder/SwiGLU和逐层Attention投影，覆盖常见结构的主要张量。模型专有短卷积、归一化、共享专家、视觉和VP未纳入。共享embedding只统计一次。
- 分片使用 ceil-chunk；通信 padding 估算不等于 CANN/HCCL 实测。
- 支持文档中列出的KCP组合。整数Reshard和任意DTensor placement或Hook Graph留待扩展。
- 有独立 Native/Custom 后端；同层共享 Hook 的 Custom 支持上下文索引复用。
  Prefetch=0 表示候选隐式 lookahead=1。时间使用固定抽象 slot，
  未模拟实际带宽、Stream 队列、资源争用、真实 DAG 或 CUDA/NPU allocator。
- 假设通信输出、恢复权重、梯度等为独立 Storage，可能偏保守；
  未实现实际 tensor view/alias 识别、激活 Autograd trace。
- EP 按用户输入不均衡系数推导最大 receiver，其它 EP rank 共享剩余负载；
  Dispatcher 系数只是候选占用近似。不是精确路由。
- MXFP8 量化块及 Scale 编码为假设；W8A16 仅粗略权重编码，未验证实际 Scale 与 packed buffer。
- CPU offload、SwapOptimizer 预算、Recompute、ChunkBatch 及 ChunkLoss 都为候选模型，不是运行时实现。
- 仅训练 Forward / Backward / Optimizer Step；不包含模型加载、Checkpoint、DCP、首个通信库初始化峰值。
- steady_state=false 只改变 optimizer 状态首次创建时刻。
- 未验证实际预测误差；默认 workspace_bytes=0，生产使用必须校准。
- 未实现真正 allocator 碎片仿真；reserved 与 device 使用独立、可修改的估计项。

扩展建议：首先将实际 model.named_parameters()/DTensor local_shape 与 inventory
对齐，然后按目标 PyTorch 和 FSDPTurbo commit 接入真实 profiler/snapshot，替换
scheduler 时序与 operator 缓冲区假设。优先比较 allocated，再拟合 reserved 和 device。

## 示例结果（理论值）

`examples/moe_report.json` / `examples/moe_timeline.csv` 为本工程实际运行产物。
示例配置是演示用 12 层通用 MoE，16 卡，非真实模型配置，也非 NPU 实测。
