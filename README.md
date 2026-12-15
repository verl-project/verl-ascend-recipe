# FSDPTurbo Memory Estimator (Python prototype)

独立、可运行、无 PyTorch/NPU 依赖的显存分析原型。以参数布局、Storage
生命周期和抽象时序为基础，对 Native / Custom FSDP 进行不同的调度近似。
**不是官方实现、实测 profiler 或经过校准的容量承诺。** 目前没有修改原始 GitCode 仓库。

## 快速开始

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

目录均位于 `memory_estimator/`。

| 模块 | 职责 |
|---|---|
| `config/` | 模型、并行、训练、显存优化和硬件配置，跨配置校验与JSON/YAML加载 |
| `parser/` | HF配置适配、逻辑模块及参数清单、从逻辑DTensor布局计算本地分片 |
| `parallel/` | FSDP和EFSDP分片、EP路由与Dispatcher、TP/CP的局部布局和通信大小 |
| `memory/` | 参数、梯度、优化器状态、激活、通信缓冲区和工作区 |
| `optimization/` | 重计算、Loss与Microbatch分块、激活和优化器状态交换、量化 |
| `simulator/` | 事件、Native/Custom调度、存储生命周期、通信流标识和内存对齐 |
| `profiler/` | 接入NPU内存计数器、读取标准化JSON快照、对照预测与实测峰值 |
| `search/` | 按估计设备容量扫描并行策略 |
| `tests/` | CPU单元测试与示例回归 |
| `estimator.py` | 组装逐rank训练时序、峰值归因和报告 |
| `__main__.py` | CLI和JSON/CSV导出 |

原有 `memory_estimator.config`、`layout`、`events`、`operators`、`scheduler`、`adapters` 和 `search` 导入路径继续可用。

### 测量接口

`profiler.npu_memory_profiler.measure_peak(backend, workload, device=...)` 接受已初始化的内存统计接口和训练步骤，在同步并重置峰值后运行步骤，返回步骤结果和采样值。`snapshot_parser.load_snapshot` 可以读取同一格式的JSON，字段为 `allocated_bytes`、可选的 `reserved_bytes` 和 `device_bytes`。采样值可传给 `compare_measurement(report, **snapshot)`。同一设备上的采样窗口应独占峰值重置，并与报告的rank和训练步骤对齐。运行时原生allocator快照格式需要单独适配。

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
| distributed/parallel_state.py | parallel.fsdp.Mesh | 独立 Dense/Expert/CP Mesh；按规则 Rank 排列 |
| distributed/fully_shard_parallel/fully_shard_parallel.py | parser.module_graph、simulator.scheduler | 通信 Group、Prefetch 思路；不解析任意原生 apply_modules |
| distributed/fine_grained_fully_shard/strategy.py | simulator.scheduler | Native/Custom 单独后端 |
| distributed/fine_grained_fully_shard/state.py | simulator.scheduler.CustomFSDPScheduler | Hook 和通信上下文的保留条件；未精确实现设备 Stream |
| distributed/fine_grained_fully_shard/param_group.py | memory.communication | AG/RS 候选 Buffer；实际别名和事件栅栏待实测 |
| distributed/expert_parallel/expert_parallel.py | parser.dtensor_parser、parallel.ep | EP Shard(0)、负载近似 |
| distributed/expert_parallel/expert_fully_shard_parallel.py | parser.dtensor_parser、parallel.efsdp | 普通 EFSDP Shard(1)、LP AG Shard(0)、BF16 计算 FP32 归约 |
| distributed/expert_parallel/dispatcher*.py | parallel.ep | 仅假设系数，未验证不同后端实际中间张量 |
| distributed/context_parallel/ | parallel.cp、memory.attention | 逐层CP布局、通信缓冲区和循环状态估算 |
| memory/recompute, chunk_batch, chunk_loss | optimization.recompute、chunk_mbs、chunk_loss | 候选边界、保存激活、分块 Logits |
| memory/swap*, quantization/ | optimization.swap_activation、swap_optimizer、quantization | 候选预取、Host HBM 区间、量化 Scale / 缓存 |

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
