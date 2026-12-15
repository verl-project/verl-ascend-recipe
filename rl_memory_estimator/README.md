# RL显存估算框架

从张量清单计算每卡训练状态字节数，并用同一个显存事件账本估算Native FSDP2峰值或回放Custom FSDP事件。核心只依赖Python标准库，可在CPU环境运行。估算单位为字节。

## 快速开始

在仓库根目录运行以下命令。

```bash
python -m rl_memory_estimator rl_memory_estimator/example.json --mode static --rank 0
python -m rl_memory_estimator rl_memory_estimator/example.json --mode native --rank 1
python -m rl_memory_estimator rl_memory_estimator/example.json --mode trace --rank 0
python -m unittest rl_memory_estimator.test_estimator
```

示例的静态HBM账本在rank 0为240字节，在rank 1为192字节，差异来自不等长分片。不同rank的峰值要分别计算，再取最大值。静态账本按梯度和优化器状态均已建立的时点统计。Native和Trace模式从参数及已建立的优化器状态开始，随事件加入梯度和临时缓冲区。示例是手算用例，实机验收需要按下面的口径采集。

## 从PyTorch模型生成清单

可在应用FSDP、TP和EP之前，从CPU或meta device上的模型导出参数名、形状、dtype以及共享参数名。

```python
from rl_memory_estimator.model import describe_module

manifest = {
    "meshes": {"dense": {"dp": 2, "fsdp": 4}},
    "parameters": describe_module(model, mesh="dense"),
}
```

导出后根据训练策略填写每个参数的 `mesh`、`shards`、`grad_dtype` 和 `optimizer_states`。导出会合并指向同一Parameter对象的名称。不同Parameter对象共享底层存储时，需要在清单中人工合并。

## 输入和输出

- `meshes` 定义各逻辑网格的轴及大小，按JSON字段顺序进行行优先rank映射。同一world可以有独立的dense、expert、vocab和CP视图。
- `parameters` 每项对应一个独立权重存储。用 `shape`、`dtype`、`mesh` 和有序 `shards` 声明形状和布局。`shards` 把mesh轴映射到张量维度，按字段顺序切片。省略的轴复制存储。`pad_axis` 在最后一个分片轴上保留完整切片容量。共享权重在同一项的 `aliases` 列出。`grad_dtype` 缺省表示冻结参数。`optimizer_states` 逐项指定与参数分片同形状的状态dtype。主权重可作为一个优化器状态登记。`tier` 填写 `hbm` 或 `ddr`，`optimizer_tier` 单独指定优化器状态驻留位置。
- `persistent` 可登记已知字节数的常驻存储，比如标量优化器状态、模型buffer和固定工作区。每项填写唯一的 `name`、`nbytes`、`category` 和可选的 `tier`。先按rank将数据写入清单。
- `native.groups` 按前向顺序列出FSDP单元。组需要 `name`、规范参数名列表 `parameters` 和 `shard_axis`。还可指定布尔 `reshard_after_forward`、`param_dtype`、`reduce_dtype` 和每卡保存的 `activation_bytes`。额外mesh复制轴上的权重和梯度副本按HSDP计入。`native.schedule` 指定 `microbatches`、前向和反向prefetch深度以及 `sync_each_microbatch`。关闭逐microbatch同步时，完整梯度保留至最终同步。
- `events` 按实际或建模的完成次序排列。每条事件有唯一 `name`，可填写 `stream` 和前置事件列表 `after`，并可执行一次 `allocate` 或 `release`。跨流复制先分配目标，待依赖满足后释放原缓冲区，重叠期会计入两边内存。Trace模式可用相同张量清单分别回放不同实现。输出提供每层内存的峰值、触发事件、当时的类别明细和最终存活字节数。
- `observed` 可按rank记录实测对照。例如为rank 0填写 `{"static_hbm_bytes": 240, "native": {"peak_allocated_hbm_bytes": 512}}`。报告给出绝对误差、相对误差和是否达到阈值。静态阈值为1%，峰值默认5%，可在对应模式下通过 `tolerance` 选用其他阈值。观测值应对应同一个rank、模型配置和采样边界。

Native调度覆盖线性前向、反向复用或重取完整权重、显式prefetch、通信缓冲区和梯度累积。All-Gather按分片组填充大小计入聚合缓冲区，随后计入copy-out完整权重。Reduce-Scatter计入输入和输出暂存区。HSDP副本组的All-Reduce假设复用输出缓冲区，后端额外工作区可单独建模。当前Native按显式给出的平坦FSDP组和布尔Reshard运行。整数Reshard、嵌套组、动态图、算子临时张量、优化器更新临时区、后端通信内存和Allocator保留内存尚待接入。权重等元数据由清单提供，模型专用自动解析留在适配层。

## 对照FSDPTurbo与验收路线

| 阶段 | 本框架与FSDPTurbo的对照 | 验收口径 |
| --- | --- | --- |
| 静态张量 | `distributed/parallel_state.py` 的独立dense、expert、vocab和CP视图映射到 `DeviceMesh`，分片布局和持久态已实现 | 按rank核对唯一物理张量存储，目标≤1% |
| Native FSDP2 | `distributed/fully_shard_parallel/fully_shard_parallel.py` 中分组及prefetch映射到基础调度 | 固定配置并对齐梯度清零、优化器初始化和峰值重置边界，目标≤5% |
| Custom FSDP | `distributed/fine_grained_fully_shard/param_group.py` 中跨Comm Context的AG/RS等待和延迟释放可通过 `Event.after` 表达，待接入Hook Graph和自动事件生成 | 同配置比较Native与Custom的峰值及缓冲区生命周期 |
| MoE多维并行 | `distributed/expert_parallel/` 的EP/EFSDP可通过独立mesh表示，Dispatcher和负载不均衡需要每rank Token、专家容量及缓冲区推导 | 均衡与偏斜路由分别核对最重rank，典型配置峰值误差≤8% |
| 显存优化和量化 | `memory/` 的重算、分块与交换和 `quantization/` 的量化需要把存储变化和同一事件中的额外工作区一起写入账本 | 比较单项和组合，核对副本、量化scale、卸载与回搬重叠 |
| Runtime校准与搜索 | `training/memory_snapshot.py` 的 `max_memory_allocated` 可接到观测字段，HCCL、Workspace、Allocator和搜索待实现 | 按软硬件版本校准，保留独立配置验证，范围内目标≤5% |

表中源码路径相对于FSDPTurbo的 `fsdp_turbo/`。峰值验收使用对齐后的分配量。Reserved、设备总HBM和主机DDR分别采集，用于后续校准。
