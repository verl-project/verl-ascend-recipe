# verl 强化学习显存估算器

假设我们用 8 张卡训练一个小型语言模型，每张卡有 32 GiB 显存。更新一次参数，单卡的显存用量不到 3 GiB。如果还要用这 8 张卡为每个问题生成 4 个回答，单卡的峰值显存会增加多少？

在强化学习（Reinforcement Learning，RL）中，模型先为一批问题生成回答，再根据回答的得分更新参数。生成回答时，推理引擎要为正在处理的请求保存键和值（KV Cache）。更新参数时，训练引擎要保存激活和梯度。这两部分数据能否用同一块显存，取决于它们各自在什么时候分配、什么时候释放。

这个估算器在 CPU 上模拟上述过程。给定模型结构、训练负载和设备分配方式，我们可以查看每张卡在各个阶段保存了哪些数据，找出显存用量最大的时刻，再改变一项配置，看看峰值会怎样变化。

| 手头已有的配置 | 从哪里开始 |
| --- | --- |
| Kimi K3 的 verl 训练脚本，使用 FSDP Turbo 和 vLLM-Ascend | [沿用训练参数，比较首次更新前后的两轮采样](memory_estimator/README.md) |
| 一组训练和推理参数，想比较同卡、分池或不同缓存容量 | [用通用的 GRPO 和 PPO 示例估算](#一估算一轮-grpo-需要多少显存) |
| 模型结构和训练并行配置，想查看某一层的显存开销 | [单独估算训练显存](#三单独估算训练显存) |
| 已解析的 verl v1 配置和实际设备清单 | [对照训练代码和设备上的观测结果](#四怎样和设备上的测量结果对照) |

以下命令均从仓库根目录运行。通用 JSON 示例只需要 Python 3.10 或更高版本。读取 YAML 配置需要 PyYAML，K3 的 Hydra 入口还需要配方指定的 verl 环境。文中的 GiB 和 MiB 分别按 $2^{30}$ 和 $2^{20}$ 字节计算。

## 一、估算一轮 GRPO 需要多少显存

我们先让模型为 8 个问题各生成 4 个回答。一个问题和它的一条回答组成一条轨迹，这一轮采样（Rollout）共得到 32 条轨迹。训练器比较同一问题下各个回答的得分，用它们更新策略模型（Actor）。这种根据组内相对得分更新策略的方法称为组相对策略优化（GRPO）。

[这个示例](examples/rl_grpo_colocated.json)让 Actor、参考模型和推理引擎轮流使用同一组 8 张卡。每次更新参数用 16 条轨迹，平均分到每张卡上是 2 条。因此，一轮采样得到的数据可以更新两次参数。

```bash
python3 -m memory_estimator.rl examples/rl_grpo_colocated.json \
  --output grpo.json --timeline grpo_timeline.csv --stages grpo_stages.csv
```

打开 `grpo_stages.csv`，先看第 0 步。`rollout` 是生成回答的阶段，`actor_update` 是更新参数的阶段。两者在这一步的单卡峰值分别为 21.30 GiB 和 2.95 GiB。为什么生成回答会比训练多用这么多显存？

### 请求用了多少缓存，引擎又分配了多少？

本例中，输入和回答各有 1,024 个 token。推理时，每两张卡组成一个张量并行组，4 个组各处理 8 条请求。查看 `grpo.json` 中的 `rollout_ranks["0"]`，会发现两个相差很大的数字。

| 字段 | 0 号卡上的用量 | 计算的是什么 |
| --- | ---: | --- |
| `peak_cache_demand_bytes` | 64 MiB | 保存这批请求的键和值，最多需要多少空间 |
| `kv_pool_bytes` | 19.81 GiB | 推理引擎为缓存池分配了多少空间 |

这 64 MiB 是怎样算出来的？[示例模型](examples/dense.json)有 8 层，每层有 4 个 KV 头，分到每张卡上是 2 个头。每个头的维度为 64，键和值各用 2 字节保存一个元素。因此，8 条请求在这张卡上的缓存用量为

$$
8 \times 2{,}048 \times 8 \times 2 \times 64 \times 2 \times 2
= 67{,}108{,}864\ \text{字节} = 64\ \mathrm{MiB}.
$$

那么，为什么引擎分配了将近 20 GiB？本例选择了 `cache_mode="budget"`。推理引擎可以使用单卡显存的 65%，即 $32 \times 0.65 = 20.8$ GiB。扣除推理权重、工作空间等开销后，余下约 19.81 GiB 都分给了缓存池。即使当前请求只用到其中的 64 MiB，只要引擎没有释放缓存池，训练引擎就无法使用其余空间。

如果只按这批请求的需要分配缓存，显存峰值会出现在什么阶段？我们保持模型、请求和并行配置不变，只修改 `cache_mode`。

```python
from dataclasses import replace

from memory_estimator.rl import RLMemoryEstimator, load_rl_config

cfg = load_rl_config("examples/rl_grpo_colocated.json")
for mode in ("budget", "demand"):
    rollout = replace(cfg.rollout, cache_mode=mode)
    report = RLMemoryEstimator(replace(cfg, rollout=rollout)).estimate()
    stages = report["stage_peaks"]
    peak = max(stages, key=lambda name: stages[name]["allocated_bytes"])
    print(mode, peak, round(report["peak_device_estimate_bytes"] / 2**30, 3))
```

| 缓存分配方式 | 生成回答（GiB） | 更新参数（GiB） | 计入预留后的单卡峰值（GiB） |
| --- | ---: | ---: | ---: |
| 用完引擎预算 `budget` | **21.30** | 2.95 | 22.365 |
| 按请求需要分配 `demand` | 1.56 | **2.95** | 3.102 |

*表 1　两种缓存分配方式下的显存估算。中间两列已经计入每张卡 0.5 GiB 的运行时开销，最后一列再按峰值的 5% 预留空间。计算时使用未取整的字节数。*

按需分配时，生成回答只需要 1.56 GiB，低于更新参数所需的 2.95 GiB。这时，即使继续减少推理缓存，整轮峰值也不会再随之降低。两行结果描述的是两种分配假设。要判断实际任务更接近哪一种，还要看引擎启动时分配了多少块缓存，以及结束采样后是否释放了它们。已知缓存池容量时，可以将 `cache_mode` 设为 `fixed`，再用 `fixed_cache_gib` 填入每张卡上的缓存池大小。

### 如何从报告中找到峰值

如果只想知道当前设备能否容纳这批请求，可以先看 `feasible_candidate`。这里有两个条件。一是所有设备的估算用量都不超过各自的容量（`fits_capacity`），二是缓存池足以容纳目标请求，且推理引擎的开销没有超出自己的预算（`rollout_cache_fits`）。即使整张卡还有空闲显存，分给推理引擎的缓存也可能不够。

接下来可以从整轮峰值逐步查到具体的存储。

| 想了解的问题 | 在 `grpo.json` 中查看 |
| --- | --- |
| 哪张卡用量最大，当时在做什么？ | `worst_device` 给出卡号，`device_results` 中该卡的 `active_stages_at_peak` 给出阶段 |
| 同一阶段各张卡的用量相差多少？ | `stage_device_peaks` 按训练步和阶段列出各卡峰值，`stage_peaks` 取其中最大值。第一轮采样的键为 `0:rollout` |
| 峰值时，哪些数据还留在卡上？ | 该卡的 `breakdown` 按类别汇总，`live_storages_at_peak` 列出各块存储。结合 `grpo_timeline.csv` 可以查看前后变化 |
| 更新一次要做多少次前向和反向传播？ | `stage_parameters` 下的 `0:actor_update` 给出本卡样本数、微批大小和累积次数。采用动态分批时，`per_device` 还列出各卡的批量形状 |
| 等待训练的轨迹占用多少主机内存？ | `controller_host_peak_bytes` 和 `controller_timeline` 分别记录控制器的主机内存峰值和变化过程 |

将报告中的 `peak_device_estimate_bytes` 除以 $2^{30}$，就得到表 1 最后一列的数值。Python 返回的报告用整数表示卡号，写入 JSON 后，字典的键会变成字符串。例如，读取 0 号卡的缓存容量时，Python 接口使用 `report["rollout_ranks"][0]`，从 JSON 读回后使用 `report["rollout_ranks"]["0"]`。

## 二、训练和推理使用不同的设备时，怎样估算？

如果一组设备负责生成下一批回答，另一组设备同时用上一批回答更新参数，两个阶段就可能在时间上重叠。此时，要先确定每一份数据放在哪张卡上。两张卡即使在同一时刻各自达到峰值，也不需要把它们的显存相加来选择单卡容量。

[异步 PPO 示例](examples/rl_ppo_separate_async.json)使用 16 张卡。0 至 7 号卡负责训练和打分，8 至 15 号卡负责生成回答。与前面的 GRPO 示例相比，这里还要计算价值模型（Critic）和奖励模型的显存。

```bash
python3 -m memory_estimator.rl examples/rl_ppo_separate_async.json \
  --output ppo.json --timeline ppo_timeline.csv --stages ppo_stages.csv
```

在 `ppo_stages.csv` 中，两个阶段的起止时间可以重叠。每行记录该时间段内整张卡的最大用量，其中可能包含同时运行的其他任务。要分清各项开销，可以在 `ppo_timeline.csv` 中选定一张卡，再对照 `device_results` 中该卡峰值时仍在运行的阶段。时间轴上的一个刻度（tick）表示执行先后和相对时长，不能直接换算成毫秒。

### 把示例换成自己的任务

先在 `cluster` 中填入卡数、单卡容量、分配对齐粒度和运行时开销，再给 `actor`、`reference`、`critic`、`reward` 和 `rollout` 填写各自的 `devices`。所有角色共用一套物理卡号。各训练角色的 `config` 可以直接写在文件中，也可以引用相对于该文件的训练配置。

设备分配确定后，再按下面三个问题填写[工作流配置](memory_estimator/rl/config.py)。

| 需要确定的内容 | 对应配置 |
| --- | --- |
| 每轮处理多少数据？ | `workload` 指定问题数、每题回答数、输入和回答长度。`actor_minibatch` 和 `critic_minibatch` 按每次更新使用的全局轨迹数填写 |
| 推理时每张卡保存什么？ | `rollout` 指定 TP、PP、EP、权重和缓存精度、并发数、缓存容量、计算图与工作空间。`free_cache_engine` 决定采样结束后是否释放缓存 |
| 哪些阶段会同时运行？ | `workflow` 指定算法、调度方式、奖励来源、权重同步频率、验证和保存检查点的间隔。已知各阶段相对时长时，可用 `stage_durations` 替换默认值 |

`sync` 按同步流程执行。`separate_async` 要求训练和推理设备不重叠，`queue_batches` 至少为 2，才能让当前批和预取批同时存在。`colocate_async` 用同卡上的阶段切换近似异步执行。查看 `ready_queue_timeline` 和 `policy_lag_at_update`，可以了解有多少批数据在等待更新，以及生成这些数据的策略比更新时的策略落后多少步。

### 回答长度不同，或者中途调用工具怎么办？

假设模型先生成 8 个 token，调用工具，等待 4 个时间刻度后收到 12 个 token 的结果，再继续生成 16 个 token。等待期间可以把计算资源让给其他请求，但为了继续生成，还要保留已有的缓存。

[多轮对话与多教师蒸馏示例](examples/rl_mopd_agent_async.json)用 `[[8, 12, 4], [16, 0, 0]]` 表示这条轨迹。`workload.trajectory_profiles` 中每轮的三个数依次为回答长度、工具返回长度和等待时间。

```bash
python3 -m memory_estimator.rl examples/rl_mopd_agent_async.json \
  --output agent.json --timeline agent_timeline.csv
```

生成时，将 `rollout.dynamic_scheduling` 设为 `true`，引擎就可以在一条请求结束后，接着处理下一条请求。`max_num_seqs` 限制同时处理的请求数，`max_num_batched_tokens` 限制调度一步可以处理的 token 数。长输入可以用 `prefill_chunk_tokens` 分块。若多条请求含有相同的前缀，`prefix_paths` 用完整缓存块的标识记录共享部分。开启 `prefix_sharing` 后，只有此前各块也都相同时，当前块才能共享。每轮采样从空缓存开始，`prefix_cache_blocks` 限制本轮保留的空闲块数。

更新参数时，可以用 `data_layout` 选择补齐（`padded`）、去除填充（`remove_padding`）或拼接序列（`packing`）。开启 `dynamic_batch` 后，`max_tokens_per_rank` 限制上下文并行切分后每张卡一个微批的 token 数。拼接时可以在同一个 mini-batch 内按长度重新排列轨迹，序列边界仍然保留。

在分池任务中，`queue_low_watermark` 控制何时恢复预取。允许中断生成时，可用 `partial_rollout` 和 `partial_replay_ticks` 模拟恢复前的重算，从 `rollout_fragments` 查看各段使用的策略版本。

进行单教师或多教师在线蒸馏（OPD、MOPD）时，将 `workflow.algorithm` 设为 `opd` 或 `mopd`。样本可以轮流分给教师，也可以通过 `workload.teacher_routes` 指定。教师和学生应使用相同的 token ID 映射。选择只保存采样 token 的对数概率，或保存教师的 top-k 结果，会影响传输的数据量、队列和计算 KL 散度所需的临时空间。

## 三、单独估算训练显存

如果峰值出现在 Actor 更新阶段，下一步就要看，峰值时卡上除了参数、梯度和优化器状态，还保存着多少激活和通信缓冲区。只分析训练时，可以直接使用[稠密模型](examples/dense.json)或[混合专家模型](examples/moe.json)的配置。

```bash
python3 -m memory_estimator examples/dense.json \
  --output dense_report.json --timeline dense_timeline.csv
python3 -m memory_estimator examples/moe.json --compare \
  --output moe_report.json --timeline moe_timeline.csv
```

这两个文件使用估算器自己的配置格式，都包含模型、并行方式、训练批量、显存优化和硬件配置。默认遍历所有 rank，找出分配显存峰值最大的一个，再生成该 rank 的时间线。只关心部分设备时，可以在命令后加上 `--rank 0 --rank 3`。安装本项目后，也可以用 `fsdpturbo-memory` 和 `verl-memory` 分别调用独立训练和通用 RL 入口。

### 参数量相同，为什么训练峰值会不同？

第二条命令中的 `--compare` 让同一个 12 层、16 卡的 MoE 模型分别采用两种 FSDP 调度方式。假设下一组参数已经收集完成，而上一组通信使用的缓冲区还无法复用，两组数据就会同时占用显存。改变缓冲区的释放时刻，即使每张卡保存的参数量不变，峰值也可能发生变化。

| 调度方式 | 分配显存峰值（GiB） | 估算的整卡峰值（GiB） |
| --- | ---: | ---: |
| `native` | 1.674 | 2.341 |
| `custom` | 1.745 | 2.419 |

*表 2　同一份 MoE 配置在两种调度假设下的估算结果。示例使用通用模型，数值不代表两种实现在 NPU 上的实测差异。*

打开 `moe_report.json`，分别展开 `native` 和 `custom`，再看各自的 `worst_rank`。不加 `--compare` 时，直接从顶层读取 `worst_rank` 即可。

以 `custom` 为例，峰值时仅 ReduceScatter 的输入就占用了约 597 MiB。此时还保留着尚未切分的梯度、归约输出和本卡累积的梯度。把 `breakdown` 中同一时刻的各项相加，得到 `peak_allocated_bytes`，约为 1.745 GiB。各块存储的对齐开销已计入其中。

独立训练示例为分配器额外预留 10%，再计入 0.5 GiB 的运行时开销，得到约 $1.745 \times 1.10 + 0.5 = 2.42$ GiB。这里先计算 `peak_reserved_estimate_bytes`，再加上运行时开销。第一节的通用 RL 示例则先把运行时开销放到每张卡的时间线上，再对整卡峰值计算预留。对照两份报告时要留意这个区别。

`rank_summaries` 可以用来比较各个 rank 的峰值。要看某一组参数在分片前后的大小、补齐量和复制份数，可以查阅 `worst_rank.groups`。主机内存峰值 `peak_host_bytes` 单独计算，它和设备显存峰值未必出现在同一时刻。

### 比较不同的并行配置

同样是 16 张卡，普通参数和路由专家可以采用不同的切分方式。下面先计算当前配置的峰值，再分别改变普通参数的分片数、专家参数的分片数和上下文并行度。

```python
from memory_estimator import MemoryEstimator, load_config
from memory_estimator.config import GIB
from memory_estimator.search import search_strategies

cfg = load_config("examples/moe.json")
report = MemoryEstimator(cfg).estimate()
peak = report["worst_rank"]
print(peak["rank"], peak["peak_allocated_bytes"] / GIB)
for category, size in peak["breakdown"].items():
    print(category, size / GIB)

search = search_strategies(
    cfg, fsdp_values=[4, 8], tp_values=[2], ep_values=[4],
    efsdp_values=[2, 4], cp_values=[1, 2],
)
print(search["results"][:3])
```

`results` 优先列出能放入单卡容量的配置，再按估算用量从小到大排序。无法组成相应并行组的配置及原因列在 `rejected` 中。这里仅比较显存。分片数增加后，每张卡保存的权重可能变少，收集权重的通信时间却可能变长。

### 各层使用不同的注意力时

如果模型交替使用多种注意力，按同一个公式估算所有层就可能漏算一部分存储。例如，计算滑动窗口注意力（SWA）时，要知道相邻设备间需要交换多长的上下文。计算 Kimi Delta Attention（KDA）时，还需要知道每个头保存的状态有多大。

用 `parallel.cp` 设置上下文并行度（CP），用 `parallel.cp_strategy` 设置默认通信方式。`model.attention_layers` 可以只填一项，供所有层共用，也可以逐层指定注意力类型、头数、计算内核和并行策略。

| 注意力类型 | 计算本地用量时需要考虑的因素 |
| --- | --- |
| MHA、GQA、MQA | Ulysses 沿头维度交换数据，本地 Q 和 KV 头数要能被组大小整除。还可选择 KV All-Gather、Ring 或分层通信 |
| MLA、DSA | 展开的 KV 可以沿头维度交换，压缩后的 KV 可以采用 KV All-Gather 或 Ring。DSA 还要保存索引和 top-k 候选 |
| SWA | 采用 Halo 交换时，滑动窗口大小决定了从相邻设备取回的 KV 数量 |
| GDN、KDA | 按 Ulysses 或状态前缀的方式计算分块状态和交换状态摘要的空间 |
| 混合 MLA 和 KDA 的 KCP 配置 | MLA 使用 Ulysses，KDA 交换状态前缀。当前要求 TP=1、`training.batch=1`，且 KDA 每个键头的维度不超过 256 |

```bash
python3 -m memory_estimator examples/hybrid_kcp.json --compare --output kcp_report.json
python3 -m memory_estimator examples/multi_attention.json --output mixed_report.json
```

采用逐层配置时，`worst_rank.attention_layers` 列出各层的通信方式、查询张量的布局、前后向通信缓冲区和循环状态。上述布局适用于通用训练估算。K3 同步 GRPO 示例使用配方指定的训练和推理布局，适用范围见 [K3 指南](memory_estimator/README.md)。

## 四、怎样和设备上的测量结果对照？

假设估算器认为峰值发生在权重同步时，训练日志却显示采样耗时最长。两者并不矛盾。训练器等待采样结果的时间可能很长，导出完整权重所需的缓冲区却可能只存在很短的时间。要确认这段时间用了多少显存，需要找到实际收发权重的进程，在同一张卡上对照计算和显存分配记录。

### 从 verl 配置找到执行阶段

通用的 verl v1 入口需要两份文件。一份记录解析后的训练参数，另一份说明模型配置在哪里、每个角色使用哪些物理卡以及每张卡的容量。下面用随仓库提供的小模型演示。

```bash
python3 -m memory_estimator.adapters.verl \
  examples/verl_resolved_tiny.json examples/verl_deployment_tiny.json \
  --output verl_execution_report.json
```

要在本地源码中查找每个阶段的调用位置，可以再传入 `--source` 和 `--turbo-source`。[源码对照](VERL_SOURCE_MAPPING.md)以权重同步为例，说明如何从报告找到具体的函数，再确认一个缓冲区什么时候可以释放。已有 Worker 观测记录、事件依赖或存储分配记录时，可按[集成说明](INTEGRATION_DESIGN.md)读入。以往测试覆盖的场景见[验证报告](VALIDATION_REPORT.md)。

### 在一张卡上测量一次参数更新

在已经初始化设备的训练进程中，[measure_peak()](memory_estimator/utils/profiler/npu_memory_profiler.py) 会先同步设备并重置峰值计数器，执行传入的训练步骤，再同步一次，返回训练结果和峰值。采样期间要避免其他任务重置同一组计数器。

对照独立训练报告时，先确认模型、微批、训练步和 rank 相同。将 `measure_peak(backend, workload, device=...)` 返回的第二项传给 `memory_estimator.adapters.compare_measurement(report, **snapshot)`，就可以比较估算值和实测值。若从文件读取，使用 [load_snapshot()](memory_estimator/utils/profiler/snapshot_parser.py) 载入包含 `allocated_bytes` 的 JSON，还可以提供 `reserved_bytes` 和 `device_bytes`。这三项分别对应已分配的空间、分配器保留的空间和整卡用量。

### 记录一次权重同步

通用估算器用 `sleep_ticks`、`wakeup_ticks` 和 `weight_restore_groups` 描述引擎休眠和恢复的过程。`sync_export_mode` 除默认的 `legacy` 外，还可选流式导出（`streaming`）或分层导出（`layered`），`sync_transport` 则指定缓冲区在设备（`device`）还是主机（`host`）上。

在实际的 verl Worker 中，可以把已经初始化的 FSDP Actor 引擎和推理适配器传给 [VerlHybridRuntime](memory_estimator/rl/runtime.py)。共卡时需要开启 `free_cache_engine`，暂停接收新请求，等待当前请求结束，并提供跨 rank 的异步同步操作。所有参与集合通信的 rank 都要调用 `await runtime.sleep()` 和 `await runtime.wake_and_sync(version, step=step)`。默认由 `get_per_tensor_param(layered_summon=True)` 导出权重，再由 vLLM 或 SGLang 加载。

分池时可调用 `await sync_disaggregated(manager, version)`，等待已有的 Checkpoint Engine 完成同步。共卡时还可以把 `NPUPhaseObserver` 传给运行时，分别记录唤醒权重、写入权重和恢复缓存时的峰值。

### 将训练记录与显存快照对齐

如果已经采集了 Chrome Trace，可以在同一 Worker 上开启 TorchNPU 的显存分配历史记录，再用 `memory_estimator.utils.profiler.npu_memory_profiler.export_torchnpu_snapshot(torch.npu.memory, path)` 导出快照。快照中带有 `time_us` 的记录要覆盖待分析阶段的开始和结束时刻。

假设推理进程中的 0 号卡对应集群中的 8 号卡，Trace 中的 `gen` 记录了该进程实际生成回答的时间。可以把下面的内容保存为 `trace_manifest.json`，把文件名替换为自己的记录。路径相对于清单所在目录。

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

这里假设两份记录使用相同的时钟。若时钟不同，需要将实测的时间差填入 `clock_offset_us`。程序读取持续时间大于零的完整事件（`ph="X"`）。事件中已有训练步编号时可以省去 `first_step`。如果 `gen` 只记录了训练器等待结果的时间，应改用推理进程中执行生成的事件。

```bash
python3 -m memory_estimator.rl examples/rl_mopd_agent_async.json \
  --trace-manifest trace_manifest.json --output calibrated.json
```

已有逐阶段峰值时，也可以用 `--measurements` 传入 JSON 数组。每项填写 `name`、`step`、`device`、`allocated_bytes`，以及可选的 `reserved_bytes`。程序按阶段、训练步和设备配对，取同一阶段实测值与估算值之比的中位数作为校准系数。报告中的 `calibration` 保存系数，`calibrated` 保存调整后的结果。

要检查这组系数能否用于另一批数据，可以单独保存 `calibration` 对象，用 `--calibration` 读入，同时传入另一批数据的测量值，在 `calibration_validation` 中查看误差。分配器未记录的 CANN、HCCL 等开销仍需另行测量。

### 根据实测速度分配训练卡和推理卡

对于 `separate_async`，还可以在第二节的 PPO 命令后加上 `--search rates.json`，比较不同的设备分配方式。训练时按每张卡统计速度，推理时按每个完整副本统计预填充和解码的速度。

| `rates.json` 中的字段 | 如何填写 |
| --- | --- |
| `train_tokens_per_second_per_device` | 每张训练卡每秒处理的 token 数 |
| `prefill_tokens_per_second_per_replica` | 每个推理副本每秒预填充的 token 数 |
| `decode_tokens_per_second_per_replica` | 每个推理副本每秒生成的 token 数 |
| `seconds_per_tick` | 其他阶段每个时间刻度对应的秒数 |
| `actor_counts` | 可选，列出要比较的训练卡数 |

在 `strategy_search` 中，`rejected` 记录配置被排除的原因，例如剩下的卡无法组成完整的推理副本，`candidates` 列出可以估算的配置及其显存和吞吐量。先排除容量不足的配置，再看 `pareto` 中的方案。例如，在显存用量相同的两种方案中，只需保留吞吐量较高的一种。如果提高吞吐量需要更多显存，就要根据单卡余量来取舍。这里的速度应取自相同软硬件和相近负载下的测量结果。

## 五、估算结果可以用来判断什么？

回到开头的 8 卡示例。给定同一批问题和回答，如果推理引擎保留整个预算允许的缓存池，单卡峰值约为 22.37 GiB。如果只分配这批请求需要的缓存，峰值就降到约 3.10 GiB，出现在 Actor 更新阶段。两次估算用的是同一个模型。要选用哪一个结果，首先要弄清楚实际的推理引擎怎样分配和释放缓存。

同样，在比较两种训练配置时，可以先用估算器找出造成差异的几项开销，再到设备上检查这些数据是否确实同时存在。下面几类假设对结果的影响较大。

**模型结构与分片方式。** 通用训练示例按解码器、SwiGLU 和逐层注意力的形状统计参数，共享的词嵌入权重只算一次。`memory_estimator.adapters.from_hf_config()` 可以从常见的 Hugging Face 配置提取这些参数。模型特有的短卷积、归一化、共享专家和视觉模块需要另行核对。通用模型将张量分成向上取整的连续块，实际训练时还要对照本地分片的形状、补齐方式和专家路由分布。`expert_imbalance` 只描述最忙的接收方比平均负载高出多少。

**计算与通信重叠的时间。** 通用训练调度器按相对顺序安排预取、计算和梯度归约，预取深度为 0 时仍会考虑提前一组收集参数的情况。`custom` 还会根据同一层内各组参数是否共用钩子，决定何时复用通信缓冲区。通用模型将通信输出、展开的权重和梯度等分别计入。如果实际实现复用了同一块存储，估算结果可能偏高。反过来，异步通信尚未结束、缓冲区推迟释放，也可能使实测峰值更高。

**配置中看不到的开销。** 通用训练配置中的 `workspace_bytes` 默认为 0。算子的工作空间、MXFP8 或 W8A16 的量化参数和临时副本、重算与分块计算时保留的激活，以及卸载到主机后再取回的数据，都需要和对应版本的实现对照。通用推理模型对 vLLM 和 SGLang 使用相同的估算公式。分配器碎片、Ray 对象存储和通信库的实际占用也需要分别测量。

独立训练报告只覆盖前向传播、反向传播和优化器更新。设置 `training.steady_state=false` 后，优化器状态从第一次更新开始计入。通用 RL 示例按稳态估算。若要比较 K3 首次更新前后的差异，请使用 [K3 配方入口](memory_estimator/README.md)。

通用 RL 报告可以按配置加入验证和保存检查点的阶段。对于模型加载、首次初始化通信库和恢复检查点等过程，还应单独测量。因此，`fits_estimated_capacity` 只说明当前假设下的训练峰值在容量以内。

## 附录一 目录与职责

代码按 [RFC #260](https://github.com/verl-project/verl-ascend-recipe/issues/260) 组织。通用示例在 [examples/](examples/)，K3 的模型配置和启动脚本在 [memory_estimator/examples/kimi_k3/](memory_estimator/examples/kimi_k3/)。从一组训练参数到分阶段报告的计算过程，见 [K3 代码结构](memory_estimator/README.md#附录二-代码结构)。

原先通过 `memory_estimator.config`、`layout`、`events`、`operators`、`scheduler`、`adapters` 和 `search` 导入的公开接口仍可使用。原有的 `python3 -m memory_estimator.verl_adapter` 命令会调用 `memory_estimator.adapters.verl`。如果代码直接导入了内部模块，可按下表更新路径。表中的路径均省略了 `memory_estimator.` 前缀。

| 原模块 | 现在的位置 |
| --- | --- |
| `config`、`parallel` | `core.config`、`core.parallel` |
| `parser.module_graph`、`parser.dtensor_parser`、`parser.hf_model_parser` | `models.layers`、`core.tensor`、`adapters.hf_model_parser` |
| `simulator.event`、`simulator.tensor_lifecycle`、`simulator.memory_pool`、`simulator.stream` | `core.event`、`core.timeline`、`core.memory`、`core.stream` |
| `memory`、`optimization`、`simulator.scheduler` | `training.memory`、`training.optimization`、`training.scheduler` |
| `rl.rollout`、`rl.requests` | `rollout.estimator`、`rollout.requests` |
| `profiler.calibration`、其余 `profiler` 模块、`search` | `utils.calibration`、`utils.profiler`、`utils.search` |
| `verl_adapter` | `adapters.verl` |

## 附录二 如何核对 FSDP Turbo 的计算过程

通用训练模型参考了 [FSDP Turbo 的公开分支](https://gitcode.com/BOCHENGZHANG/FSDPTurbo-official/tree/main/fsdp_turbo)。下表保留了当时对照的源码位置，便于在自己的版本中查找相应实现。文件名相对于 `fsdp_turbo/`，不能据此确认其他版本会执行同一段代码。

| 要核对的计算 | FSDP Turbo 源码 | 估算器中的对应模块 |
| --- | --- | --- |
| 普通参数和专家参数分别在哪些卡上切分 | `distributed/parallel_state.py` | `core.parallel.fsdp.Mesh` |
| 哪些参数一起收集，何时开始预取 | `distributed/fully_shard_parallel/fully_shard_parallel.py` | `models.layers`、`training.scheduler` |
| 同层多个模块怎样共用钩子，通信缓冲区保留到何时 | `distributed/fine_grained_fully_shard/` 下的 `strategy.py`、`state.py`、`param_group.py` | `training.scheduler`、`training.memory.communication` |
| 专家权重怎样切分，路由后每张卡收到多少数据 | `distributed/expert_parallel/` 下的 `expert_parallel.py`、`expert_fully_shard_parallel.py` 和 `dispatcher*.py` | `core.tensor`、`core.parallel.ep`、`core.parallel.efsdp` |
| 上下文切分后需要交换哪些数据 | `distributed/context_parallel/` | `core.parallel.cp`、`training.memory.attention` |
| 哪些激活需要保存，何时分块、卸载或量化 | `memory/` 下的重算、分块和交换模块，以及 `quantization/` | `training.optimization` |

修改配置或计算方法后，可以在仓库根目录运行 CPU 测试。表 2 的示例还可与仓库中的[训练报告](examples/moe_report.json)和[时间线](examples/moe_timeline.csv)对照。

```bash
python3 -m unittest discover -s memory_estimator/tests -v
```
