# verl 训推一体显存估算器

`memory_estimator` 读取 verl 训练脚本的 Hydra 参数和本地模型配置，在 CPU 上估算训推同卡时各阶段的显存用量。启动集群前，可以用它检查初始化时的参数能否放进单卡、推理缓存能否容纳目标并发，以及哪一步最容易超出显存预算。

当前支持 **Kimi K3 的同步同卡 GRPO**，训练使用 FSDP Turbo，推理使用 vLLM-Ascend。估算过程中无须启动 Ray、初始化分布式进程组或加载模型权重。

[使用方式](#使用方式) · [解读报告](#解读报告) · [基础设计](#基础设计) · [目录结构](#目录结构) · [适用范围与验证](#适用范围与验证) · [Kimi K3 算例](examples/kimi_k3/README.md)

## 使用方式

### 运行环境

以下命令均在仓库根目录运行。已有训练脚本时可以直接复用它的参数，也可以先[运行随附示例](#运行随附示例)。

| 入口 | 需要准备的内容 |
| --- | --- |
| 命令行或 Hydra `DictConfig` | Python 3.10 及以上、[K3 配方指定的 verl 环境](https://github.com/verl-project/verl-ascend-recipe/blob/80eb4f0c31ebb79c87d2cccf9fa71f723a5d8673/Kimi-K3/README.md#L73-L91)及[对应补丁](https://github.com/verl-project/verl-ascend-recipe/tree/80eb4f0c31ebb79c87d2cccf9fa71f723a5d8673/Kimi-K3/patch) |
| Python `dict` | Python 3.10 及以上、已解析的完整 verl 任务配置和本地模型 `config.json`。估算器只需 Python 标准库 |

运行 `bash install_verl.sh --recipe memory_estimator --show` 可以查看 [verl 基础版本](REQUIRED_VERL.txt)和安装命令，安装后还需应用 `verl.patch`。

### 从训练脚本调用

假设训练脚本已把算法、模型、并行度、批量和集群配置组装到 Bash 数组 `PPO_OVERRIDES`。把估算分支放在参数组装完成之后、启动 Ray 和准备训练数据之前，就可以让估算和训练使用同一组参数。

```bash
if [[ "${ESTIMATE_ONLY:-0}" == 1 ]]; then
  exec python3 -m memory_estimator "${PPO_OVERRIDES[@]}" \
    +estimator.hbm_gib=64 \
    +estimator.reserve_gib=4 \
    +estimator.output=report.json
fi

# 原训练入口
python3 -m verl.trainer.main_ppo "${PPO_OVERRIDES[@]}"
```

运行脚本时设 `ESTIMATE_ONLY=1` 即可只执行估算。[命令行入口](__main__.py) 从 `pkg://verl.trainer.config` 加载 `ppo_trainer`，将 `+estimator.*` 选项与训练参数分开处理。数组中保留训练配置的覆盖项，去掉训练入口专用的 `--config-path=config` 等启动选项。在当前环境执行 `python3 -m pip install -e .` 后，也可用 `verl-memory` 代替 `python3 -m memory_estimator`。

`actor_rollout_ref.model.path` 应指向本地模型目录。在 `actor_rollout_ref` 下，训练端读取 `model.hf_config_path` 和 `model.override_config`，推理端单独读取 `rollout.engine_kwargs.vllm` 中的 `hf_config_path` 和 `hf_overrides`。两端未指定路径时均使用 `model.path`。修改层数、专家数等结构参数时，两侧最终的配置需要一致。启用 `trust_remote_code` 且模型提供自定义 `AutoConfig` 时，verl 可能执行目录中的配置代码，请使用已审核的目录。

### 从 Python 调用

已有 Hydra `DictConfig` 时，可直接将它作为 `cfg` 传给 [estimate_from_config()](estimator.py)。若要在另一台机器上复算，先用训练入口的 `--cfg job --resolve` 导出配置，并确保目标机器可以读取配置中的模型路径。随附脚本提供了同样的导出方式。

```bash
SHOW_JOB=1 bash memory_estimator/examples/kimi_k3/estimate.sh full > job.yaml
```

下面用 PyYAML 将 `job.yaml` 读成字典。已有解析好的 `dict` 时可以跳过 YAML 读取步骤。单独的 Hugging Face `config.json` 只描述模型结构，缺少训练和推理参数。

```python
from pathlib import Path

import yaml

from memory_estimator import estimate_from_config

cfg = yaml.safe_load(Path("job.yaml").read_text(encoding="utf-8"))
report = estimate_from_config(cfg, hbm_gib=64, reserve_gib=4)
report.print_summary()
report.export_json("from_job.json")
```

### 运行随附示例

[示例脚本](examples/kimi_k3/estimate.sh) 已经准备好一组训练参数和[模型配置](examples/kimi_k3/config.json)。下面的命令按每卡 64 GiB、预留 4 GiB 估算，在终端打印摘要，并把明细写入 `report.json`。

```bash
bash memory_estimator/examples/kimi_k3/estimate.sh full +estimator.output=report.json
```

只提供配置就可以看到每卡的微批数、最低缓存需求和各阶段的已知用量。下面摘录了两行输出，单位为 GiB。

```text
Stage                Base   Remaining   Scenario   Peak operation
steady_sync        50.9877     9.0123    unknown   embedding
steady_generate    48.6556    11.3444    unknown   prefill/decode
```

第二轮权重同步时，已知开销约为 50.99 GiB，留给未计入项目的空间约为 9.01 GiB。生成阶段的缓存按满足目标并发和最长序列所需的最低块数计算。实际分配量和额外开销还未知，因此 `Scenario` 显示 `unknown`。如何补齐这些数据见[估算参数](#估算参数)。

### 估算参数

单卡预算等于 `hbm_gib - reserve_gib`。命令行使用 `+estimator.参数名=值`，Python 接口使用同名关键字参数。估算选项中只有 `hbm_gib` 必填。带 `_gib` 后缀的参数和 `extras` 中的数值均以 GiB 为单位。

| 参数 | 取值和用途 |
| --- | --- |
| `hbm_gib`、`reserve_gib` | 单卡物理容量和安全预留。预留默认为 0，与分配器统计的 reserved memory 含义不同 |
| `rank` | 指定要查看的全局 rank。默认在负载均匀的假设下用 rank 0 估算，未遍历所有卡 |
| `startup_free_gib` | 推理引擎启动时整卡的空闲量，用于检查能否满足引擎申请的预算 |
| `profile_extra_gib` | [显存探测](https://github.com/vllm-project/vllm-ascend/blob/cb629ea1925a280d57b41b48416a85097f6cdb6b/vllm_ascend/worker/worker.py#L599-L636)时除权重外的非 KV 开销。可用同次探测的 `non_kv_cache_memory - weights_memory` 换算。该值参与探测阶段和缓存规划 |
| `blocks` | 已知的实际缓存块总数，含空块。指定后仍需提供 `profile_extra_gib` 才能估算探测阶段 |
| `forward_workspace_gib`、`rollout_vision_gib` | 分别指定生成时前向工作区和每卡推理视觉权重。视觉权重默认按布局推导，无法推导时需要显式提供 |
| `extras` | 各阶段尚未计入的开销，如通信库占用、休眠后未释放的显存。命令行可传 [JSON 文件路径](examples/kimi_k3/assumptions.json)，Python 传阶段名到数值的字典 |
| `output` | 仅用于命令行，指定 JSON 报告路径。Python 使用 `report.export_json(path)` |

要估算整轮峰值，先根据第一次报告里的 `missing` 补齐输入。`extras` 的键与 `stages` 对应，只填写实际执行的阶段。确认某阶段没有额外开销时填 0。若已单列前向工作区，生成阶段的 `extras` 就要扣除这部分开销。

```bash
bash memory_estimator/examples/kimi_k3/estimate.sh full \
  +estimator.startup_free_gib=54 \
  +estimator.profile_extra_gib=3 \
  +estimator.extras=memory_estimator/examples/kimi_k3/assumptions.json \
  +estimator.output=scenario.json
```

这里的空闲量、探测开销和阶段额外开销都是**示例假设**。换用自己的训练配置时，应同步更换这些数值。

## 解读报告

先确认估算器读到的配置，再判断结果能否用于选卡或调整批量。终端显示摘要，JSON 报告保留每个阶段的组成。`stages` 中的用量和余量以 GiB 为单位，`breakdown_bytes` 等明细以字节为单位。

| 要回答的问题 | 报告字段 | 如何判断 |
| --- | --- | --- |
| 是否用了预期的配置？ | `mesh`、`rollout_parallel`、`load.micro` | 核对训推并行度，检查 Actor 更新、旧策略重算和参考模型（Ref）前向各自的微批数、token 上限和参数来源 |
| 哪些条件还未满足？ | `missing`、`failed_conditions` | 前者列出待补数据，后者列出未通过的检查。例如 `INIT_EP_HBM` 表示专家在二次分片前已超出物理容量，`CONCURRENCY_TARGET` 表示缓存容纳不了目标并发 |
| 缓存是否够用？ | `cache.minimum_blocks`、`cache.blocks`、`cache.budget_cap_blocks` | 依次表示最低需求、引擎规划或指定的块数、整卡预算允许的上限。已知时应检查规划值是否落在两者之间 |
| 哪一步超出预算？ | `over_budget_stages`、`stages.<阶段>` | 查看 `operation` 和 `breakdown_bytes`。若 `base` 已超过预算，即使其余开销未知，也能定位超限阶段 |
| 峰值是多少，还剩多少空间？ | `scenario_peak`、`scenario_event`、`scenario_margin` | 仅当 `missing` 和 `failed_conditions` 都为空时给出。余量为负时，绝对值就是预算缺口 |

对照上面的两份报告，`report.json` 只按最低需求计入 225 块缓存，已知用量最高的阶段（`max_base_event`）是第二轮权重同步。补齐假设后，`scenario.json` 中规划的缓存为 653 块，整轮峰值出现在第二轮生成（`scenario_event=steady_generate`），约 **57.89 GiB**，预算还剩 **2.11 GiB**。

调整配置时，建议每次只改一个参数，分别保存报告。若生成阶段超限，可以比较 `gpu_memory_utilization` 调整前后的 `cache.capacity` 和 `load.target_sequences`。若峰值已经转到权重同步，先看 `stages.steady_sync.operation`，再核对导出张量、接收副本和通信缓冲区的大小。完整对照见 [Kimi K3 算例](examples/kimi_k3/README.md)。

## 基础设计

训练和推理交替使用同一张卡。推理引擎休眠时可以释放权重和缓存，但训练端的参数仍然驻留。第一次更新创建的优化器状态还会进入下一轮。因此，估算器沿着两轮 GRPO 的执行顺序，逐个阶段统计同一时刻仍在卡上的数据。

```mermaid
flowchart TD
    A["verl 训练配置"] --> C["校验角色、并行度与单卡负载"]
    B["本地模型配置"] --> D["推导模块与张量形状"]
    C --> E["FSDP Turbo 训练"]
    C --> F["vLLM-Ascend 推理"]
    D --> E
    D --> F
    E --> G["按执行顺序统计单卡显存"]
    F --> G
    H["权重同步、卸载与休眠"] --> G
    G --> I["阶段明细、峰值、余量与缺失项"]
```

### 复用框架的配置和计算接口

命令行和 Python 接口共用 `estimate_from_config()`。传入 `DictConfig` 时，适配层调用 verl 的角色判断、`validate_config()` 和 `omega_conf_to_dataclass()`，再按 Worker 使用的配置还原各阶段的负载。例如，Actor 从 Turbo 的 `memory.recompute_plan` 判断哪些层需要重算。生成长度由 `rollout.prompt_length` 和 `rollout.response_length` 决定，`max_model_len` 用来检查引擎能否容纳最长序列。传入已经解析的字典时，估算器使用当前支持范围内的离线公式。

| 计算过程 | 框架提供的能力 | 如何核对来源 |
| --- | --- | --- |
| 微批划分 | verl 的 `prepare_micro_batches()` 分别处理 Actor 更新、旧策略重算和 Ref 前向 | `load.batch_source` |
| 参数与优化器状态 | FSDP Turbo 的模块选择和专家分片回调、PyTorch DTensor 的分片尺寸、verl 的 `build_optimizer()` | `sources.turbo`、`sources.shards`、`sources.optimizer` |
| 专家权重同步 | 训推 EP 不同时，使用[K3 补丁中的重分片计划](https://github.com/verl-project/verl-ascend-recipe/blob/80eb4f0c31ebb79c87d2cccf9fa71f723a5d8673/Kimi-K3/patch/verl.patch#L2701-L2751) `_reshard_plan()` 获取各轮的收发量 | `transfer_source` |
| 推理缓存 | vLLM 的 [KDA 状态尺寸](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/model_executor/layers/mamba/mamba_utils.py#L298-L321)、[缓存分组](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/core/kv_cache_utils.py#L2252-L2278)和[块数规划](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/core/kv_cache_utils.py#L1648-L1664)，vLLM-Ascend 的 MLA 内核对齐要求和路由回放打包宽度 | `cache.planner_source` |

当环境中未安装 FSDP Turbo 或 vLLM 时，相应计算可回退到离线公式，报告中标为 `snapshot`。`cache.basis` 另行记录块数的取值依据，优先级依次为 `blocks`、`num_gpu_blocks_override`、`kv_cache_memory_bytes` 和探测预算。缺少这些依据时，只用最低缓存需求计算阶段小计。

### 从阶段用量得到整轮峰值

训练侧分别计算参数分片、梯度、优化器状态、激活和通信临时空间，区分首个微批与后续梯度累积。推理侧计算本地权重、共享缓存池和路由回放缓冲区。权重同步时要同时考虑发送端导出的张量、接收端副本和通信缓冲区。同一块物理存储只计一次。

`init`、`profile` 和按配置启用的 `capture` 对应启动过程。`first_` 和 `steady_` 分别表示第一轮和第二轮。每一轮依次模拟权重同步、缓存恢复、生成、休眠、旧策略和 Ref 前向、优势计算及 Actor 更新，跳过未启用的步骤。

对于每个阶段，`base` 是已知用量，`remaining_for_unlisted` 等于预算减去 `base`。补齐缓存分配、探测结果等必要输入后，将该阶段的额外开销 `offset` 加到 `base` 上，得到 `scenario`。整轮峰值取所有执行阶段中最大的 `scenario`，包括启动阶段。

## 目录结构

| 目录或文件 | 职责 |
| --- | --- |
| [命令行入口](__main__.py) · [Python 接口](estimator.py) | 解析命令行选项，提供统一的 Python 入口 |
| [adapters/](adapters/) | 解析 verl 配置，检查 FSDP Turbo 和 vLLM-Ascend 的版本相关行为 |
| [models/](models/) · [core/](core/) | 根据模型类型推导张量形状，计算分片、存储大小与生命周期 |
| [training/](training/) · [rollout/](rollout/) | 分别计算训练状态与前后向开销、推理权重与缓存布局 |
| [rl/](rl/) | 组织微批、权重同步及两轮 GRPO 事件 |
| [utils/](utils/) | 汇总阶段明细、检查预算并导出报告 |
| [examples/](examples/) · [tests/](tests/) | 提供可复现的算例、CPU 单元测试和框架对照测试 |

## 适用范围与验证

| 项目 | 当前支持范围 |
| --- | --- |
| 负载 | Kimi K3，单轮对话、等长文本、均匀路由。按输入和回答长度上限估算，计入仍驻留的视觉权重 |
| 训练 | FSDP Turbo、BF16、AdamW、整层重算，训练 TP=1、CP=1。总卡数 = FSDP = EP × eFSDP，EP 大于 1 |
| 推理 | vLLM-Ascend，TP=16、PP=1、EP=TP × DP，启用休眠和缓存释放，关闭前缀缓存，`mamba_cache_mode=none` |
| 调度 | 同步同卡 GRPO，IPC 权重同步，训推 EP 中较大者须为较小者的整数倍 |

当前入口尚未覆盖其他模型、变长或多模态输入、异步分池、独立 Critic 和神经奖励模型。NPU 自动采样与配置搜索也未接入。设计背景和后续计划见 [RFC #260](https://github.com/verl-project/verl-ascend-recipe/issues/260)。

框架对照使用的版本为 verl `3c6d9b43`、FSDP Turbo `1fa40ad3`、vLLM `ced6857a` 和 vLLM-Ascend `cb629ea1`。

```bash
# 在 CPU 上运行单元测试
python3 -m unittest discover -s memory_estimator/tests -q

# 在配方环境中增加框架对照测试
TEST_K3_VERL=1 python3 -m unittest discover -s memory_estimator/tests -q
```

未安装 vLLM 时，缓存规划器的对照测试会跳过。与真机结果对比时，应使用相同的 rank、阶段和统计口径，分别核对缓存块数、常驻数据和临时开销。
