# 如何估算 Kimi K3 训推同卡时的峰值显存

假设我们用 56 台昇腾 A3 服务器训练 Kimi K3，每台使用 16 张逻辑 NPU，共 896 张卡。每张卡有 64 GiB 显存，留出 4 GiB 应对运行时的波动，剩下的 **60 GiB** 能否完成一轮 GRPO 训练？

我们先看生成回答的过程。推理引擎在第一轮和第二轮使用相同的模型权重布局，也为相同数量的请求分配了缓存。两轮生成时，整张卡的显存占用会一样吗？

要回答这个问题，我们需要知道第一次更新结束后，训练引擎在卡上留下了哪些数据。下面用同一组 verl 训练参数，在 CPU 上模拟两轮同步 GRPO，沿着权重同步、生成回答和更新参数的顺序，计算每张卡在各个阶段的显存用量。

## 一、复算 896 卡示例

在 [Kimi K3 训练环境](https://github.com/verl-project/verl-ascend-recipe/blob/80eb4f0c31ebb79c87d2cccf9fa71f723a5d8673/Kimi-K3/README.md#L73-L91)中，从仓库根目录运行以下命令。脚本使用随附的 [模型配置](examples/kimi_k3/config.json)，只读取模型结构和训练参数，无须加载权重、启动 Ray 或连接 NPU。已有解析好的配置字典时，也可以直接使用 [Python 接口](#从-python-调用)。

```bash
bash memory_estimator/examples/kimi_k3/estimate.sh full \
  +estimator.startup_free_gib=54 \
  +estimator.profile_extra_gib=3 \
  +estimator.extras=memory_estimator/examples/kimi_k3/assumptions.json \
  +estimator.output=full.json
```

我们假设推理引擎启动时，卡上还有 54 GiB 空闲显存。引擎探测可用显存时，除权重和缓存以外的开销按 3 GiB 计算。各阶段尚未单独计算的开销列在 [assumptions.json](examples/kimi_k3/assumptions.json) 中。**这些数值用于演示估算方法，尚未在 896 张卡上实测。**

打开 `full.json`，先看 `scenario_event`。它的值为 `steady_generate`，表示峰值出现在第二轮生成回答时。此时 0 号卡的显存用量 `scenario_peak` 约为 **57.75 GiB**，距离 60 GiB 的预算还剩 **2.25 GiB**，即 `scenario_margin`。

要了解这个结果是怎样算出来的，我们先把整批问题分到各张卡上。

## 二、每张卡要处理多少条轨迹？

每轮采样时，我们给模型 896 个问题，每题生成 4 个回答。一个问题和它的一条回答组成一条轨迹，因此这一轮共有 $896 \times 4 = 3{,}584$ 条轨迹。每个问题有 1,024 个 token，每条回答按最长的 512 个 token 计算。

训练和推理虽然共用这 896 张卡，却采用了不同的并行方式。

| 阶段 | 设备如何分组 | 每组承担的工作 |
| --- | --- | --- |
| 生成回答 | 两个推理实例，每个实例用 448 张卡。张量并行度（TP）为 16，数据并行度（DP）为 28，专家并行度（EP）为 448 | 两个实例共 56 个请求组，每组分到 64 条请求，最多同时处理 32 条 |
| 更新参数 | 896 张卡共同训练一份模型。普通参数的分片数（FSDP）为 896，EP 为 896，单个专家的分片数（eFSDP）为 1 | 一次更新用完整批轨迹，每张卡分到 4 条 |

*表 1　同一批轨迹在推理和训练时的分配方式。请求组的数量和每组收到的请求数分别见 `load.request_groups` 和 `load.offered`。*

分到一张训练卡上的 4 条轨迹，是否会一起做前向和反向传播？本例中，每条轨迹长 1,536 个 token，Actor 每个微批最多处理 1,536 个 token。因此，训练引擎每次只处理一条轨迹，累积 4 次梯度后再更新一次参数。

旧策略和参考模型（Ref）也要分别做前向传播，计算生成这些回答的对数概率。Actor 更新、旧策略重算和 Ref 前向可以采用不同的微批大小。`load.micro` 中的 `actor`、`old` 和 `ref` 分别列出了各自采用的配置项、微批数和单个微批的最大 token 数。

## 三、为什么第二轮生成比第一轮多用 11.57 GiB？

第一次生成回答时，训练引擎已经在每张卡上保存了 Actor 的参数分片。对 0 号卡来说，这部分权重占用 5.79 GiB。在本例中，AdamW 到第一次更新参数时才创建一阶矩和二阶矩。它们和参数一样按 BF16 保存，合计占用 11.57 GiB，没有额外的主权重副本。

参数更新完成后，梯度可以释放，一阶矩和二阶矩却要留到下一次更新。因此，第二轮生成开始时，训练端仍有约 $5.79 + 11.57 = 17.36$ GiB 的数据留在卡上。

| 观察时刻 | 同时占用显存的主要数据 | 已知用量（GiB） | 另计开销（GiB） | 整卡用量（GiB） |
| --- | --- | ---: | ---: | ---: |
| 第一轮生成回答 | Actor 参数、推理权重和缓存池 | 41.18 | 5 | 46.18 |
| 第一次更新参数 | Actor 参数、梯度和两份优化器状态 | 23.14 | 6 | 29.14 |
| 同步更新后的权重 | 训练端常驻数据、推理权重和传输缓冲区 | 47.77 | 4 | 51.77 |
| 恢复缓存池 | 训练端常驻数据、推理权重和缓存池 | 52.75 | 3 | 55.75 |
| 第二轮生成回答 | 同上 | 52.75 | 5 | **57.75** |
| 推理引擎开始休眠 | 缓存池尚未释放，三部分数据都在卡上 | 52.75 | 4 | 56.75 |
| 休眠完成 | 训练端常驻数据 | 17.36 | 3 | 20.36 |
| 第二轮反向传播 | 训练端常驻数据、梯度、激活和临时缓冲区等 | 47.00 | 6 | 53.00 |

*表 2　0 号卡在两轮迭代中几个时刻的显存用量。每行对应 `stages` 中的一项。已知用量为 `base`，另计开销为 `offset`，两者之和为 `scenario`。第一轮各项以 `first_` 开头，首次更新后以 `steady_` 开头。*

以第二轮生成为例，`stages.steady_generate.breakdown_bytes` 给出了各项数据的字节数。换算成 GiB，再加上示例为生成阶段预留的前向计算和其他开销，可以得到

$$
\underbrace{5.7854 + 11.5709}_{\text{训练端常驻}}
+ \underbrace{27.9770 + 7.4158}_{\text{推理权重和缓存池}}
+ \underbrace{5}_{\text{其他开销}}
\approx 57.75\ \mathrm{GiB}.
$$

如果只观察第一轮生成，就会漏掉两份优化器状态。反过来，如果把权重同步期间的传输缓冲区也加到生成阶段，又会高估显存。按照本例的执行顺序，训练引擎先导出权重，等推理引擎写入新权重、释放传输缓冲区后，再恢复缓存池。[权重同步的源码对照](../VERL_SOURCE_MAPPING.md)解释了为什么本例导出词嵌入时比交换专家权重时需要更多临时显存。

训练过程中也有类似的情况。处理第一个微批时，卡上还没有上一微批留下的梯度。处理后续微批时，这部分梯度要和当前微批的计算结果同时保留。要查找训练峰值出现在哪一层，可以分别查看 `micro_peaks.first` 和 `micro_peaks.accumulating`。其中的分项还要与该时刻的常驻数据合在一起计算，整卡结果见 `stages`。

## 四、减少推理缓存，整轮峰值能降低多少？

本例中，第二轮生成比反向传播多用约 4.75 GiB。如果减少推理缓存，能否把这部分显存省下来？先看终端输出中的三个块数。

```text
Cache blocks: minimum 225, planned 750 (profile_budget), budget cap 977
```

Kimi K3 的 93 个文本层中，24 层使用多头潜在注意力（MLA），69 层使用 Kimi Delta Attention（KDA）。在本例的缓存布局中，两类层共用底层存储，计算显存时每个物理块只计一次。每层 MLA 为一个 token 保存 512 个压缩分量和 64 个位置编码分量，每个分量占 2 字节。一个块可以保存 384 个 token，24 层合计占用 $24 \times 384 \times (512 + 64) \times 2 = 10{,}616{,}832$ 字节，即 10.125 MiB。

**要同时生成 32 条回答，至少需要多少块？** 一条 1,536 个 token 的轨迹需要 4 个块来保存 MLA 缓存。69 层 KDA 每 24 层分为一组，共 3 组，每组的状态还要占用一个块。因此，一条轨迹共需 7 个块。32 条轨迹需要 224 个块，另留一个空块。还要检查能否单独处理一条达到 `max_model_len` 上限的请求。本例的上限是 17,920 个 token，单条请求需要 50 个块，少于前面的 224 个块，因此最低需求为 **225 块**。

**引擎会分配多少块？** 本例将 `gpu_memory_utilization` 设为 0.60，推理引擎可用的预算为 $64 \times 0.60 = 38.4$ GiB。扣除约 27.977 GiB 的推理权重和探测时的 3 GiB 开销，余下空间可以容纳 **750 块**，共约 7.42 GiB。

**整张卡最多能留给缓存多少空间？** 在所有需要缓存的阶段中，第二轮生成时留给缓存的空间最少。用 60 GiB 减去 17.36 GiB 的训练常驻数据、27.98 GiB 的推理权重和 5 GiB 的其他开销，按未取整的字节数计算，最多可以放下 **977 块**。这个上限还要和推理引擎自己的预算一起看。

现在只把 `gpu_memory_utilization` 从 0.60 调到 0.52，其余条件保持不变。

```bash
bash memory_estimator/examples/kimi_k3/estimate.sh full \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.52 \
  +estimator.startup_free_gib=54 \
  +estimator.profile_extra_gib=3 \
  +estimator.extras=memory_estimator/examples/kimi_k3/assumptions.json \
  +estimator.output=reduced.json
```

| 推理显存利用率 | 引擎规划的块数 | 第二轮生成（GiB） | 第二轮反向传播（GiB） | 整轮峰值（GiB） |
| ---: | ---: | ---: | ---: | ---: |
| 0.60 | 750 | **57.75** | 53.00 | 57.75 |
| 0.52 | 232 | 52.63 | **53.00** | 53.00 |

*表 3　调整缓存容量前后的单卡显存用量。两次估算都按每组 32 条并发请求计算。*

生成阶段少用了约 5.12 GiB，整轮峰值只下降了约 4.75 GiB。原因是推理引擎在反向传播前已经释放了缓存。此时，**决定整轮峰值的阶段已经从生成转到反向传播**。继续缩小缓存池不会降低本例的训练峰值，反而可能使缓存不足以支持 32 条并发请求。

## 五、如何复用已有的训练配置

同一个参数有时会在启动脚本中出现多次。以 [K3 的四机脚本](https://github.com/verl-project/verl-ascend-recipe/blob/80eb4f0c31ebb79c87d2cccf9fa71f723a5d8673/Kimi-K3/examples/ray_start_4nodes_a3.sh) 为例，Actor 的微批上限会在脚本末尾重新设置。如果只看第一次赋值，换算出来的微批数就可能和训练时不同。

我们可以让估算器和训练入口读取同一组参数，再对照两边的结果。下面的两条命令都使用 [estimate.sh](examples/kimi_k3/estimate.sh) 中的四机配置。第一条只让 `verl.trainer.main_ppo` 解析参数，第二条把同样的参数交给估算器。

```bash
SHOW_JOB=1 bash memory_estimator/examples/kimi_k3/estimate.sh four > job.yaml
bash memory_estimator/examples/kimi_k3/estimate.sh four +estimator.output=four.json
```

这次每轮处理 16 个问题，每题生成 4 个回答，恰好是 64 条轨迹。对照 `job.yaml` 和 `four.json`，可以从三处检查换算结果。

| 要核对的内容 | 训练脚本生效的配置 | 估算结果 |
| --- | --- | --- |
| 训练并行方式 | 4 台服务器，每台 16 张卡，EP 为 16，eFSDP 为 4 | `mesh.fsdp` 为 64，等于 $16 \times 4$ |
| 推理实例数 | TP 为 16，DP 为 1，EP 为 16，流水线并行度（PP）为 1 | `load.replicas` 为 4，每个实例分到 16 条请求 |
| 微批划分 | 输入与回答分别长 1,024 和 2,048 个 token，三个阶段的单卡上限均为 3,072 个 token | `load.micro` 中每个阶段都只有一个微批，每卡处理一条轨迹 |

**四机示例用于核对配置。** 如果使用随附的 93 层、896 个专家的模型，单是 Actor 的参数分片就需要约 80.91 GiB，已经超过每卡 64 GiB 的容量。要估算裁剪后的模型，可以将环境变量 `MODEL_PATH` 指向含有相应 `config.json` 的本地目录。也可以先把文本层数改为 12，保留 16 个专家，每个 token 选择 8 个专家，观察各项开销的变化。

```bash
bash memory_estimator/examples/kimi_k3/estimate.sh four \
  '+actor_rollout_ref.model.override_config.model_config.text_config={num_hidden_layers:12,num_experts:16,num_experts_per_token:8}'
```

### 从训练脚本调用

如果训练脚本已经把参数保存在 Bash 数组 `PPO_OVERRIDES` 中，在数组组装完成后、启动集群前执行下面的命令即可。估算器使用 `pkg://verl.trainer.config` 下的 `ppo_trainer`，应去掉原训练入口使用的 `--config-path=config`。

```bash
python3 -m memory_estimator "${PPO_OVERRIDES[@]}" \
  +estimator.hbm_gib=64 +estimator.reserve_gib=4
```

出现 `+estimator.*` 参数时，入口使用 Hydra 解析配置。直接传入训练用的 JSON 文件时，仍沿用[独立训练估算](../README.md#三单独估算训练显存)的命令。若仓库以 `verl_ascend_recipe` 为包名放在 Python 搜索路径中，也可以用 `python3 -m verl_ascend_recipe.memory_estimator` 调用。

### 从 Python 调用

下面用 PyYAML 读取前面导出的 `job.yaml`。如果配置已经保存在 Python 字典中，可以直接传给 `estimate_from_config()`，无须安装 PyYAML。

```python
from pathlib import Path

import yaml

from memory_estimator import estimate_from_config

cfg = yaml.safe_load(Path("job.yaml").read_text(encoding="utf-8"))
report = estimate_from_config(cfg, hbm_gib=64, reserve_gib=4)
report.print_summary()
report.export_json("from_job.json")
```

字典入口只检查估算需要的字段。传入 Hydra 的 `DictConfig` 时，估算器会复制一份配置，调用 verl 的角色判断、`validate_config()` 和推理配置转换接口。两种方式都优先从 `actor_rollout_ref.model.hf_config_path` 读取模型配置，未指定时使用 `actor_rollout_ref.model.path`，再应用 `override_config.model_config` 中的修改。若模型提供自定义 `AutoConfig` 且启用了 `trust_remote_code`，verl 可能执行目录中的配置代码，请使用已审核的本地模型目录。

## 六、哪些数据还需要在设备上测量？

运行四机示例时，报告中有些位置显示 `unknown`。以生成回答为例，我们知道给定并发数至少需要多少块缓存，却还不知道引擎启动时有多少空闲显存、实际分配了多少块，以及生成过程中临时使用了多少空间。

这时仍然可以利用报告判断配置是否合理。`Remaining` 等于单卡容量减去安全预留，再减去已知用量。它表示还能留给尚未计算的项目多少空间。以表 2 的第二轮生成为例，这一列为 $60 - 52.75 = 7.25$ GiB。计入示例中的 5 GiB 以后，预算才剩下 2.25 GiB。若已知用量就超过了预算，如四机示例的 Actor 参数，则需要先调整配置。

| 需要提供的数据 | 如何取值 |
| --- | --- |
| `hbm_gib`、`reserve_gib` | 单卡总容量和安全预留，单位为 GiB。后者默认为 0，和分配器报告的 reserved memory 含义不同 |
| `startup_free_gib` | 推理引擎启动时整张卡的空闲量，用来检查能否满足引擎申请的显存预算 |
| `profile_extra_gib` | 探测时除权重外的非 KV 开销。它参与缓存规划和探测阶段的估算，不自动计入生成阶段 |
| `blocks` | 已生效的缓存块总数，含空块。估算器优先使用此值，其次依次读取 vLLM 的 `num_gpu_blocks_override` 和 `kv_cache_memory_bytes`，最后才按探测结果推算。缺少规划依据时只用最低块数计算已知用量 |
| `forward_workspace_gib` | 生成时前向计算的临时空间。若已单列此项，应从两轮生成的 `extras` 中扣除相同部分 |
| `rollout_vision_gib` | 单卡上的推理视觉权重。默认在 `mm_encoder_tp_mode=data` 时计入完整副本，其余情况只计文本主干。训练端始终计入配置中保留的视觉权重分片 |
| `extras` | 各阶段还需计入的显存，如引擎休眠后留在卡上的数据、通信库和分配器的额外占用。命令行可传 JSON 路径，Python 接口传字典。只填写实际执行的阶段，确认没有额外开销时填 0 |
| `rank` | 指定要分析的卡。默认在负载均匀、专家切分和收发量对称的假设下取 0 号卡。普通参数沿首维切分时，首卡分到的有效元素最多或与其他卡相同 |

旧策略和 Ref 只做前向传播。这里取聚合词嵌入权重的时刻来计算已知用量，Ref 的分片按配方在不用时卸载。两次前向传播中没有单列的激活和算子工作空间，需要在各自的 `extras` 中补入。Ref 前向还要计入当时载入的参考模型参数分片。

启用路由回放时，`cache.r3_transit_bytes` 给出传输数据量，训练阶段只统计当时留在设备上的回放数据。

查阅 JSON 时，可以先看 `missing` 和 `failed_conditions`。前者列出尚缺的数据，后者指出启动空闲量、最长序列或并发目标等检查中哪一项未通过。两者都为空时，报告才给出整轮峰值及余量。`over_budget_stages` 另行列出超出预算的阶段。输入齐全时，负的 `scenario_margin` 表示预算不足，绝对值就是还差的显存量。

## 附录一 适用范围与版本

本例采用同步 GRPO，训练和推理轮流使用同一组设备，通过进程间通信（IPC）同步权重。训练使用 FSDP Turbo 和整层重算，张量并行度与上下文并行度均为 1（TP=1，CP=1），推理使用 vLLM-Ascend、TP=16 和 PP=1。两侧专家组按嵌套方式切分。缓存采用 `mamba_cache_mode=none`，关闭前缀复用。同步专家权重时，布局相同可直接导出，经过 eFSDP 切分的矩阵需要还原，跨 EP 交换时每轮分别为发送和接收安排最多 64 MiB 的空间。

估算以 BF16、等长文本和均匀路由为前提。实际图像输入、路由倾斜、独立的 Critic、同卡神经奖励模型、异步分池和检查点保存与恢复均未纳入这个算例。其他训练流程可参阅[通用估算器](../README.md)。

Python 3.10 及以上版本可以直接处理已解析的字典。运行示例脚本或传入 `DictConfig` 时，需要使用[配方指定的补丁](https://github.com/verl-project/verl-ascend-recipe/tree/80eb4f0c31ebb79c87d2cccf9fa71f723a5d8673/Kimi-K3/patch)。本文采用的版本如下。

| 组件 | 版本 | 补丁 |
| --- | --- | --- |
| verl | [3c6d9b43](REQUIRED_VERL.txt) | `verl.patch` |
| FSDP Turbo | `1fa40ad3` | `fsdpturbo.patch` |
| vLLM | `ced6857a` | 无 |
| vLLM-Ascend | `cb629ea1` | `vllm-ascend.patch` |

```bash
python3 -m unittest discover -s memory_estimator/tests -q
# 在 K3 环境中一并对照训练入口和估算器的输出
TEST_K3_VERL=1 python3 -m unittest discover -s memory_estimator/tests -q
```

## 附录二 代码结构

从[命令行入口](__main__.py)到 [estimate_from_config()](estimator.py)，可以沿着下面的顺序查找报告中每个数值的计算过程。

| 要核对的内容 | 相应代码 |
| --- | --- |
| 训练参数、角色和微批的换算 | [verl 配置](adapters/verl_config.py)、[FSDP Turbo 配置](adapters/fsdp_turbo.py)、[vLLM-Ascend 配置](adapters/vllm_ascend.py) |
| 张量怎样切分，同一块存储如何计数 | [张量布局](core/tensor.py)、[并行分组](core/parallel/)、[存储对齐](core/memory.py)、[存储生命周期](core/timeline.py) |
| 参数形状和模块分组 | [模型注册](models/registry.py)、[Kimi K3](models/kimi_k3.py) |
| 训练状态、前向和反向传播 | [FSDP Turbo 训练](training/fsdp_turbo.py) |
| 推理权重和物理缓存块 | [推理权重](rollout/vllm_ascend.py)、[缓存规划](rollout/kv_cache.py) |
| 两轮执行顺序与专家权重的传输 | [GRPO](rl/grpo.py)、[权重同步](rl/weight_sync.py) |
| 分阶段报告和算例 | [报告生成](utils/report.py)、[示例配置](examples/kimi_k3/)、[回归测试](tests/test_kimi_k3.py) |
