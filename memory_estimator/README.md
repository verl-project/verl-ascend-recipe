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

打开 `full.json`，先看 `scenario_event`。它的值为 `steady_generate`，表示峰值出现在第二轮生成回答时。此时 0 号卡的显存用量 `scenario_peak` 约为 **57.89 GiB**，距离 60 GiB 的预算还剩 **2.11 GiB**，即 `scenario_margin`。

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

如果把 Actor 的上限从 1,536 提到 2,500 个 token，能否将 4 条轨迹分成 3 个微批？总长度为 6,144 个 token，除以 2,500 后向上取整，得到的确实是 3。但任意两条轨迹都需要 3,072 个 token，超过了单个微批的预算。因此仍需分成 4 批。只有将上限提高到 3,072 个 token，才可以每批处理 2 条。

命令行和 Hydra `DictConfig` 入口调用 [verl 的 prepare_micro_batches()](https://github.com/verl-project/verl/blob/3c6d9b43b67c74ec343d77874cd8fa6e841523da/verl/workers/engine/utils.py#L92-L130)。估算器在 CPU 上用掩码表示轨迹长度，由 verl 按静态或动态微批配置分组。本例中各个 rank 的样本数与长度相同，单卡即可还原分组，无须跨卡通信。`sequences_per_batch` 按执行顺序列出每批的轨迹数。

**卡数相同，初始化时的显存需求也相同吗？** 每个路由专家的 3 个 BF16 矩阵占 $3 \times 3{,}584 \times 3{,}072 \times 2$ 字节，即 63 MiB。K3 有 92 层包含路由专家。按照 [K3 补丁](https://github.com/verl-project/verl-ascend-recipe/blob/80eb4f0c31ebb79c87d2cccf9fa71f723a5d8673/Kimi-K3/patch/fsdpturbo.patch#L605-L626)，FSDP Turbo 先为所有层分配 EP 切分后的专家权重，再执行 eFSDP。假如将 EP 从 896 降到 56，同时把 eFSDP 从 1 提到 16，切分前每张卡就要容纳每层的 16 个专家。

$$
92 \times 16 \times 63\ \mathrm{MiB} = 90.5625\ \mathrm{GiB}.
$$

虽然最终每卡仍只保留约 5.66 GiB 路由专家权重，但初始化时已经超过 64 GiB。`state_bytes.ep_parameter` 和 `state_bytes.routed_parameter` 分别给出这两个时刻的专家权重。`stages.init` 取 EP 分配与 Actor 最终常驻参数两者中较大的一项。若仅前者就超过物理容量，报告会列出 `INIT_EP_HBM`。

## 三、为什么第二轮生成比第一轮多用 11.57 GiB？

第一次生成回答时，训练引擎已经在 0 号卡上保存了约 5.79 GiB 的 Actor 参数。AdamW 在第一次更新时为有梯度的参数创建一阶矩和二阶矩。这个纯文本算例中，视觉模块保留权重，不参与梯度更新。两个矩都以 BF16 保存，合计约 11.57 GiB，没有额外的主权重副本。

更新结束后，梯度可以释放，优化器状态仍要留到下一次更新。推理端还会保留一块路由回放（R3）缓冲区，本例中为 69.75 MiB。即使推理引擎已经释放权重和 KV 缓存，第二轮休眠后卡上仍有约 $5.7854 + 11.5680 + 0.0681 = 17.4215$ GiB 的已知开销。

| 观察时刻 | 同时占用显存的主要数据 | 已知用量（GiB） | 另计开销（GiB） | 整卡用量（GiB） |
| --- | --- | ---: | ---: | ---: |
| 第一轮生成回答 | Actor 参数、推理权重、缓存池、R3 缓冲区和快照 | 41.32 | 5 | 46.32 |
| 第一次更新参数 | Actor 参数、梯度、两份优化器状态和 R3 缓冲区 | 23.21 | 6 | 29.21 |
| 同步更新后的权重 | 常驻数据、推理权重、导出张量、接收副本和通信缓冲区 | 50.99 | 4 | 54.99 |
| 恢复缓存池 | 常驻数据、推理权重和缓存池 | 52.82 | 3 | 55.82 |
| 第二轮生成回答 | 上一行各项和当前步的 R3 快照 | 52.89 | 5 | **57.89** |
| 推理引擎开始休眠 | 缓存池尚未释放 | 52.82 | 4 | 56.82 |
| 休眠完成 | Actor 参数、优化器状态和 R3 缓冲区 | 17.42 | 3 | 20.42 |
| 第二轮反向传播 | 常驻数据、梯度、激活和临时缓冲区等 | 33.34 | 6 | 39.34 |

*表 2　两轮迭代中 0 号卡的显存用量。`base` 是已知用量，`offset` 是另计开销，两者之和为 `scenario`。第一轮各项以 `first_` 开头，第二轮以 `steady_` 开头。*

查看 `stages.steady_generate.breakdown_bytes`，将每项换算成 GiB，便可复算表中的峰值。

$$
\underbrace{5.7854 + 11.5680}_{\text{训练端常驻}}
+ \underbrace{28.9412 + 6.4567}_{\text{推理权重和缓存池}}
+ \underbrace{0.0681 + 0.0681}_{\text{R3 缓冲区和快照}}
+ \underbrace{5}_{\text{其他开销}}
\approx 57.89\ \mathrm{GiB}.
$$

**梯度累积为什么没有让显存随微批数成倍增加？** 第一个微批归约后，分片梯度保存在 `.grad`。在本例逐微批同步的路径上，[原生 FSDP2](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py#L616-L642) 将后续归约结果原地加到已有梯度中。估算器分别记录上一微批的梯度和当前组归约所需的临时空间。可以在 `micro_peaks.first` 和 `micro_peaks.accumulating` 中查到峰值发生在哪个模块。若一轮采样后执行多次更新，第一次更新创建的 AdamW 状态也会计入同一轮后续的前向和反向传播。

## 四、减少推理缓存，整轮峰值能降低多少？

先看终端输出中的三个块数。

```text
Cache blocks: minimum 225, planned 653 (profile_budget), budget cap 866
```

Kimi K3 的 93 个文本层中，24 层使用多头潜在注意力（MLA），69 层使用 Kimi Delta Attention（KDA）。在本例的缓存布局中，两类层共用底层存储，计算显存时每个物理块只计一次。每层 MLA 为一个 token 保存 512 个压缩分量和 64 个位置编码分量，每个分量占 2 字节。一个块可以保存 384 个 token，24 层合计占用 $24 \times 384 \times (512 + 64) \times 2 = 10{,}616{,}832$ 字节，即 10.125 MiB。

**要同时生成 32 条回答，至少需要多少块？** 一条 1,536 个 token 的轨迹需要 4 个块来保存 MLA 缓存。69 层 KDA 每 24 层分为一组，共 3 组，每组的状态还要占用一个块。因此，一条轨迹共需 7 个块。32 条轨迹需要 224 个块，另留一个空块。还要检查能否单独处理一条达到 `max_model_len` 上限的请求。本例的上限是 17,920 个 token，单条请求需要 50 个块，少于前面的 224 个块，因此最低需求为 **225 块**。

**引擎会分配多少块？** 即使整批输入只有文本，推理引擎仍会加载视觉权重。K3 的视觉编码器有 12 个注意力头，无法均分到 TP16，[vLLM 会自动使用数据并行](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/model_executor/models/vision.py#L144-L161)。每张卡因此保留约 0.929 GiB 的视觉权重。此外，[Ascend 的 MLA 解码路径](https://github.com/vllm-project/vllm-ascend/blob/cb629ea1925a280d57b41b48416a85097f6cdb6b/vllm_ascend/attention/mla_v1.py#L1291-L1314) 还会保存两组连续布局的投影矩阵，24 层共占 36 MiB。算上这些权重，本例每卡的推理权重约为 28.9412 GiB。引擎预算为 $64 \times 0.60 = 38.4$ GiB，扣除权重和 3 GiB 的探测开销后，可容纳 **653 块**，共约 6.46 GiB。

**整张卡最多能留给缓存多少空间？** 本例中，第二轮生成时可用于缓存的空间最少。用 60 GiB 减去 17.42 GiB 的常驻数据、28.94 GiB 的推理权重、约 0.068 GiB 的 R3 快照和 5 GiB 的其他开销，按未取整的字节数计算，最多可以放下 **866 块**。实际还要受到引擎预算的限制。

现在只把 `gpu_memory_utilization` 从 0.60 调到 0.54，其余条件保持不变。

```bash
bash memory_estimator/examples/kimi_k3/estimate.sh full \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.54 \
  +estimator.startup_free_gib=54 \
  +estimator.profile_extra_gib=3 \
  +estimator.extras=memory_estimator/examples/kimi_k3/assumptions.json \
  +estimator.output=reduced.json
```

| 利用率 | 规划块数 | 可同时容纳的完整轨迹 | 第二轮生成（GiB） | 第二轮同步（GiB） | 整轮峰值（GiB） |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.60 | 653 | 32 | **57.89** | 54.99 | 57.89 |
| 0.54 | 264 | 32 | 54.04 | **54.99** | 54.99 |
| 0.52 | 135 | 19 | — | — | 并发目标未满足 |

*表 3　估算时固定每组 32 条并发请求，按 1,536 个 token 的完整轨迹计算容量。*

将利用率降至 0.54 后，生成阶段少用了约 3.85 GiB，整轮峰值只下降了约 2.90 GiB。此时峰值出现在[权重同步](#附录三-权重同步时的临时显存)期间。那时缓存池还没有恢复，继续减小缓存无法再降低同步开销。

若把上面命令中的 0.54 换成 0.52，扣除空块后只剩 134 块，最多容纳 $\lfloor 134 / 7 \rfloor = 19$ 条完整轨迹。估算器会返回 `CONCURRENCY_TARGET` 和 `AUTO_BUDGET`，`scenario_peak` 为 `null`。这个检查只回答缓存能否同时容纳 32 条完整轨迹，实际调度还可能发生排队和抢占。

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

**四机示例用于核对配置。** 随附的完整模型有 93 层、896 个专家。用 64 张卡时，EP 完成后的路由专家权重约为 316.97 GiB，即使完成 eFSDP 切分，Actor 参数仍约为 80.91 GiB，两者都超过每卡 64 GiB。

如果手头有裁剪后的模型，可以将 `MODEL_PATH` 指向实际目录。若只是想比较模型结构，也可以像下面这样，把训练和推理都设为 12 层、16 个专家、每个 token 选择 8 个专家。

```bash
bash memory_estimator/examples/kimi_k3/estimate.sh four \
  '+actor_rollout_ref.model.override_config.model_config.text_config={num_hidden_layers:12,num_experts:16,num_experts_per_token:8}' \
  '+actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.text_config={num_hidden_layers:12,num_experts:16,num_experts_per_token:8}'
```

这时每卡 Actor 参数约 0.47 GiB，推理权重约 3.83 GiB。覆盖参数只能用于推演结构，实际训练时需准备形状匹配的权重。只设置第一行覆盖参数会让两侧的模型结构不一致，估算器会指出冲突。

### 从训练脚本调用

如果训练脚本已经把参数保存在 Bash 数组 `PPO_OVERRIDES` 中，在数组组装完成后、启动集群前执行下面的命令即可。估算器使用 `pkg://verl.trainer.config` 下的 `ppo_trainer`，应去掉原训练入口使用的 `--config-path=config`。

```bash
python3 -m memory_estimator "${PPO_OVERRIDES[@]}" \
  +estimator.hbm_gib=64 +estimator.reserve_gib=4
```

命令行使用 Hydra 解析训练配置。`+estimator.hbm_gib` 指定单卡容量，其余估算参数见第六节。安装本项目后，也可以通过 `verl-memory` 传入相同的参数。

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

已解析的字典可以在未安装训练和推理框架的机器上使用。传入 Hydra `DictConfig` 时，估算器会复制配置，调用 verl 的角色判断、`validate_config()` 和推理配置转换接口。训练侧优先读取 `model.hf_config_path`，未指定时使用 `model.path`，再应用 `model.override_config`。推理侧按 [verl 启动 vLLM 时的参数](https://github.com/verl-project/verl/blob/3c6d9b43b67c74ec343d77874cd8fa6e841523da/verl/workers/rollout/vllm_rollout/vllm_async_server.py#L345-L369) 读取模型和覆盖项。若模型提供自定义 `AutoConfig` 且启用了 `trust_remote_code`，verl 可能执行目录中的配置代码，请使用已审核的本地模型目录。

生成长度取自 `rollout.prompt_length` 和 `rollout.response_length`，缺省时沿用数据配置。`max_model_len` 决定引擎需要支持的最长序列。若未设置，verl 从模型配置的 `max_position_embeddings` 读取。随附的精简配置省略了该字段，因此脚本显式设置了 `max_model_len`。

## 六、哪些数据还需要在设备上测量？

运行四机示例时，报告中有些位置显示 `unknown`。以生成回答为例，我们知道给定并发数至少需要多少块缓存，却还不知道引擎启动时有多少空闲显存、实际分配了多少块，以及生成过程中临时使用了多少空间。

这时仍然可以利用报告判断配置是否合理。`Remaining` 等于单卡容量减去安全预留，再减去已知用量。它表示还能留给尚未计算的项目多少空间。以表 2 的第二轮生成为例，这一列为 $60 - 52.89 = 7.11$ GiB。计入示例中的 5 GiB 以后，预算才剩下 2.11 GiB。若已知用量就超过了预算，如四机示例的 Actor 参数，则需要先调整配置。

| 需要提供的数据 | 如何取值 |
| --- | --- |
| `hbm_gib`、`reserve_gib` | 单卡总容量和安全预留，单位为 GiB。后者默认为 0，和分配器报告的 reserved memory 含义不同 |
| `startup_free_gib` | 推理引擎启动时整张卡的空闲量，用来检查能否满足引擎申请的显存预算 |
| `profile_extra_gib` | 探测时除权重外的非 KV 开销。它参与缓存规划和探测阶段的估算，不自动计入生成阶段 |
| `blocks` | 已生效的缓存块总数，含空块。估算器优先使用此值，其次依次读取 vLLM 的 `num_gpu_blocks_override` 和 `kv_cache_memory_bytes`，最后才按探测结果推算。缺少规划依据时只用最低块数计算已知用量 |
| `forward_workspace_gib` | 生成时前向计算的临时空间。若已单列此项，应从两轮生成的 `extras` 中扣除相同部分 |
| `rollout_vision_gib` | 按实测覆盖每卡视觉权重。示例中默认保留完整视觉塔与投影层。显式禁用图像模态时计零，视觉头可以按 TP 整除且采用权重切分时需提供实测值 |
| `extras` | 各阶段还需计入的显存，如引擎休眠后留在卡上的数据、通信库和分配器的额外占用。命令行可传 JSON 路径，Python 接口传字典。只填写实际执行的阶段，确认没有额外开销时填 0 |
| `rank` | 指定要分析的卡。默认在负载均匀、专家切分和收发量对称的假设下取 0 号卡。普通参数沿首维切分时，首卡分到的有效元素最多或与其他卡相同 |

[vLLM-Ascend 的显存探测](https://github.com/vllm-project/vllm-ascend/blob/cb629ea1925a280d57b41b48416a85097f6cdb6b/vllm_ascend/worker/worker.py#L599-L636) 会运行一次前向计算。若已有 `non_kv_cache_memory`，应先减去同次探测的 `weights_memory`，再换算成 GiB 填入 `profile_extra_gib`。若知道最终生效的块数，可以直接填写 `blocks`。同一项开销只计一次。

旧策略和 Ref 按各自最大的微批估算前向峰值，比较参数聚合、注意力、专家计算和输出词表投影等时刻。Ref 采用配方中按需载入参数的 CPU offload 策略。设备上的预取、通信与临时工作区若有额外开销，可在对应阶段的 `extras` 中补充。

路由回放启用后，`cache.r3_buffer_bytes` 是设备捕获缓冲区，`cache.r3_snapshot_bytes` 是按最大调度步估计的一次复制及槽位映射。`r3_transit_bytes` 用于查看数据量，不要在 `extras` 中重复填写。训练阶段另按回放输入和对齐后的行数计入索引与权重。

查阅 JSON 时，可以先看 `missing` 和 `failed_conditions`。前者列出尚缺的数据，后者指出启动空闲量、最长序列或并发目标等检查中哪一项未通过。两者都为空时，报告才给出整轮峰值及余量。`over_budget_stages` 另行列出超出预算的阶段。输入齐全时，负的 `scenario_margin` 表示预算不足，绝对值就是还差的显存量。

## 附录一 适用范围与版本

本例采用同步 GRPO，训练和推理轮流使用同一组设备，通过进程间通信（IPC）同步权重。训练使用 FSDP Turbo 和整层重算，张量并行度与上下文并行度均为 1（TP=1，CP=1），推理使用 vLLM-Ascend、TP=16 和 PP=1。两侧专家组按嵌套方式切分。缓存采用 `mamba_cache_mode=none`，关闭前缀复用。同步专家权重时，布局相同可直接导出，经过 eFSDP 切分的矩阵需要还原，跨 EP 交换时每轮分别为发送和接收安排最多 64 MiB 的空间。

估算以 BF16、等长文本和均匀路由为前提。实际图像输入、路由倾斜、独立的 Critic、同卡神经奖励模型、异步分池和检查点保存与恢复均未纳入这个算例。

Python 3.10 及以上版本可以直接处理已解析的字典。运行示例脚本或传入 `DictConfig` 时，需要使用[配方指定的补丁](https://github.com/verl-project/verl-ascend-recipe/tree/80eb4f0c31ebb79c87d2cccf9fa71f723a5d8673/Kimi-K3/patch)。从仓库根目录执行 `bash install_verl.sh --recipe memory_estimator --show` 可查看 verl 的基础版本。安装基础版本后仍需按 K3 配方应用补丁。本文采用的版本如下。

| 组件 | 版本 | 补丁 |
| --- | --- | --- |
| verl | [3c6d9b43](REQUIRED_VERL.txt) | `verl.patch` |
| FSDP Turbo | `1fa40ad3` | `fsdpturbo.patch` |
| vLLM | `ced6857a` | 无 |
| vLLM-Ascend | `cb629ea1` | `vllm-ascend.patch` |

```bash
python3 -m unittest discover -s memory_estimator/tests -q
# 安装配方版本的 verl 和 FSDP Turbo 后，增加框架对照测试
TEST_K3_VERL=1 python3 -m unittest discover -s memory_estimator/tests -q
```

用同一组参数复算时，可以从以下字段确认实际调用了哪些接口。框架内部接口随版本变化，建议先核对上表中的版本和补丁。

| 报告字段 | Hydra 入口使用的实现 |
| --- | --- |
| `load.batch_source` | verl 的 `prepare_micro_batches`，同时处理静态和动态微批 |
| `sources.turbo`、`sources.shards` | Turbo 的配置类、模块筛选和 eFSDP 切分回调，以及 PyTorch DTensor 的分片尺寸函数 |
| `sources.optimizer` | 用 `verl.build_optimizer` 在 CPU 上为一个小型 BF16 参数创建 AdamW 状态，读取每个元素的矩占用。启用 AMSGrad 时多一份矩 |
| `transfer_source` | 跨 EP 时读取 [verl 的重分片计划](https://github.com/verl-project/verl-ascend-recipe/blob/80eb4f0c31ebb79c87d2cccf9fa71f723a5d8673/Kimi-K3/patch/verl.patch#L2701-L2751)，EP 相同时直接导出或在 eFSDP 组内还原 |
| `cache.planner_source` | 安装 vLLM 后用 [KDA 状态尺寸](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/model_executor/layers/mamba/mamba_utils.py#L298-L321)、缓存规格、[缓存分组](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/core/kv_cache_utils.py#L2252-L2278) 和 [块数规划](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/core/kv_cache_utils.py#L1648-L1664)。安装配方版 vLLM-Ascend 后另取 MLA 内核对齐要求和 R3 打包宽度 |

字典入口使用当前配方支持范围内的离线公式。Hydra 环境缺少 Turbo 或 vLLM 时，对应项也会标出 `snapshot`。框架对照测试需要本地安装对应依赖，未安装 vLLM 时会跳过缓存规划器的对照测试。估算器无需启动真实 worker，因此运行时的共享布局和额外开销仍要结合设备数据确认。

## 附录二 代码结构

从[命令行入口](__main__.py)到 [estimate_from_config()](estimator.py)，可以沿着下面的顺序查找报告中每个数值的计算过程。

| 要核对的内容 | 相应代码 |
| --- | --- |
| 训练参数、角色和微批的换算 | [verl 配置](adapters/verl_config.py)、[微批分组](rl/data.py)、[FSDP Turbo 配置](adapters/fsdp_turbo.py)、[vLLM-Ascend 配置](adapters/vllm_ascend.py) |
| 张量怎样切分，同一块存储如何计数 | [张量布局](core/tensor.py)、[并行分组](core/parallel/)、[存储对齐](core/memory.py)、[存储生命周期](core/timeline.py) |
| 参数形状和模块分组 | [模型注册](models/registry.py)、[Kimi K3](models/kimi_k3.py) |
| 训练状态、前向和反向传播 | [FSDP Turbo 训练](training/fsdp_turbo.py) |
| 推理权重和物理缓存块 | [推理权重](rollout/vllm_ascend.py)、[缓存规划](rollout/kv_cache.py) |
| 两轮执行顺序与专家权重的传输 | [GRPO](rl/grpo.py)、[权重同步](rl/weight_sync.py) |
| 分阶段报告和算例 | [报告生成](utils/report.py)、[示例配置](examples/kimi_k3/)、[回归测试](tests/test_kimi_k3.py) |

[Qwen3-30B-A3B 的历史实测记录](examples/validation/qwen3_30b_a3b_ascend_grpo.json)保留了两组 16 卡 GRPO 配置。测试用其中的检查点大小核对参数形状。Qwen3 的完整阶段估算、真机采样和配置搜索尚未接入当前入口。

## 附录三 权重同步时的临时显存

在第一节的 896 卡示例中，每个混合专家层有 896 个路由专家。训练时，这些专家分布在 896 张卡上，每张卡负责其中一个。推理时，一个副本只用 448 张卡，每张卡就要保存该层中两个专家的权重。因此，在开始采样前，还要在卡间交换一部分专家权重。

交换 896 个专家的权重时，显存用量会达到同步阶段的峰值吗？打开示例生成的 `full.json`，可以看到 `stages.first_sync.operation` 的值是 `embedding`。峰值出现在导出词嵌入权重时。我们先算一算导出这两类权重各需要多少临时显存，再到训练进程中核对。

[权重同步模块](rl/weight_sync.py) 分别计算两组专家矩阵的大小，以及每轮交换要发送和接收的数据量。以 `gate_up_proj` 为例，推理端每张卡需要接收两个专家的权重，合计 84 MiB，对应报告中的 `sync.gate_up_proj.target_bytes`。查看 `rounds`，可以看到第一次交换时发送和接收的数据各为 64 MiB，第二次各为 20 MiB。

第一轮需要目标矩阵和一对收发缓冲区，共 $84 + 64 + 64 = 212$ MiB。[第二轮创建发送缓冲区](https://github.com/verl-project/verl-ascend-recipe/blob/80eb4f0c31ebb79c87d2cccf9fa71f723a5d8673/Kimi-K3/patch/verl.patch#L2774-L2787) 时，上一轮的收发张量还没有解除引用。新申请的 20 MiB 会使这一步暂时达到 232 MiB。交换完成后，接收端加载权重还会复制矩阵。估算器比较这些时刻的开销，取其中最大值。

再看词嵌入层。词表中有 163,840 个词元，每个词元对应一个 7,168 维的向量。用 BF16 保存这张表需要 $163{,}840 \times 7{,}168 \times 2$ 字节，即 2,240 MiB。推理时每张卡只保留 140 MiB，但训练引擎导出时要先收集完整的矩阵。

这张表超过 256 MiB 的 bucket 容量，[发送端通过 IPC 直接传递张量并等待确认](https://github.com/verl-project/verl/blob/3c6d9b43b67c74ec343d77874cd8fa6e841523da/verl/workers/rollout/vllm_rollout/bucketed_weight_transfer.py#L223-L237)。IPC 映射与导出张量共享物理存储。为了让逐层加载器保留输入，[接收端还会执行一次 clone](https://github.com/verl-project/verl-ascend-recipe/blob/80eb4f0c31ebb79c87d2cccf9fa71f723a5d8673/Kimi-K3/patch/verl.patch#L4366-L4371)，在 TP 切分前产生第二份完整矩阵。因此，第一次同步时 0 号卡上的已知用量为

$$
5.7854 + 0.0681 + 28.9412 + \frac{2 \times 2{,}240 + 256}{1{,}024}
\approx 39.42\ \mathrm{GiB}.
$$

前三项分别为 Actor 参数、R3 捕获缓冲区和推理权重。再计入 4 GiB 其他开销，得到 `first_sync.scenario` 的 43.42 GiB。第二次同步时，卡上还保留了 11.57 GiB 的优化器状态，所以 `steady_sync.scenario` 约为 54.99 GiB。这就解释了为什么表 3 中降低利用率后，同步阶段会决定整轮峰值。
