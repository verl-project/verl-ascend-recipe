# DeepSeek V4 Flash Vision on Ascend A3

在四台 Atlas A3（共 64 个逻辑 NPU）上，用 Megatron Actor 和 vLLM Rollout 对完整 BF16 模型（43 层、256 个 routed experts）做 GRPO 训练。[run_A3.sh](run_A3.sh) 默认运行 CountBenchQA 3 步。两套训练配置共用 Actor TP1 / PP4 / DP16 / EP16 / CP1，采用原生 Attention 和 THD 输入。

| 配置 | Rollout | 显存利用率参数 | 训练步数 |
| --- | --- | --- | --- |
| 脚本默认值 | TP8 / DP8 / EP64 | 0.75 | CountBenchQA 3 步 |
| [两阶段示例](#tp4-dp16) | TP4 / DP16 / EP64 | 0.60 | CountBenchQA 50 步，Geometry3K 从初始权重另跑 300 步 |

默认使用 Model Runner V1。要复现 [V2 四机配置](#model-runner-v2)，在头节点执行下列命令后运行 [TP4 DP16](#tp4-dp16) 的 Geometry3K 示例。脚本会将开关同步给 Ray Worker。切回 V1 时设置 `VLLM_USE_V2_MODEL_RUNNER=0` 并重新启动训练进程。

```bash
export VLLM_USE_V2_MODEL_RUNNER=1 ROLLOUT_MAX_NUM_SEQS=32
```

V1 四机实验结果见 [Geometry3K 100 步训练曲线](#geometry3k-100-步)。

每步 64 个 prompt，每个采样 8 次。prompt 和 response 各限 1024 个 token，遇到 EOS 正常结束。默认使用 Graph（`FULL_DECODE_ONLY`），各 rank 协商实际执行尺寸。要使用 Eager，在启动前设置 `export ROLLOUT_ENFORCE_EAGER=True`。

每个 DP 的并发上限 `max_num_seqs` 默认为 16。启动前可设置 `export ROLLOUT_MAX_NUM_SEQS=32`，或在命令末尾追加 `actor_rollout_ref.rollout.max_num_seqs=32`，命令行优先。脚本从 2 开始按 2 的幂生成捕获尺寸，最后一档取并发上限。例如 16 对应 `[2,4,8,16]`，32 对应 `[2,4,8,16,32]`。C4 页表按调度器的同一上限分配容量。调整并发后需重新启动引擎。

## 环境与依赖

四台机器使用相同的 Python 环境、编译扩展、源码和数据路径。下表给出参考环境，源码版本以 [A3 manifest](patch/manifest_A3.json) 为准。

| 组件 | 版本 / 要求 |
| --- | --- |
| 硬件 | Linux ARM64 / Atlas A3，四机，每机 16 个逻辑 NPU，每逻辑 NPU 64 GiB HBM |
| Python / Driver | 3.12.16 / 26.2.rc1 |
| CANN / ATB | 9.2.1 / 9.2.1 |
| torch / torch_npu | 2.10.0+cpu / 2.10.0.post7 |
| verl | 源码基线 `b151d444f4a7ebd9ed54cdbf0242ff572b9d7424` |
| vLLM / vLLM-Ascend | 0.30.0（元数据版本） |
| MindSpeed / MindSpeed-Bridge | 0.18.0 / 0.5.0，Bridge 分支 `26.3.0_v0.5.0`，固定提交 `626fd9220ad09e51babcd2f3b1306af394f3fed1`。[上游提交](https://gitcode.com/Ascend/MindSpeed-Bridge/commit/626fd9220ad09e51babcd2f3b1306af394f3fed1) |
| Megatron Core / Bridge | 0.18.0 / 0.5.0 |
| TransformerEngine NPU | 2.17.1，使用与源码匹配的扩展 |
| Transformers / Ray / TensorDict | 5.10.0 / 2.48.0 / 0.10.0 |
| Triton Ascend / flash-linear-attention | 3.6.0.post2 / 0.5.2 |

### Required `verl` version

[REQUIRED_VERL.txt](REQUIRED_VERL.txt) 固定了 verl 的基线。可在仓库根目录用 `bash install_verl.sh --recipe DeepSeek-V4-Flash-Vision --method git --show` 预览安装命令。应用补丁需要源码目录。

### 准备源码

将各仓库按 manifest 的目录名放到 `DSV4_WORKSPACE`，分别检出 `base_commit` 和 `unpatched_dependencies` 指定的提交。下列路径可按实际部署替换。每台机器先激活 Python 环境并加载 CANN 和 ATB。

```bash
source /usr/local/Ascend/cann-9.2.1/set_env.sh
source /usr/local/Ascend/nnal/atb/9.2.1/atb/set_env.sh
export DSV4_WORKSPACE=/workspace/dsv4-vision
export RECIPE=/path/to/verl-ascend-recipe/DeepSeek-V4-Flash-Vision
export MODEL_PATH=/models/DeepSeek-V4-Flash-Vision-Exp-bf16
```

每份独立源码执行一次。共享目录只需执行一次。若之前使用了 vLLM 本体补丁，请使用干净的固定版本，避免旧补丁绕过新的同步逻辑。以下命令先检查全部五份补丁，再依次应用。

```bash
python3 - <<'PY'
import json
import os
import subprocess
from pathlib import Path

workspace = Path(os.environ["DSV4_WORKSPACE"])
patches = Path(os.environ["RECIPE"]) / "patch"
components = json.loads((patches / "manifest_A3.json").read_text())["components"]
for flags in (["--check"], []):
    for item in components:
        subprocess.run(["git", "-C", workspace / item["directory"], "apply",
                        *flags, patches / item["patch"]], check=True)
PY
```

### 权重、processor 和数据

准备完整 BF16 权重和 tokenizer。将 `processing_deepseek_v4.py`、`image_processor.py` 和 `encoding_dsv4.py` 放在 `MODEL_PATH` 下。若单独存放，启动前用 `export DSV4_PROCESSOR_DIR=/models/DeepSeek-V4-Processor` 指向该目录。

若权重包缺少这三个文件，可下载[固定版本的 processor 补丁](https://raw.githubusercontent.com/verl-project/verl-ascend-recipe/80fc923513f0e7c27dcc1f6a8cd3435ec0c5bc3c/DeepSeek-V4-Flash-Vision/patch/processor.patch)，在空目录下执行 `git -c core.autocrlf=false apply /绝对路径/processor.patch`。按 manifest 中的 `processor_sha256` 核对文件。脚本启用了 `trust_remote_code`，请仅使用可信代码。

两套数据均为 verl 格式的 Parquet，包含 `data_source`、`prompt`、`images` 和 `reward_model.ground_truth`。

| 数据集 | 文件 | 评分 |
| --- | --- | --- |
| CountBenchQA | `train.parquet`、`val.parquet` | [整数评分函数](countbenchqa_reward_A3.py) 优先取最后一个 `<answer>整数</answer>`，其次取最后一个 `\boxed{整数}`，否则要求回答中只有一个独立整数。缺少标签会报错。 |
| Geometry3K | `train.parquet`、`test.parquet` | 设置 `data_source=hiyouga/geometry3k`，各节点安装 `mathruler==0.1.0`。禁用自定义评分后，verl 内置评分按答案正确性 0.9、格式 0.1 加权。 |

## 启动四机训练

`run_A3.sh` 在头节点启动训练进程，连接已启动的 Ray 集群。它会创建日志目录，读取已有的权重和 Parquet 文件。使用 `bash` 执行即可。

### 预览启动配置

准备好源码与环境后，可以先在头节点运行下列命令。把 `--cfg job --resolve` 放在所有 Hydra 覆盖项之后。此命令只打印配置，不会启动训练或检查数据内容。

```bash
DATA_DIR=/datasets/countbenchqa DSV4_PERF_DIR=/logs/dsv4/preview \
  bash "$RECIPE/run_A3.sh" --cfg job --resolve
```

### 启动 Ray

在每个节点上设置 HCCL 和 Gloo 网卡，确认当前 Python 环境能加载匹配的 Ascend 编译扩展和自定义算子。若使用独立目录提供 `mathruler==0.1.0`，请在启动 Ray 前把该目录加入各节点的 `PYTHONPATH`。将 `HEAD_IP` 设为头节点 IP，`NODE_IP` 设为当前工作节点 IP。

```bash
# 仅头节点
ray start --head --node-ip-address="$HEAD_IP" --port=6379 \
  --num-gpus=0 --resources='{"NPU":16}'

# 其余三个节点分别运行
ray start --address="$HEAD_IP:6379" --node-ip-address="$NODE_IP" \
  --num-gpus=0 --resources='{"NPU":16}'
```

以下两种启动方式任选一种，在头节点执行。若数据文件名与示例不同，在命令末尾追加 `data.train_files=/实际路径/训练文件.parquet` 和 `data.val_files=/实际路径/评估文件.parquet`，替换已有的同名参数。每次使用新的日志目录，确保所有节点可写。头节点的训练输出保存在 `$DSV4_PERF_DIR/trainer.log`。

### 默认三步

```bash
DATA_DIR=/datasets/countbenchqa DSV4_PERF_DIR=/logs/dsv4/smoke \
  bash "$RECIPE/run_A3.sh"
```

### TP4 DP16

按顺序启动两个独立的训练进程。保持 `MODEL_PATH` 不变，`trainer.resume_mode=disable`、`trainer.save_freq=-1`，第二次启动重新加载初始权重。两个阶段都关闭了定期验证，训练 reward 不能用作测试集准确率。

```bash
set -e
rollout=(
  actor_rollout_ref.rollout.tensor_model_parallel_size=4
  actor_rollout_ref.rollout.data_parallel_size=16
  actor_rollout_ref.rollout.gpu_memory_utilization=0.60
)

DATA_DIR=/datasets/countbenchqa DSV4_PERF_DIR=/logs/dsv4/countbenchqa \
  bash "$RECIPE/run_A3.sh" "${rollout[@]}" trainer.total_training_steps=50
```

如需复现下方的 [R3 与融合 mHC 对照](#model-runner-v2)，在同一终端执行以下命令。跳过此段可沿用原配置。前两个 Hydra 参数共同开启专家路由回放（R3）。Actor 复用 Rollout 选中的专家编号，自行计算路由权重、logprob 和梯度。第三个参数开启融合 mHC，首次运行需要编译算子。

```bash
export VLLM_USE_V2_MODEL_RUNNER=1 ROLLOUT_MAX_NUM_SEQS=32
rollout+=(
  actor_rollout_ref.actor.megatron.router_replay.mode=R3
  actor_rollout_ref.rollout.enable_rollout_routing_replay=True
  ++actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_mhc=True
)
```

从初始权重启动 Geometry3K。脚本末尾可追加 Hydra 覆盖项。

```bash
DATA_DIR=/datasets/geometry3k DSV4_PERF_DIR=/logs/dsv4/geometry3k \
  bash "$RECIPE/run_A3.sh" "${rollout[@]}" trainer.total_training_steps=300 \
  data.val_files=/datasets/geometry3k/test.parquet reward.custom_reward_function.path=null
```

请保留 `actor_rollout_ref.model.use_remove_padding=True`。固定版本的 verl Worker 会用该值覆盖引擎设置，仅设置 Actor 的同名开关仍可能走 BSHD，导致 PP4 重算缺少当前 micro-batch 的 THD 元数据。

## 补丁范围

两种 Runner 共用五份补丁。vLLM 沿用固定版本，V2 的批次同步由 vLLM-Ascend 适配。Megatron Core 和 TransformerEngine NPU 的补丁是[独立的运行时修复](patch/prerequisites/README_A3.md)。Megatron Bridge 和 TransferQueue 沿用固定版本。各补丁的基线和 SHA-256 见 [manifest](patch/manifest_A3.json)。

固定版本的补丁与上游提交并非逐行相同。升级依赖时，先确认新版本覆盖下列功能并通过对应回归，再移除重合部分，重新生成补丁和 SHA-256。

- verl 的图像输入与相邻占位符见 [#9168](https://github.com/verl-project/verl/pull/9168)。[静态 CP2](https://github.com/verl-project/verl/pull/9285) 属于另一条适配路径，不能替代本配方的卸载与权重同步修改。
- MindSpeed-Bridge 的图像窗口与路由见 [!315](https://gitcode.com/Ascend/MindSpeed-Bridge/merge_requests/315)。升级时需同时检查打包接口与 verl 是否配套。
- vLLM-Ascend 分别跟踪 [推理与并行同步](https://github.com/vllm-project/vllm-ascend/pull/26205)、[已展开图像](https://github.com/vllm-project/vllm-ascend/pull/26980) 和 [CaMem 备份](https://github.com/vllm-project/vllm-ascend/pull/26981)。替换前还需确认启动配置已启用相同的卸载策略。
- TransformerEngineNPU 的空专家处理见 [!457](https://gitcode.com/Ascend/TransformerEngineNPU/merge_requests/457)。Megatron Core 暂无对应 PR 链接，待参数备份遵循 `pin_cpu_params` 后移除该补丁。

| 补丁 | 解决的问题 | 具体处理 |
| --- | --- | --- |
| [verl_A3.patch](patch/verl_A3.patch) · 11 个文件 | 多图输入可能丢失占位符，Actor 可能选到文本模型或使用错位的图片索引 | 使用配套 processor 和 Vision provider，保留 V4 的 EOS 规则。按实际送入 Actor 的 token 排列构造图像记录。 |
| verl · 参数卸载与更新前检查 | 大块锁页备份可能失败。跳过独立重算会让一致性检查失效 | Vision 训练的 Actor 参数备份沿用优化器设置 `pin_cpu_params=False`，避免大块锁页内存。要求 Rollout 提供采样 logprob、Actor 独立重算，更新前检查掩码、形状、有限值和概率误差。 |
| verl · 权重同步 | 按桶加载时才恢复专家权重布局会晚于 IPC 准备阶段，且每桶都会重复遍历模型 | 每次同步在分桶前用转置视图恢复一次布局。缓存 BF16 参数映射，后续更新仍读取当前权重。 |
| [mindspeed-bridge_A3.patch](patch/mindspeed-bridge_A3.patch) · 9 个文件 | 纯文本因果窗口会遮住图像内后续 token，打包后的图像位置也可能错位 | 校验图像块、网格与 patch 的对应关系，在文档边界内生成图像双向注意力窗口。视觉塔采用与 Rollout 一致的 BSND v3 Attention。 |
| MindSpeed-Bridge · MoE 路由 | 图像 token 需要视觉偏置。PP4 交错反向重算可能取到另一批 token 的 ID | 从 checkpoint 加载 FP32 `bias_vl`，区分文本和图像路由。把 ID 与各 micro-batch 的 THD 元数据绑定，反向重算时恢复。 |
| MindSpeed-Bridge · 可选配置 | Vision 路由绕过了 Megatron 的回放接口。融合 mHC 在两个算子之间将 FP32 系数降精度后再转回 FP32 | 在自定义路由中接入回放接口。融合路径保留 `h_post` 和 `h_res` 的 FP32 精度。 |
| [vllm-ascend_A3.patch](patch/vllm-ascend_A3.patch) · 17 个文件 | 重复展开图片或让分块预填充切入图像，会改变可见上下文 | 识别已展开的图像块，同步和异步调度时保持双向区间完整。ratio-4 prefill 只重算可见范围超出原滑窗的行，复用压缩 key。 |
| vLLM-Ascend · 数值与 Graph | 两端视觉算子、TP 求和、矩阵形状及物理页顺序都会影响结果。EP 内各 rank 还需要一致的执行模式 | 对齐 RoPE、RMSNorm、Attention 和 SwiGLU。`wo_b` 仅 TP 求和用 FP32，小投影补至 16 行后切回。按逻辑顺序映射 C4 页，并汇总 TP/DP 工作量与 Graph 模式。 |
| vLLM-Ascend · 卸载与同步 | Rollout 休眠时整份锁页备份占用过大，更新后推理态专家权重轴序与 checkpoint 不同 | 使用可分页备份和可复用的 16 MiB 锁页缓冲。重载时仅跳过目标不存在的 `tid2eid` 缓冲。 |
| vLLM-Ascend · V2 | V2 的请求和页表接口与 V1 不同 | 从编码器缓存恢复去除前导填充后的图像区间，传入注意力元数据。在写入 V2 页表前检查物理页号。 |
| vLLM-Ascend · V2 批次同步 | 四机推理时曾有一个 DP 组停在批次同步，其他组在等待任务 | 先在 TP 组内取共同支持的模式，再由代表 rank 在 DP 组内交换批次信息并广播。合并时保留 int32，避免使用 Ascend 批次不变模式不支持的 `out` 参数。仅在 `DSV4_VISION_RL=1` 时启用。 |
| [megatron-lm_A3.patch](patch/prerequisites/megatron-lm_A3.patch) · 1 个文件 | 优化器卸载时，即使传入 `pin_cpu_params=False` 仍会锁页 | 复制参数后按已有开关决定是否锁页。默认开启行为和优化器算法保持不变。 |
| [transformer-engine-npu_A3.patch](patch/prerequisites/transformer-engine-npu_A3.patch) · 1 个文件 | EP 分发后某个专家可能分到零个 token，空输入可能触发分组矩阵乘故障 | 按分组类型返回正确形状和 dtype 的空张量或零张量，跳过空的权重梯度累加。非空输入走原路径。 |

**一致性判据**为每步更新前，在有效响应 token 上以 FP64 计算 `mean(abs(exp(actor_logprob) - exp(rollout_logprob)))`，要求结果严格小于 0.01。它约束整体平均误差，首 token 和单个 token 的最大误差需另行评估。

## 验证范围

### 四机训练记录

下表来自四台 Atlas A3 上的两次独立运行，Rollout 使用 TP4 / DP16 / EP64。训练 reward 按步取平均，最大 MAE 取每步有效响应 token 的整体概率 MAE 的最大值。

| 数据集 | 连续训练步数 | 平均训练 reward | 最大 MAE |
| --- | ---: | ---: | ---: |
| CountBenchQA | 50 | 0.95672 | 0.007884 |
| Geometry3K | 100 | 0.72700 | 0.007948 |

### Geometry3K 100 步

以下数据来自此前的四机实测，未覆盖后续输入校验与复制失败处理的修改。本次运行每个 DP 的并发上限为 32，原目标为 300 步，在第 100 步后手动停止。前 10 步平均训练 reward 为 0.5862，末 10 步为 0.7903。100 步的整体概率 MAE 均小于 0.01。

第 73、78 步出现 Ray RPC 错误，各记录到 511 条有效回答，全程共 51,198 / 51,200 条。

![Geometry3K 四机 A3 训练 100 步的训推一致性、回答长度、整步耗时、奖励和 Actor 指标](assets/geometry3k_100_steps_A3.png)

<details>
<summary>图中九项指标的日志字段</summary>

| 指标 | 日志字段 |
| --- | --- |
| 训推概率差与相关性 | `training/rollout_probs_diff_mean`、`training/rollout_actor_probs_pearson_corr` |
| 回答长度与截断比例 | `response_length/mean`、`response_length/clip_ratio` |
| 整步耗时与训练奖励 | `timing_s/step`、`critic/rewards/mean` |
| 梯度范数、熵与 KL 散度 | `actor/grad_norm`、`actor/entropy`、`rollout_corr/kl` |

</details>

要按相同步数和并发启动，请在[两阶段示例](#tp4-dp16)的 Geometry3K 命令中设置 `ROLLOUT_MAX_NUM_SEQS=32`，将 `trainer.total_training_steps=300` 改为 `trainer.total_training_steps=100`。

上述 V1 训练使用的实验代码含额外的 Ray 元数据传输、MoE D2H 和路由改动，权重重载实现也与当前补丁有差异。

### Model Runner V2

四台 A3 上使用 Geometry3K、Actor CP1、Rollout TP4 / DP16 / EP64、每个 DP 并发 32、显存利用率参数 0.60 和 `FULL_DECODE_ONLY`。前 7 步均完成了权重同步，最大单步概率 MAE 为 0.007202，最低 Pearson 相关系数为 0.996516，平均训练 reward 为 0.55823。这段记录用于验证连续更新，尚不足以判断收敛或性能提升。

从相同初始权重分别启动三组实验。下表统计 Actor 更新前的采样概率 MAE，按前三次记录取算术均值。全量覆盖所有有效响应 token，包含首 token。

| Geometry3K 配置 | 首 token MAE | 全量 MAE | 第 2、3 步平均耗时（秒） |
| --- | ---: | ---: | ---: |
| 原 V2 | 0.085820 | 0.006742 | 471.60 |
| V2 + R3 | 0.027450 | 0.004193 | 497.95 |
| V2 + R3 + 融合 mHC | 0.026600 | 0.003990 | 462.17 |

原 V2 的首 token 来自早期三次更新前诊断，全量和耗时来自另一次运行。仅开启 R3 时首 token MAE 降低 68.0%。同时开启两项后，相比原 V2，首 token MAE 降低 **69.0%**，全量 MAE 降低 **40.8%**。首步包含编译，各次采样长度不同，短测耗时仅供参考。

### 当前补丁的验证范围

五份补丁已通过应用和回退检查。上述 V2 四机实验使用了 vLLM 本体补丁。迁移到 vLLM-Ascend 后，已在单机 CPU 上用 Gloo 对照 64 个进程的调度结果。四机回归、固定轨迹复核、实际 Graph replay 和吞吐对比仍待验证。

CPU 用例覆盖相邻图片、同步和异步调度、PP 重算、C4 页表容量（16、24、32）与越界、分块拷贝、空专家、两桶权重同步及更新前异常检查。启动模拟覆盖 Graph、Eager、命令行覆盖和错误返回。此前在 A3 头节点用并发 16 预览了 verl 配置，检查了两套数据、评分函数、processor、256 专家的 Vision provider 和 Ascend 扩展导入。

历史 TP8 局部对照中，`wo_b` 最大差异从 0.0625 降至 0。混合负载下曾观察到 64 个 rank 共同执行 Graph8。更早的四步 Graph 运行记录到三次 Actor 更新后的 replay。融合路由另做过 NPU 构造输入对照，在该 checkpoint 的 `norm_topk_prob=True` 和 FP32 logits 下，文本与五类图像标记的专家 ID 一致，权重最大误差为 1.49e-8。BF16 logits 曾选出不同专家，仍需端到端验证。
