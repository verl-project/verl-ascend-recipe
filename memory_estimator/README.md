# 用 verl 配置估算 Kimi K3 同步 GRPO 显存

首次采样和第二次采样的长度、并发与 KV 池可以完全相同，第二次采样却可能放不下。第一次更新时 AdamW 创建了两份动量。如果动量留在设备上，下一轮恢复推理权重和 KV 池时，这两份存储仍然占用显存。估算器在 CPU 上模拟两轮共卡 GRPO，给出每个阶段的单卡小计、预算余量和缺失项。

## 代码结构

从仓库根目录执行 `python3 -m memory_estimator` 时，`__main__.py` 处理 Hydra 参数，调用 `estimator.py` 中的 `estimate_from_config()`。当仓库以 `verl_ascend_recipe` 包名出现在 Python 搜索路径中时，也可用 RFC 中的 `python3 -m verl_ascend_recipe.memory_estimator`。原有 JSON 命令和内部模块迁移表见[仓库说明](../README.md#目录与职责)。

| 模块 | 职责 |
| --- | --- |
| `adapters/` | `verl_config.py` 解析训练配置和微批。训练与推理配置分别由 `fsdp_turbo.py` 和 `vllm_ascend.py` 校验。 |
| `core/` | `tensor.py` 和 `parallel/` 计算张量布局与分片。`memory.py` 和 `timeline.py` 处理存储对齐与生命周期。 |
| `models/` | `registry.py` 按 HF 的 `model_type` 选择模型。`kimi_k3.py` 生成视觉和文本模块的参数分组。 |
| `training/` | `fsdp_turbo.py` 估算训练状态、重算、预取、梯度累积和归约。通用训练模型使用 `estimator.py`。 |
| `rollout/` | `vllm_ascend.py` 计算推理权重，`kv_cache.py` 估算共享缓存的页大小和块数。 |
| `rl/` | `grpo.py` 编排两轮共卡执行过程，`weight_sync.py` 计算专家权重同步。 |
| `utils/` | `report.py` 汇总各阶段预算、缺失项与峰值。原有校准、采样和搜索也归入此目录。 |
| `examples/` | `kimi_k3/` 提供模型形状、示例开销和共用 Hydra 参数的脚本。 |
| `tests/` | CPU 单测、配置对照与回归测试。 |

## 运行环境

从本分支仓库根目录运行。Python 3.10 及以上可以直接分析已解析的 Python 字典。Hydra 入口和 `DictConfig` 接口需要 [K3 配方的 verl 环境](https://github.com/verl-project/verl-ascend-recipe/blob/80eb4f0c31ebb79c87d2cccf9fa71f723a5d8673/Kimi-K3/README.md#L73-L91)。估算过程不启动 Ray、不创建分布式进程组，也不加载模型权重。下面是建模依据的版本，补丁均来自[同一配方](https://github.com/verl-project/verl-ascend-recipe/tree/80eb4f0c31ebb79c87d2cccf9fa71f723a5d8673/Kimi-K3/patch)。

| 组件 | 版本 | 补丁 |
| --- | --- | --- |
| verl | [3c6d9b43](REQUIRED_VERL.txt) | `verl.patch` |
| FSDP Turbo | `1fa40ad3` | `fsdpturbo.patch` |
| vLLM | `ced6857a` | 无 |
| vLLM-Ascend | `cb629ea1` | `vllm-ascend.patch` |

## 核对四机配置

```bash
SHOW_JOB=1 bash memory_estimator/examples/kimi_k3/estimate.sh four > job.yaml
bash memory_estimator/examples/kimi_k3/estimate.sh four +estimator.output=four.json
```

第一条命令调用 `verl.trainer.main_ppo --cfg job --resolve`，第二条将相同的参数交给估算器。脚本保留了[四机配方](https://github.com/verl-project/verl-ascend-recipe/blob/80eb4f0c31ebb79c87d2cccf9fa71f723a5d8673/Kimi-K3/examples/ray_start_4nodes_a3.sh)中影响估算的末尾覆盖项。最终 Actor、旧策略与 Ref 的单卡 token 预算都是 3072，Turbo 使用整层重算和 FlashAttention。64 张卡采用 FSDP64、EP16、eFSDP4。推理 TP16、DP1、EP16、PP1，每个副本接收 16 条轨迹，共 4 个副本。每次更新使用 16 个问题、每题 4 条回答，训练每卡分到 1 条轨迹。

**四机示例用于检查配置换算。** 随附的 `config.json` 是 93 层、896 个专家的形状示例，放在 64 张 64 GiB 卡上，单卡 Actor 权重就会超出容量。请用 `MODEL_PATH=/path/to/local/model` 指向实际裁剪模型的配置目录，或用下面的覆盖项试算 12 层、16 选 8 的文本负载。

```bash
bash memory_estimator/examples/kimi_k3/estimate.sh four \
  '+actor_rollout_ref.model.override_config.model_config.text_config={num_hidden_layers:12,num_experts:16,num_experts_per_token:8}'
```

## 复算 896 卡场景

```bash
bash memory_estimator/examples/kimi_k3/estimate.sh full \
  +estimator.startup_free_gib=54 +estimator.profile_extra_gib=3 \
  +estimator.extras=memory_estimator/examples/kimi_k3/assumptions.json \
  +estimator.output=full.json
```

该算例使用 FSDP896、EP896、eFSDP1 和推理 TP16、DP28、EP448。每轮 896 个问题，每题 4 条回答。每个推理组收到 64 条，目标并发 32。每张训练卡每次更新分到 4 条轨迹，每个微批 1 条。每条轨迹为 1024 个输入 token 加 512 个回答 token。

| 检查点 | 预期值 |
| --- | ---: |
| 每块物理存储 | 10,616,832 字节 |
| 最低需求 / 自动规划 / 扣除预留后的整卡预算上限 | 225 / 750 / 977 块 |
| 首轮生成 | 46.18 GiB |
| 稳态 Actor 反向 | 53.00 GiB |
| 稳态生成 `steady_generate` | 57.7491 GiB |
| 扣除 4 GiB 安全预留后的余量 | 2.2509 GiB |

这些数字来自示例假设，未在 896 卡上实测。删除任意必需的开销输入时，`scenario_peak`、`scenario_event` 和 `scenario_margin` 保持为空。将利用率改为 0.52 时，自动规划 232 块，峰值转到 Actor 反向。

## 复用训练参数

在训练脚本组装好参数后、启动集群和准备数据前，使用同一组 overrides。去掉相对于原入口的 `--config-path=config`，估算入口已指定 `pkg://verl.trainer.config` 和 `ppo_trainer`。保留原有 JSON 入口的用法，存在 `+estimator.*` 时才转入 Hydra。

```bash
python3 -m memory_estimator "${PPO_OVERRIDES[@]}" \
  +estimator.hbm_gib=64 +estimator.reserve_gib=4
```

```python
from memory_estimator.estimator import estimate_from_config

report = estimate_from_config(cfg, hbm_gib=64, reserve_gib=4)
report.print_summary()
report.export_json("report.json")
```

`cfg` 可传原始 `DictConfig` 或已解析的 job 字典。前者在副本上调用 verl 的角色判断、`validate_config` 和 Rollout 配置转换。字典路径仅检查估算需要的字段。优先读取 `model.hf_config_path`，其次读取 `model.path`，支持嵌套的 `override_config.model_config`。在提供自定义 AutoConfig 且启用 `trust_remote_code` 时，verl 会执行模型配置代码，请使用审核过的本地目录。

## 报告口径

`stages` 按执行顺序记录各阶段。每行的 `base` 是已建模的单卡小计，`remaining_for_unlisted` 是单卡容量减安全预留再减小计。两者以 GiB 表示，`breakdown_bytes` 记录每项的字节数。负余量说明已知项已经超出预算。检查 `missing`、`failed_conditions` 和 `over_budget_stages` 可以区分缺少输入、启动或缓存条件失败以及容量不足。

| 输入 | 含义 |
| --- | --- |
| `hbm_gib` / `reserve_gib` | 单卡总容量与安全预留。预留默认 0，与分配器 reserved 统计分开。 |
| `startup_free_gib` | 引擎初始化时的整卡空闲量，用于检查启动条件。 |
| `profile_extra_gib` | 探测期除权重外的非 KV 开销。自动规划时从利用率预算中扣除，仅计入探测阶段。 |
| `blocks` | 已生效的块数，包含空块。优先使用该值，其次读取 vLLM 的块数覆盖、`kv_cache_memory_bytes`，最后才按探测开销规划。缺少规划依据时仅按最低需求列出小计。 |
| `forward_workspace_gib` | 可选的生成期前向工作空间。单独指定后应从两轮生成的额外开销中扣除相同部分。 |
| `rollout_vision_gib` | 可覆盖单卡视觉权重。默认在 `mm_encoder_tp_mode=data` 时按完整复制计入，其余情况采用文本主干假设。 |
| `extras` | 每个执行阶段尚未计入的 GiB，包括工作空间、休眠残留、分配器和通信库等。CLI 可传 JSON 路径，API 传字典。零值需要显式给出。 |
| `rank` | 可指定单卡。默认在均匀负载下取 0 号卡。公共参数按首维切分，首卡逻辑分片最大，补齐后的权重等大，专家和收发缓冲均匀。 |

训练按各模块形状估算 BF16 权重、梯度与两份 AdamW 动量，假设没有额外主权重。视觉权重保留在训练分片中。首个微批和后续微批的重算、预取、梯度累积及尚未释放的通信缓冲见 `micro_peaks`。Ref 按补丁中的 forward-only 卸载处理。旧策略和 Ref 前向以嵌入层聚合时刻作为已知小计，其余激活和算子开销需由对应的 `extras` 补足。

权重同步先比较词嵌入和两种专家矩阵的导出开销，再恢复 KV。匹配布局可直接导出，eFSDP 切分的矩阵需要先还原。跨 EP 交换按 64 MiB 缓冲计算每轮收发量。在能导入补丁的情况下，用 `_reshard_plan` 校验结果。KDA 与 MLA 共用底层缓存，按物理页计一次。完整 R3 中转量单列，训练阶段仅计设备驻留的回放记录。

当前覆盖等长、均匀分配、单训练网格、训练 TP1/CP1、推理 TP16/PP1、嵌套 EP 布局和 `mamba_cache_mode=none`。限定 BF16 文本任务、同步共卡、IPC 权重同步、无前缀复用。实际图像输入、路由倾斜、独立 Critic、神经奖励模型、异步分池、保存与恢复检查点均不在本算例内。

```bash
python3 -m unittest discover -s memory_estimator/tests -q
# 在配方环境中同时执行 Hydra 与原训练入口的对照测试
TEST_K3_VERL=1 python3 -m unittest discover -s memory_estimator/tests -q
```
