# Qwen3.5-35B-A3B MXFP8 GRPO（FSDPTurbo 链路）on Ascend NPU

基于 Qwen3.5-35B-A3B 在昇腾 NPU 上进行 GRPO MXFP8 后训练的样例：**FSDPTurbo（训练侧动态 MXFP8）＋ vLLM-Ascend（推理侧 MXFP8 权重加载）**。实测于 1 × Atlas A5（8 × Ascend950DT 96G）。

> 📌 **代码源口径**：全部依赖基于官方仓 commit——verl @ `07ba1a854`、vLLM @ `ced6857`、vLLM-Ascend @ `59ebc4384`、FSDPTurbo（gitcode）@ `db33a840`；未合入上游的其余修正以 patch 随本仓携带（见文末「patch 清单」），本地 patch 不推送到任何仓、进官方的唯一路径是上游 PR。缺失这些 patch 时链路**不报错而是静默产出错误结果**（权重名映射失败 → rollout 输出乱码），因此 `install.sh` 末尾自检为硬性失败。

## 环境版本

| 依赖组件 | 版本 |
| :--- | :--- |
| CANN | 9.2.0 |
| PyTorch / torch_npu | 2.10.0+cpu / 2.10.0.post7 |
| verl | 官方 `07ba1a854` ＋ patch 层 |
| vLLM | 0.30.0+empty（官方 `ced6857`） |
| vLLM-Ascend | 官方 `59ebc4384`（v0.30.0）＋ patch 层 |
| FSDPTurbo | `db33a840` |
| triton_ascend | 3.6.0.post2 |
| transformers | 5.22.2 |
| flash-linear-attention（＋fla-core） | 0.5.2 |
| flash-linear-attention-npu-a5 | 26.9.1 |
| torchao / torchao_npu | 0.18.0（gitcode `Ascend/torchao-ascend`） |
| mindspeed_ops | 26.2.0（gitcode `Ascend/MindSpeed-Ops`） |

## 快速开始

```bash
git clone https://github.com/verl-project/verl-ascend-recipe.git
cd ..
source <CANN 安装路径>/ascend-toolkit/set_env.sh
bash verl-ascend-recipe/low_precision/fsdp_turbo/install.sh
```

安装的完整步骤（虚拟环境、目录布局、装后验证与注意事项）见 [install-guide.md](install-guide.md)。

## 权重下载与 quant_model_description.json 生成

1. 从 [huggingface](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) 下载权重和配置文件。

2. 生成 MXFP8 权重目录（必须用共享工具的结构感知引擎，并排除 linear_attn）：

```bash
python verl-ascend-recipe/low_precision/tool/smart_create_quant_weight_dir.py \
    /model/Qwen3.5-35B-A3B /model/Qwen3.5-35B-A3B-MXFP8 \
    --profile qwen3_5_moe --exclude_pattern '.*linear_attn\..*'
```

使用上述排除规则时，生成的 `quant_model_description.json` 应为 **360 项 `W8A8_MXFP8`**（experts 200 + shared_expert 120 + self_attn 40），**linear_attn 的 270 项全部 `FLOAT`**，其中 90 项由上述排除规则覆盖。

每层的 `experts.0.gate_proj` 和 `up_proj` 查表键继承融合权重 `experts.gate_up_proj` 的量化类型，`down_proj` 继承 `experts.down_proj`。vLLM-Ascend 为同一层的所有专家使用相同量化类型。要把某一层专家全部保留为 BF16，可追加 `--exclude_pattern '.*\.layers\.0\.mlp\.experts\.(gate_up_proj|down_proj)$'`（示例为第 0 层）。只排除其中一个投影或单个专家时，工具会在复制权重前报告冲突键。

> `--profile qwen3_5_moe` 不可省：目标 json 含索引文件中不存在的键（vLLM FusedMoE 查表用的融合专家键，由结构感知引擎按层合成），纯索引正则生成不出，且默认正则会把 768 个 MTP 专家键误纳入量化。同架构模型可直接复用该 profile；新架构需在工具中新增 profile。

## 启动训练

按实际数据/权重路径修改 `examples/Qwen3.5-35B-A3B/run_qwen3_5_35b_fsdp_turbo_mxfp8.sh`（`MODEL_PATH` 默认已指向上一步生成的 MXFP8 目录名）。训练启动前设置（**追加式**，覆盖式会丢 CANN 注入路径、致 vLLM 子进程 `No module named 'acl'`）：

```bash
export PYTHONPATH=$PWD/FSDPTurbo:$PYTHONPATH
cd verl
bash ../verl-ascend-recipe/low_precision/fsdp_turbo/examples/Qwen3.5-35B-A3B/run_qwen3_5_35b_fsdp_turbo_mxfp8.sh
```

MXFP8 启动脚本默认每节点 8 卡。用 `NDEVICES_PER_NODE` 设置卡数，`FSDP_SIZE` 和 `EP_SIZE` 默认跟随该值，也可分别覆盖。

### 可选的八卡长回复配置

在安装工作目录执行以下命令。模型和 Geo3K 数据沿用上面的目录布局，也可以通过 `MODEL_PATH`、`TRAIN_FILE` 和 `TEST_FILE` 指定。

```bash
export PYTHONPATH="$PWD/FSDPTurbo:${PYTHONPATH:-}"
bash verl-ascend-recipe/low_precision/fsdp_turbo/examples/Qwen3.5-35B-A3B/run_qwen3_5_35b_fsdp_turbo_mxfp8_optimized.sh
```

这组参数针对单机 8 卡的 Qwen3.5-35B-A3B。默认跑 20 步，不采集 profiling，不保存中间检查点。可用 `TOTAL_TRAINING_STEPS=2` 做短验证。日志默认保存在 `logs/mxfp8-<时间>/run.log`。

| 阶段 | 设置 |
| --- | --- |
| 采样 | 每步 128 个 prompt，每个采样 5 次。输入上限 2048，生成上限 6144，`ignore_eos=True`，上下文上限 8192 |
| Rollout | TP1、DP8、EP8，图模式 FULL_DECODE_ONLY，最多 320 条并发序列 |
| Actor / Ref | FSDP8、EP8、eFSDP1，CPU offload、整层重计算、通信组拆分、on-demand 低精 AllGather。Actor 梯度归约为 BF16 |
| 动态模式每卡微批上限 | Actor 28672，Ref 和 old log-prob 各 16384 个 token |

输入长度取决于数据。忽略 EOS 会改变采样和奖励分布，建议只在固定长度对照时使用。默认 `BYPASS_MODE=False`，Actor 重算 old log-prob，可查看 `training/rollout_logprobs_diff_mean` 和 `training/rollout_logprobs_diff_max`。设为 `True` 可跳过重算，两种模式的整步时间需分开比较。

默认使用动态微批。以下命令切换到固定微批，并显式关闭推理侧设备归一化（`mm_device_do_normalize=False`），便于复现实验的图像处理配置。

```bash
MICRO_BATCH_MODE=static TOTAL_TRAINING_STEPS=1 \
  bash verl-ascend-recipe/low_precision/fsdp_turbo/examples/Qwen3.5-35B-A3B/run_qwen3_5_35b_fsdp_turbo_mxfp8_optimized.sh
```

静态模式按样本数划分。每卡每步处理 128 × 5 ÷ 8 = 80 条，Actor 更新每微批 4 条，old log-prob 1 条，Ref 2 条，分别为 20、80 和 40 个微批。按最长 8192 tokens 计算，Actor 每微批最多 32768 tokens，可能超过动态模式的 28672。静态模式下调低 token 预算不会减小微批，显存不足时请切回动态模式。此入口不要求开启路由重放。

优化入口默认打开以下开关。逐项设为 `0` 可做消融实验。

| 环境变量 | 作用和边界 |
| --- | --- |
| `VERL_MXFP8_QKV_REUSE` | Actor 训练和 Ref 前向在同一次注意力调用内复用相同输入的双轴量化结果。Actor 的 old log-prob 前向不参与 |
| `VERL_MOE_PRE_H2D_CACHE` | 原生 FSDP、eFSDP1、CPU offload 下，路由专家在主权重上卡前查缓存。未命中走原路径。依赖 PyTorch 2.10 的 FSDP 内部接口 |
| `VERL_EP_LOCAL_EXPERT_EXPORT` | 按接收端实际持有的专家筛选导出。仅支持静态、完整的 8 路分配，每路连续 32 个专家。布局不支持时全量发送，RPC 失败时各 rank 一起报错 |
| `VERL_EXPERT_REFIT_INDEX` | vLLM 按专家投影名查找权重映射，无法匹配时沿用遍历逻辑 |

Actor 与 Ref 分别缓存量化权重。缓存只在单次 `forward_backward_batch` 内复用，退出即释放引用。优化入口的默认预算接近无限制，显存紧张时可设 `WEIGHT_CACHE_BYTES=536870912` 将每个引擎的缓存限制为 512 MiB，或调低 `ACTOR_MAX_TOKENS`。提前查询开关只控制查询时机，关闭后常规缓存仍可命中。

### FSDP 熵计算的编译设置

本配方默认由 Actor 重算 `old_log_probs`。训练器为该前向显式请求熵，即使 `entropy_coeff=0` 也会调用分块熵函数。FSDP 引擎从 `fsdp_config.use_torch_compile` 读取开关，开启时以 `torch.compile(..., dynamic=True)` 包装此函数。

在配方固定的 PyTorch 2.10.0、torch_npu 2.10.0.post7 和 Triton Ascend 3.6.0.post2 上，Dynamo 跟踪张量时会进入 `torch.utils._triton._device_supports_tma()`。FSDPTurbo 初始化的 NPU 兼容层将 CUDA 查询转接到 NPU。设备可用时，TMA 检查继续调用 `torch.cuda.get_device_capability()`。未设置 `TORCH_NPU_DEVICE_CAPABILITY` 时，该调用返回 `None`，随后执行 `None >= (9, 0)`，触发 `TypeError: '>=' not supported between instances of 'NoneType' and 'tuple'`。

启动脚本设置 Actor 和 Ref 的 `fsdp_config.use_torch_compile=False`，让 FSDP 熵计算使用 eager 路径。外层的 `actor.use_torch_compile` 和 `ref.use_torch_compile` 是各自的独立字段。当前 Ref 前向只计算 log-prob，vLLM 的图编译由 rollout 配置控制。

## 保存 HF 模型权重

启动脚本默认使用 `trainer.save_freq=-1`。需要导出模型时，设定保存间隔，并将 `hf_model` 加入 actor 的 `checkpoint.save_contents`。本配方默认按 BF16 导出模型参数。以下命令每 10 步为 vLLM-Ascend 导出一次 MXFP8 权重，在前述 `verl` 目录中运行。

```bash
bash ../verl-ascend-recipe/low_precision/fsdp_turbo/examples/Qwen3.5-35B-A3B/run_qwen3_5_35b_fsdp_turbo_mxfp8.sh \
  trainer.save_freq=10 \
  'actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model]' \
  actor_rollout_ref.actor.fsdp_config.hf_export_mxfp8=true
```

`hf_export_mxfp8` 默认是 `false`。开启后，导出器从 `MODEL_PATH` 读取 `quant_model_description.json`，在 checkpoint 的 `actor/huggingface/` 中保存 MXFP8 权重、逐组 scale 和同一份量化描述。标为 `FLOAT` 的参数按常规精度导出。`model`、`optimizer` 和 `extra` 分片用于恢复训练。


## patch 清单（fsdp_turbo）

`install.sh` 按依赖应用以下补丁。

| patch | 侧 | 作用 |
| :--- | :--- | :--- |
| `low_precision/patch/verl.patch` | verl（公共层） | 上游 #169 原件：R1 发送侧预量化链（PR 8511）；fsdp_turbo 与 megatron 两链路共用，先应用 |
| `low_precision/patch/vllm-ascend-attention.patch` | vllm-ascend（公共层） | attention 连续 KV（上游 #169 原件）；两链路共用 |
| `verl-fsdp-turbo.patch` | verl | FSDP rollout 权重量化、可选的 MXFP8 HF 导出、权重名映射、GDN repack 及 ModelSlim 专家查表（前置公共层 `verl.patch`） |
| `verl-mxfp8-runtime.patch` | verl | 引擎缓存、专家权重提前查询、按 EP 归属筛选导出和独立的推理绑核配置 |
| `fsdpturbo-weight-cache.patch` | FSDPTurbo | 引擎隔离的量化权重缓存和 CPU 主权重绑定 |
| `torchao-ascend-lp-ag.patch` | torchao-ascend | 单分片双向权重打包和 QKV 双轴量化复用 |
| `vllm-ep-refit.patch` | vLLM | 专家映射索引、可配置的 DP 初始化和握手超时 |

rollout 同步时由 Actor 侧 ModelSlim exporter 生成 FP8 权重和 scale，接收端加载后恢复推理布局。`_export_weight()` 沿用公共补丁中的 PR #8511 实现：直接量化输入权重，并按逻辑分组数截取 scale。
