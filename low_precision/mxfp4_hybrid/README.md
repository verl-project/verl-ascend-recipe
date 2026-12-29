# Ascend 950DT MXFP4 Hybrid RL Recipe（0-PTQ + RHT-32 + CX）

面向 **8 × Ascend 950DT（96 GB HBM，CANN `9.2.1`）** 的 **W4A4 / W4A8 / MXFP8 混合低比特端到端 RL（GRPO / DAPO）** 配方与性能调优实践，基于 `veRL` + `MindSpeed-Bridge` + `Megatron-Core / TE-NPU` + `vLLM-Ascend` 构建，实现 **零离线校准（0-PTQ）训推一体闭环**。

本目录同时提供 **精度优先（`H2`）** 与 **性能优先（`H3`）** 两套开箱即用 Recipe，以及单卡分钟级离线敏感层诊断工具 [`tool/mxfp4_layer_diag/`](tool/mxfp4_layer_diag_README.md)。

---

## 一、精度优先（`H2`）与性能优先（`H3`）双档总览

| 维度 | 精度优先档（`H2` · `*_acc.sh`） | 性能优先档（`H3` · `*_perf.sh`） |
| :--- | :--- | :--- |
| **定位** | 精度严格对齐/反超 BF16、长程稳健收敛 | 最大化 4-bit 算力占比与长序列吞吐 |
| **MoE 4-bit 算力占比** | **`62.0%`**（`gate_up_proj`） | **`89.8%`**（`gate_up_proj` + 36/40 层 `down_proj`） |
| **前向 `gate_up_proj`** | **W4A4 (MXFP4) + RHT-32 + CX (`scale_alg=2`)** | **W4A4 (MXFP4) + RHT-32 + CX (`scale_alg=2`)** |
| **前向 `down_proj`** | **MXFP8**（敏感层 BF16 回退） | **W4A8 (`FRACTAL_NZ_C0_16`) + RHT-32 + CX**（敏感层 BF16 回退） |
| **反向 `dgrad` / `wgrad`** | 统一 **MXFP8**（K 轴不开 RHT） | 统一 **MXFP8**（K 轴不开 RHT） |
| **Attention / GDN / Router / LM Head** | `BF16`（小 M Decode 更快且无数值风险） | `BF16` |
| **敏感层保护** | 35B：`L1,2,5,6`；30B：`L0,1,3`（由离线工具自动导出） | 同左（超长训 150–200+ 步可按诊断追加尾层 `L39`） |
| **Rollout 并行拓扑 & 权重显存** | **`DP=8 / TP=1 / EP=1`**，权重 **`22.5 GiB`**（vs BF16 `64.6 GiB`） | **`DP=8 / TP=1 / EP=1`**，权重 **`18.9 GiB`** |
| **Qwen3.5-35B-A3B 20K RL（S75）** | AIME 均值 **`77.19%`**（**`+0.78 pp`** vs BF16 `76.41%`）<br>均步时 `496.5 s`（`+18.8%` vs BF16 TP=8）；同口径 S2 吞吐 **`+10%`** vs 最强 BF16 `TP=2/EP=1` | AIME 均值 **`76.25%`**（`-0.16 pp`，精度基本持平）<br>均步时 `465.1 s`（`+26.8%` vs BF16 TP=8）；同口径 S2 吞吐 **`+13%`** vs 最强 BF16 `TP=2/EP=1` |
| **Qwen3-30B-A3B DAPO 8K（S200）** | 20K AIME 均值 **`70.36%`**（**`+1.04 pp`** vs 同预算 BF16 `69.32%`） | `H3+` 20K AIME 均值 **`70.47%`**（**全场 #1，`+1.15 pp`** vs BF16） |

### 逐层精度与 RHT-32 + CX 架构

<img src="assets/arch_mxfp4_hybrid.png" alt="MXFP4 Hybrid Layer Architecture" width="100%">

### 实测收敛曲线与显存/拓扑吞吐汇总

<img src="assets/results_35b_30b.png" alt="Qwen3.5-35B and Qwen3-30B Results" width="100%">

---

## 二、端到端性能调优要点（将低比特显存优势转化为真实吞吐）

本配方不仅包含混合量化配置，还整合了在 8 × Ascend 950DT 上实测闭环的 **6 项端到端性能与显存调优**：

1. **打破 BF16 `TP=1` 同步期显存墙，解锁零 TP 通信 Rollout（`DP=8 / TP=1 / EP=1`）**
   - 即使开启 vLLM `sleep(level=2)`，BF16 `TP=1` 在权重同步第一步 `resume(tags=["weights"])` 仍须一次性映射 `64.56 GiB` 权重回 HBM，叠加 Runtime (`7.1 GiB`) + Megatron Actor (`19.59 GiB`) + IPC Bucket (`1.0 GiB`) = **`92.3 GiB > 91.75 GiB`**，仅余 `502 MiB` 必然 OOM。
   - `H2` / `H3` 将单卡 Rollout 权重压至 **`22.5 GiB` / `18.9 GiB`**，安全跨过同步峰值，直接在单机 8 卡跑通 `DP=8 / TP=1 / EP=1`，彻底消除 Rollout 侧 TP 通信。
2. **ACLGraph 捕获档位与并发数对齐（防静默退化 Eager）**
   - `cudagraph_capture_sizes` 必须覆盖 `min(max_num_seqs, seqs_per_dp_replica)`：`DP=8 / TP=1` 下 `max_num_seqs=32` 对应 `[1,2,4,8,16,32]`；若切换至 `DP=4`（每副本 64 条）必须包含 `64`，否则 vLLM-Ascend 会静默退回 Eager Decode（吞吐跌 3×）。
3. **权重同步出口离线批量旋转 + 零拷贝原位重载**
   - 在 Actor → Rollout 同步出口按层批量执行 `W @ H_32` 离线旋转与动态量化，打包进 `1024 MB` IPC Bucket（`MXFP8_SYNC_OPT_MODE=ep_local_batched`）；Rollout 端通过 [`patches/verl_mxfp4_mxfp8_reload.diff`](patches/verl_mxfp4_mxfp8_reload.diff) 保持 live tensor `.data_ptr()` 不变，兼容 ACLGraph 且推理侧权重零旋转开销。
4. **低开销 Pre-Permute RHT-32（全链路净税仅 `~1.1%`）**
   - Rollout 侧在 MoE Top-8 Permute 前对 `[B, H]` 仅做一次 `apply_rht(..., 32)`（减少 **8×** 旋转行数且 ACLGraph 可捕获）；训推统一将两块 $H_{32}$ 拼为 `64×64` 块对角矩阵走 `torch.mm` 加速。在 Qwen3.5-35B 20K 真机 A/B 消融（S2–S9 均值）中，开/关 RHT 的端到端吞吐差仅 **`-1.09%`**。
5. **训练侧显存与长序列稳态优化**
   - `TE_DISABLE_FP8_WEIGHT_CACHE=1`：关闭 TE 双轴权重缓存，无损释放 `3.4–9.75 GiB` 并消除高水位分配器抖动；
   - `resume_oom_fix_hook.py`：反向期间延迟加载 Optimizer 状态 + `CKP_STREAMING_DIRECT=1`（128 MiB 流式 `fdatasync + posix_fadvise` 直写防脏页 OOM）+ Qwen3.5 `chunk_gated_delta_rule` NPU 反向数值修复；
   - `HCCL_AG_CHUNK_MB=64`：在 950DT 上将超过 64 MB 的大 AllGather 自动切片，避免掉入低速通道。
6. **单卡分钟级离线敏感层诊断（`tool/mxfp4_layer_diag`）**
   - 换用任意新 MoE 模型时，单卡 6–8 分钟零训练盲测 SQNR + 单点 KL，自动产出 `W4A4_HYBRID_DOWN_BF16_LAYERS`，避免人工反复试错。

### 7 拓扑 BF16 真机对照实测（Qwen3.5-35B-A3B 20K，8× 950DT）

| 方案与 Rollout 拓扑 | 单卡 Rollout 权重 | 可运行状态 | Step 2 步时 | Token 归一化吞吐 | 相对最强 BF16 (`TP=2/EP=1`) |
| :--- | ---: | :--- | ---: | ---: | ---: |
| `BF16` `TP=1 / EP=1` (`DP=8`) | `64.6 GiB` | **OOM**（同步窗余 `502 MiB`） | — | — | 无法启动 |
| `BF16` `TP=4 / EP=4` | `17.2 GiB` | `EL0004` 算子报错 | — | — | 无法启动 |
| `BF16` `TP=8 / EP=8`（开箱默认） | `8.9 GiB` | 可跑 | `943 s` | `648 tok/s` | `-20.8%` |
| `BF16` `DP=8 / TP=1 / EP=8` | `10.1 GiB` | 可跑 | `906 s` *(S1)* | — | 跨卡 AllToAll 偏慢 |
| `BF16` `DP=4 / TP=2 / EP=8` | `10.1 GiB` | 可跑 | `928 s` *(S1)* | — | 跨卡 AllToAll 偏慢 |
| `BF16` `TP=2 / EP=2` | `32.9 GiB` | 可跑 | `784–792 s` | `775 tok/s` | `-5.3%` |
| **`BF16` `TP=2 / EP=1`（BF16 最强拓扑）** | `32.9 GiB` | 可跑 | `751 s` | **`818 tok/s`** | **基线** |
| **`H2` 精度优先 (`DP=8 / TP=1 / EP=1`)** | **`22.5 GiB`** | 75 步闭环 | **`689 s`** | **`897 tok/s`** | **`+10%`** |
| **`H3` 性能优先 (`DP=8 / TP=1 / EP=1`)** | **`18.9 GiB`** | 75 步闭环 | **`669 s`** | **`927 tok/s`** | **`+13%`** |

---

## 三、环境版本与 Required `verl` version

完整 `verl` 版本锁定见 [`REQUIRED_VERL.txt`](REQUIRED_VERL.txt)（可使用仓库根目录 `./install_verl.sh --recipe low_precision/mxfp4_hybrid --show` 查看）。

| 组件 | 已验证版本 |
| :--- | :--- |
| 硬件 | 8 × Ascend 950DT（96 GB HBM，`aarch64`） |
| CANN | `9.2.1` |
| Python / PyTorch / `torch_npu` | `3.12` / `2.10.0` / `2.10.0.post7` |
| `verl` | `d831e7e4` + [`patches/verl_mxfp4_mxfp8_reload.diff`](patches/verl_mxfp4_mxfp8_reload.diff) |
| `TransformerEngineNPU` | `2.17.1` (`e4139353`) |
| `Megatron-LM` / `MindSpeed` / `MindSpeed-Bridge` | `0.18.2` (`571370c8`) / `0.18.0` / `0.5.0` |
| `vLLM` / `vLLM-Ascend` | `0.30.0` (`ced6857a`) / `0.30.1.dev60` (`c85f2c0d2`) |

> **上游合入说明**：当前 `hooks/` 与 `patches/verl_mxfp4_mxfp8_reload.diff` 是使上述版本组合开箱跑通混合 4-bit 闭环的最小化运行时层；随着对应特性合入上游 `MindSpeed / TE-NPU`、`MindSpeed-Bridge`、`vLLM-Ascend` 与 `veRL`，本配方将逐步移除对应 hook/patch。

---

## 四、快速开始

### 1. 应用唯一一处 `verl` 零拷贝重载补丁
```bash
VERL_DIR=/path/to/verl bash low_precision/mxfp4_hybrid/install.sh
```

### 2. （换新模型时可选）单卡 6 分钟自动诊断敏感层
```bash
PYTHONPATH=low_precision/mxfp4_hybrid/tool:${PYTHONPATH:-} \
python3 -m mxfp4_layer_diag \
  --model /model/Qwen3.5-35B-A3B \
  --device npu:0 \
  --output ./diag_out
# 自动生成 ./diag_out/recommended_env.sh（含 W4A4_HYBRID_DOWN_BF16_LAYERS）
```
详细参数见 [`tool/mxfp4_layer_diag_README.md`](tool/mxfp4_layer_diag_README.md)。

### 3. 启动 8 卡端到端训练（精度优先 / 性能优先）

#### Qwen3.5-35B-A3B（20K RL）
```bash
# 精度优先档 (H2: 62.0% 4-bit, AIME +0.78 pp vs BF16, S2 吞吐 +10% vs 最强 BF16 TP=2)
MODEL_PATH=/model/Qwen3.5-35B-A3B \
TRAIN_FILE=/data/dapo/train.parquet \
VAL_FILE=/data/dapo/val.parquet \
bash low_precision/mxfp4_hybrid/examples/Qwen3.5-35B-A3B/run_qwen3_5_35b_mxfp4_acc.sh

# 性能优先档 (H3: 89.8% 4-bit, AIME -0.16 pp vs BF16, S2 吞吐 +13% vs 最强 BF16 TP=2)
MODEL_PATH=/model/Qwen3.5-35B-A3B \
TRAIN_FILE=/data/dapo/train.parquet \
VAL_FILE=/data/dapo/val.parquet \
bash low_precision/mxfp4_hybrid/examples/Qwen3.5-35B-A3B/run_qwen3_5_35b_mxfp4_perf.sh
```

#### Qwen3-30B-A3B（DAPO 8K RL）
```bash
# 精度优先档 (H2)
MODEL_PATH=/model/Qwen3-30B-A3B \
TRAIN_FILE=/data/dapo/train.parquet \
VAL_FILE=/data/dapo/val.parquet \
bash low_precision/mxfp4_hybrid/examples/Qwen3-30B-A3B/run_qwen3_30b_mxfp4_acc.sh

# 性能优先档 (H3+: W4A8 down_proj + block24 recompute)
MODEL_PATH=/model/Qwen3-30B-A3B \
TRAIN_FILE=/data/dapo/train.parquet \
VAL_FILE=/data/dapo/val.parquet \
bash low_precision/mxfp4_hybrid/examples/Qwen3-30B-A3B/run_qwen3_30b_mxfp4_perf.sh
```

所有启动脚本均支持在命令行末尾直接追加任意 Hydra 覆盖参数（例如 `trainer.total_training_steps=10 trainer.save_freq=-1` 用于快速冒烟验证），并自动调用 [`tool/build_rollout_hybrid_config.py`](tool/build_rollout_hybrid_config.py) 生成 `ROLLOUT_HYBRID.json`。
