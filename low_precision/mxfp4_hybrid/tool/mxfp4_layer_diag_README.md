# `mxfp4-layer-diag` — 通用离线低比特量化敏感层 & 回退层自动诊断工具

面向 **Ascend 950DT（`npu_dynamic_mx_quant` + `RHT=32` + `CX` 算法）** 设计的**免训练、跨架构**离线量化诊断工具，同时提供比特精确的 PyTorch CPU/CUDA 参考实现。

只需给定任意 HuggingFace 模型（Dense / MoE / Hybrid GDN+Attn / VLM）和少量无标注 Prompt（内置 16 条数学/推理/代码题，或传入 `.parquet/.jsonl/.txt`），单卡 3–5 分钟即可自动定位需要回退 BF16 的敏感层（如 `DOWN_BF16_LAYERS`）并输出可直接接入 `veRL` 训练与推理的环境变量配置。

---

## 核心诊断三阶段

1. **Stage 0 — 模型无关自动拓扑发现**：自动识别 Dense MLP、标准 HF MoE（Qwen3-30B / DeepSeek-V3 / Mixtral）、3D 融合参数 MoE（Qwen3.5-35B-A3B）、Hybrid GDN + Full Attention 及 VLM 包装器。
2. **Stage 1 — 单次前向离群与算子级 SQNR 画像（~15s）**：在一次 BF16 前向中同步缓存 Teacher Logits，并统计每层 `gate_up_proj` 与 `down_proj`（SwiGLU 输出）的激活峰值比（`Max/RMS`）、峰度、通道能量集中度及真硬件 `MXFP4` vs `RHT=32 + CX` vs `MXFP8` 的 SQNR。
3. **Stage 2 — 逐层因果单点扰动 & 整网配方对决（~2–4 min）**：
   - 逐层单独量化该层 `down_proj`（`W4A4` / `W4A8`）与 `gate_up_proj`（`W4A4`），量化对整网最终 Logits 的真实 **KL 散度**与 **Top-1 翻转率**；
   - 基于稳健中位数绝对偏差（`MAD z-score`）+ 预算上限（默认 `≤ 12.5%` 层数）自动筛选 `DOWN_BF16_LAYERS` 与 `FULL_FP8_LAYERS`；
   - 自动运行整网 6 组配方对决（`Naive MXFP4` → `Full W4A4+RHT+CX` → `W4A4+AutoFallback` → `Auto H3` → `Auto H2` → `All-MXFP8 Floor`），给出最优方案建议。

---

## 快速使用（Ascend 950DT）

```bash
# 1. 诊断 Qwen3.5-35B-A3B（默认 RHT=32 + CX，单卡 91.75 GiB 可直接装下）
python3 -m mxfp4_layer_diag \
  --model /model/Qwen3.5-35B-A3B \
  --dataset /data/aime-2024.parquet \
  --num-prompts 8 --max-seq-len 256 \
  --device npu:0 --output ./diag_q35b

# 2. 诊断 Qwen3-30B-A3B
python3 -m mxfp4_layer_diag \
  --model /model/Qwen3-30B-A3B \
  --num-prompts 8 --max-seq-len 256 \
  --device npu:0 --output ./diag_q30b

# 3. 超大模型（如 >70B，自动多卡分片）
python3 -m mxfp4_layer_diag \
  --model /model/Your-Large-MoE \
  --device auto --output ./diag_large

# 4. 极速模式（仅 Stage 1 离群/SQNR 画像 + Shootout，~30 秒出结果）
python3 -m mxfp4_layer_diag \
  --model /model/Qwen3.5-35B-A3B \
  --fast-profile-only --output ./diag_fast
```

## 产物清单
- `diagnosis_report.html`：独立可视化 HTML 报告（全层精度分布条带、逐层 KL 柱状图、整网配方对决表、逐层指标明细）。
- `recommended_env.sh`：可直接 `source` 的环境变量配置（`W4A4_HYBRID_RHT=32`、`W4A4_MX_SCALE_ALG=2` [CX]、`W4A4_HYBRID_DOWN_PREC`、`W4A4_HYBRID_DOWN_BF16_LAYERS` 等）。
- `diagnosis_report.json`：完整结构化 JSON 数据，便于自动化 CI / 批量模型对比。
