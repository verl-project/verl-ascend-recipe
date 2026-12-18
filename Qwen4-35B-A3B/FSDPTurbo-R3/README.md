# Qwen4-35B-A3B GRPO with FSDP-Turbo R3 on Ascend

在单机 Ascend NPU 上使用 FSDP-Turbo 训练 Qwen4-35B-A3B（`qwen4_moe`），使用 vLLM-Ascend 生成回答。R3 回放推理侧选中的专家 ID，Actor 根据自身 logits 重新计算路由权重。训练与推理均使用 FP32 logits。

## Required `verl` version

[版本清单](REQUIRED_VERL.txt) 固定官方 [verl 基线 `7335a578`](https://github.com/verl-project/verl/commit/7335a578f86f561e46afd9231666cd785ef668d7)。[补丁](patch/verl.patch) 包含 [verl #9281](https://github.com/verl-project/verl/pull/9281) 在 `987d4366` 的运行时代码和原始启动脚本，排除上游测试。安装无需访问 PR 或个人分支。仓库根目录的 `install_verl.sh` 只安装基线，请使用本目录的 [install.sh](install.sh)。

## A5 环境

先在独立 Python 环境中配置好 Ascend 训练和推理依赖，加载 CANN、ATB 和自定义算子环境。以下是八卡 Ascend 950DT 文本 GRPO 验证所用版本。三个框架均使用官方仓库提交，无需额外补丁。

| 组件 | 版本 |
| --- | --- |
| Python / CANN | 3.12.13 / 9.3.0.P253 |
| PyTorch / torch-npu | 2.13.0+cpu / 2.13.0.post1 |
| Transformers / Ray | 5.26.0 / 2.48.0 |
| FSDPTurbo | [fa2310c4](https://gitcode.com/Ascend/FSDPTurbo/commit/fa2310c48077e425399a7be3e2b2d019c2305596) |
| vLLM | [ebf0f0c0](https://github.com/vllm-project/vllm/commit/ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71) |
| vLLM-Ascend | [0ec97ef2](https://github.com/vllm-project/vllm-ascend/commit/0ec97ef2e43158ee11ea6c9a0308ef8962e7d41b) |
| Triton-Ascend / flash-linear-attention-npu-a5 | 3.6.0.post2 / 26.11.0.dev20261126+7b0b1b7 |
| MindSpeed-OPS | [ad91dee6](https://gitcode.com/Ascend/MindSpeed-OPS/commit/ad91dee6f8cb639a0a2bb13a0844bf7d81f4bca9) 的 Python 源码，供 AscendC GDN 使用 |

## 安装

在本目录执行。脚本在 `$WORKSPACE_DIR/verl` 创建新目录，校验补丁应用后的 Git tree，再以 editable 模式安装 verl。已有同名目录时退出。使用 `--prepare-only` 可只恢复代码。安装使用 `--no-deps --no-build-isolation`，需事先安装 pip、setuptools、wheel 和运行依赖。

```bash
export WORKSPACE_DIR="$HOME/qwen4-r3"
bash install.sh
```

## 单机八卡 A5 文本验证

在本目录运行 [run_qwen4_a5.sh](run_qwen4_a5.sh)。脚本调用补丁中的 A5 训练入口，默认跑 1 步，关闭评测、保存和 profiling。安装在其他位置时，设置 `VERL_DIR` 指向打好补丁的 verl 根目录。

脚本默认从以下位置读取权重和数据。路径不同时请用对应环境变量指定绝对路径。即使关闭评测也要提供验证集文件。

| 环境变量 | 默认路径 |
| --- | --- |
| `MODEL_PATH` | `$HOME/models/Qwen4-35B-A3B` |
| `TRAIN_FILE` | `$HOME/data/dapo-math-17k/train.jsonl` |
| `TEST_FILE` | `$HOME/data/AIME2025/test.parquet` |

若当前环境未配置 MindSpeed-OPS 和自定义算子，请设置下列变量。脚本会保留已有环境变量，并将 FLA 算子目录放在 vLLM-Ascend 算子目录之前。

- `MINDSPEED_OPS_DIR` 指向包含 `mindspeed_ops/` 的源码根目录。
- `FLA_OPP_DIR` 指向 `fla_npu/opp/vendors/fla_npu_transformer`。
- `VLLM_ASCEND_OPP_DIR` 指向 `vllm_ascend/_cann_ops_custom/vendors/custom_transformer`。

`TRUST_REMOTE_CODE` 默认为 `False`。实测权重需要自定义 tokenizer 和 processor。请先审阅并确认信任该 checkpoint 的 Python 代码，再执行 `export TRUST_REMOTE_CODE=True`。

```bash
bash run_qwen4_a5.sh --dry-run
bash run_qwen4_a5.sh
```

如需跑 10 步，执行 `TOTAL_TRAINING_STEPS=10 bash run_qwen4_a5.sh`。

使用 FSDP/EP/VP 8、推理 TP 4，每步 16 个 prompt，每个生成 5 条回答，输入和输出上限分别为 1024 和 2048 tokens。保持 CP=SP=1，关闭 Turbo 原生 `router_replay_plan`。PLE 分片权重按训练中的实时值逐片同步。

检查 `[Q4_HOOK]` 日志中 `old_log_prob` 和 `update_actor` 是否均报告 `gates=40` 和 `logits=torch.float32`。每步应有有效回答 token，`training/rollout_logprobs_diff_mean` 低于 0.01，`actor/old_logprobs_mismatch_count` 为 0。前者比较 rollout 与旧策略，后者比较 Actor 更新前与旧策略的打分。

A3 启动参数可通过 `bash "$WORKSPACE_DIR/verl/examples/ascend_extras/grpo_trainer/run_qwen4_35b_fsdp_turbo.sh" a3 --dry-run` 查看，默认 16 卡、推理 TP 8。A3 仅检查了参数，未验证多模态训练或断点续训。
