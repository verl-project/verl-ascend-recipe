# Qwen4-35B-A3B GRPO with FSDP-Turbo R3 on Ascend

在单机 Ascend NPU 上使用 FSDP-Turbo 训练 Qwen4-35B-A3B（`qwen4_moe`），使用 vLLM-Ascend 生成回答。R3 回放推理侧选中的专家 ID，Actor 根据自身 logits 重新计算路由权重。训练与推理均使用 FP32 logits。

## Required `verl` version

[版本清单](REQUIRED_VERL.txt) 固定官方 [verl 基线 `7335a578`](https://github.com/verl-project/verl/commit/7335a578f86f561e46afd9231666cd785ef668d7)。[补丁](patch/verl.patch) 包含 [verl #9281](https://github.com/verl-project/verl/pull/9281) 在 `987d4366` 的运行时代码。启动脚本独立放在本目录，补丁中不包含脚本和上游测试。安装无需访问 PR 或个人分支。仓库根目录的 `install_verl.sh` 只安装基线，请使用本目录的 [install.sh](install.sh)。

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

## 启动训练

[安装脚本](install.sh) 只对官方 verl 基线应用运行时补丁。两个训练脚本均在本目录，直接运行对应的文件，不需要额外传入设备类型。设置 `VERL_DIR` 可指定已有的、已打补丁的 verl 根目录，默认使用 `$WORKSPACE_DIR/verl`。

| 启动脚本 | 单机 NPU | 训练 FSDP / EP / VP | 推理 TP / DP / EP / PP | 默认步数 | 默认 profiling |
| --- | ---: | --- | --- | ---: | --- |
| [run_qwen4_35b_fsdp_turbo_a3.sh](run_qwen4_35b_fsdp_turbo_a3.sh) | 16 | 16 / 16 / 16 | 2 / 2 / 4 / 1 | 1000 | 第 5 步 rollout rank 0 |
| [run_qwen4_35b_fsdp_turbo_a5.sh](run_qwen4_35b_fsdp_turbo_a5.sh) | 8 | 8 / 8 / 8 | 4 / 1 / 1 / 1 | 1 | 关闭 |

### Geo3K 数据集

A3 和 A5 默认使用 Geo3K（`hiyouga/geometry3k`）。安装后，在本目录运行 verl 的预处理脚本生成训练集和验证集，保留 `images` 字段。

```bash
mkdir -p "$HOME/data/geo3k"
python3 "${VERL_DIR:-${WORKSPACE_DIR:-$HOME/qwen4-r3}/verl}/examples/data_preprocess/geo3k.py" \
    --local_save_dir "$HOME/data/geo3k"
```

两种配置都可用环境变量覆盖以下默认路径。默认关闭评测和保存，启动时仍需提供验证集文件。

| 环境变量 | A3 / A5 默认路径 |
| --- | --- |
| `MODEL_PATH` | `$HOME/models/Qwen4-35B-A3B` |
| `TRAIN_FILE` | `$HOME/data/geo3k/train.parquet` |
| `TEST_FILE` | `$HOME/data/geo3k/test.parquet` |

`TRUST_REMOTE_CODE` 默认为 `False`。实测权重依赖自定义 tokenizer 和 processor，请先审阅并确认信任 checkpoint 中的 Python 代码，再执行 `export TRUST_REMOTE_CODE=True`。

### A3

加载 CANN 环境，确保 `ASCEND_TOOLKIT_HOME` 已设置、容器允许锁定内存，并提供 `numactl` 或 `libnuma.so.1`。启动时使用 NUMA 交错分配。下面两条命令分别检查配置和启动训练。

```bash
bash run_qwen4_35b_fsdp_turbo_a3.sh --dry-run
bash run_qwen4_35b_fsdp_turbo_a3.sh
```

只试跑 1 步并关闭采集，可执行 `PROFILE_STEP= TOTAL_TRAINING_STEPS=1 bash run_qwen4_35b_fsdp_turbo_a3.sh`。调整推理并行度时，EP 大于 1 必须等于 TP × DP。

### A5

若已激活的环境中没有配置以下依赖，可通过环境变量指定路径。FLA 算子目录优先于 vLLM-Ascend 算子目录。

- `MINDSPEED_OPS_DIR` 指向包含 `mindspeed_ops/` 的源码根目录。
- `FLA_OPP_DIR` 指向 `fla_npu/opp/vendors/fla_npu_transformer`。
- `VLLM_ASCEND_OPP_DIR` 指向 `vllm_ascend/_cann_ops_custom/vendors/custom_transformer`。

```bash
bash run_qwen4_35b_fsdp_turbo_a5.sh --dry-run
bash run_qwen4_35b_fsdp_turbo_a5.sh
```

如需跑 10 步，执行 `TOTAL_TRAINING_STEPS=10 bash run_qwen4_35b_fsdp_turbo_a5.sh`。

## 验证

两种配置每步默认 16 个 prompt，每个生成 5 条回答，输入和输出上限分别为 1024 和 2048 tokens。保持 CP=SP=1，关闭 Turbo 原生 `router_replay_plan`。PLE 分片权重按训练中的实时值逐片同步。

检查 `[Q4_HOOK]` 日志中 `old_log_prob` 和 `update_actor` 是否均报告 `gates=40` 和 `logits=torch.float32`。每步应有有效回答 token，`training/rollout_logprobs_diff_mean` 低于 0.01，`actor/old_logprobs_mismatch_count` 为 0。

本补丁面向 `qwen4_moe`。A3 和 A5 的 Geo3K 配置均做过启动参数校验。此前 A5 八卡单步使用文本数据，Geo3K 图文训练尚未实测。
