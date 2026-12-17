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
cd "$WORKSPACE_DIR/verl"
script=examples/ascend_extras/grpo_trainer/run_qwen4_35b_fsdp_turbo.sh
```

## 单机八卡 A5 文本验证

继续使用同一终端，修改路径以匹配本地数据和算子目录。权重目录需包含原始模型配置、tokenizer、processor 和 PLE 权重。即使关闭评测也要提供验证集路径。仅在审阅并信任 checkpoint 中的 Python 文件后才启用 `TRUST_REMOTE_CODE`。实测模型需要该选项才能加载自定义 Qwen4 tokenizer 和 processor。

```bash
export MODEL_PATH=/mnt/weight/Qwen4-35B-A3B
export TRAIN_FILE=/inputs/dapo-math-17k/train.jsonl
export TEST_FILE=/inputs/AIME2025/test.parquet
export PYTHONPATH="/opt/qwen4/MindSpeed-OPS${PYTHONPATH:+:$PYTHONPATH}"
fla=/usr/local/python3.12.13/lib/python3.12/site-packages/fla_npu/opp/vendors/fla_npu_transformer
custom=/opt/qwen4/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
export ASCEND_CUSTOM_OPP_PATH="$fla:$custom${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$custom/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TRUST_REMOTE_CODE=True VLLM_BATCH_INVARIANT=0 TORCH_NPU_DEVICE_CAPABILITY=8.0
unset PROFILE_STEP
args=(trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq=-1
      '+ray_kwargs.ray_init.runtime_env.env_vars.TORCH_NPU_DEVICE_CAPABILITY="8.0"')
bash "$script" a5 --dry-run "${args[@]}"
TOTAL_TRAINING_STEPS=10 bash "$script" a5 "${args[@]}"
```

使用 FSDP/EP/VP 8、推理 TP 4，每步 16 个 prompt，每个生成 5 条回答，输入和输出上限分别为 1024 和 2048 tokens。保持 CP=SP=1，关闭 Turbo 原生 `router_replay_plan`。PLE 分片权重按训练中的实时值逐片同步。

检查 `[Q4_HOOK]` 日志中 `old_log_prob` 和 `update_actor` 是否均报告 `gates=40` 和 `logits=torch.float32`。每步应有有效回答 token，`training/rollout_logprobs_diff_mean` 低于 0.01，`actor/old_logprobs_mismatch_count` 为 0。前者比较 rollout 与旧策略，后者比较 Actor 更新前与旧策略的打分。

A3 启动参数可通过 `bash "$script" a3 --dry-run` 查看，默认 16 卡、推理 TP 8。A3 仅检查了参数，未验证多模态训练或断点续训。
