# DeepSeek V4 Flash Vision on Ascend

更新日期：2026-12-11。

支持 **43 层、256 routed experts 的完整 BF16 DeepSeek V4 Flash Vision 模型**，使用 Megatron / MindSpeed-Bridge 训练、vLLM-Ascend Rollout，在四机、64 个逻辑 NPU 上运行 GRPO。

## 支持的功能

| 功能 | 内容 |
| --- | --- |
| 多模态 | Vision 模型、图片预处理、processor、图片占位符及 EOS 处理 |
| 全量模型训练 | Actor TP1 / PP4 / DP16 / EP16，Rollout TP8 / DP8 / EP64 |
| 训推一致性 | wo_b 的 FP32 TP 累加、projection 与 C4 metadata / indexer 对齐；保留数值和 nonfinite 断言 |
| V1 Graph / Eager | 启动时选择；Graph 使用 FULL_DECODE_ONLY，捕获尺寸 `[2,4,8,16]`，5/6/7 优先选择 Graph8 |
| RL 生命周期 | Rollout → sleep → logprob → Actor update → 权重同步 → wake → 更新后 Graph replay |
| 内存管理 | CaMem 分块卸载、pageable CPU 参数备份、参数和优化器 offload |

完整模型的四机 Graph 路径已完成四个真实 RL step，每步整体 Probability MAE 均小于 0.01，并在前三次权重更新后的下一轮推理观察到真实 Graph replay。该结论针对整体响应 token；首响应 token 子集的数值差异仍需单独定位。

脚本使用 **Native Actor Attention**。补丁保留可选 TND 源码，但 TND 的首 token 数值及更新后下一轮 decode 验收尚未完成，脚本默认关闭 TND。

## 文件与补丁

```text
README.md
run.sh
patch/
  manifest.json
  verl.patch
  mindspeed-bridge.patch
  vllm.patch
  vllm-ascend.patch
  megatron-lm.patch
  megatron-bridge.patch
  transformer-engine-npu.patch
  transfer-queue.patch
  processor.patch
  bootstrap.patch
  ops-transformer.patch
```

**每个依赖一份补丁**，分别在对应仓库根目录应用，然后运行同一个 `run.sh`。[manifest](patch/manifest.json) 列出每个补丁的文件名、SHA256、目标目录、源码基线 commit、修改文件数和功能。各依赖的补丁已经包含其所需的模型支持、训推一致性、Graph、权重同步和内存修复。

例如，`verl.patch` 只修改 verl，`mindspeed-bridge.patch` 只修改 MindSpeed-Bridge。`bootstrap.patch` 和 `processor.patch` 用于新增的辅助目录；`ops-transformer.patch` 保留可选 TND 算子源码，默认启动不启用 TND。

## 环境准备

以下为配套环境版本；源码以 manifest 中的 commit 为准。需提前准备匹配的依赖和编译扩展，补丁不包含容器镜像、二进制算子、模型权重和数据。

| 组件 | 版本 / 要求 |
| --- | --- |
| 硬件 | Linux ARM64 / Atlas A3，四机，每机 16 个逻辑 NPU，每逻辑 NPU 64 GiB HBM |
| Python / Driver | 3.12.16 / 26.2.rc1 |
| CANN / ATB | 9.2.1 / 9.2.1 |
| torch / torch_npu | 2.10.0+cpu / 2.10.0.post7 |
| verl | 源码基线 `b151d444f4a7ebd9ed54cdbf0242ff572b9d7424` |
| vLLM / vLLM-Ascend | 0.30.0 版本元数据；使用 manifest 中的源码基线 |
| MindSpeed / MindSpeed-Bridge | 0.18.0 / 0.5.0 |
| Megatron Core / Bridge | 0.18.0 / 0.5.0 |
| TransformerEngine NPU | 2.17.1 版本元数据；使用 manifest 中的源码基线及匹配扩展 |
| Transformers / Ray / TensorDict | 5.10.0 / 2.48.0 / 0.10.0 |
| Triton Ascend / flash-linear-attention | 3.6.0.post2 / 0.5.2 |

四台机器使用相同的源码、安装环境和绝对路径。按照 manifest 的 `directory` 在工作目录中准备各仓库，并 checkout 到对应的 `base_commit`，保持待修改文件干净。`base_commit=null` 的 `bootstrap` 和 `processor` 是补丁新增目录。

使用源码安装的组件需对应这些目录；`run.sh` 会设置源码的 `PYTHONPATH`。C/C++ 扩展仍需在匹配环境中安装或构建。默认 Native 路径不启用 TND vendor；可选 TND 源码的构建和验收独立进行。

## 应用补丁

在每个节点上 source CANN，并在 manifest 指定的各依赖目录中应用对应补丁。以下路径均为部署占位路径，请替换为实际位置：

```bash
source /usr/local/Ascend/cann-9.2.1/set_env.sh
export DSV4_WORKSPACE=/workspace/dsv4-vision
export RECIPE=/path/to/verl-ascend-recipe/DeepSeek-V4-Flash-Vision
set -e
components=(verl mindspeed-bridge vllm vllm-ascend megatron-lm megatron-bridge
            transformer-engine-npu transfer-queue processor bootstrap ops-transformer)
mkdir -p "$DSV4_WORKSPACE/processor" "$DSV4_WORKSPACE/bootstrap"

# 先检查所有补丁，再逐仓库应用
for component in "${components[@]}"; do
  git -C "$DSV4_WORKSPACE/$component" apply --check "$RECIPE/patch/$component.patch"
done
for component in "${components[@]}"; do
  git -C "$DSV4_WORKSPACE/$component" apply "$RECIPE/patch/$component.patch"
done
```

每个补丁的文件路径均相对于其目标目录，例如 `git -C "$DSV4_WORKSPACE/verl" apply "$RECIPE/patch/verl.patch"`。共享源码只需应用一次；独立源码目录需逐节点应用。`processor.patch` 包含三个 Python 文件，还需补齐 checkpoint 对应的 tokenizer 和 processor 配置，形成可加载的完整 processor 目录。

准备完整 BF16 模型，以及 verl 格式的 CountBenchQA `train.parquet`、`val.parquet`，包含 `prompt`、`images`、`reward_model.ground_truth`。补丁包含 CountBenchQA 的整数答案 reward；缺少真实标签会报错，不会自动填充标签。

## 启动四机 RL

在启动 Ray 前，四台机器均需 source CANN，激活相同 Python 环境，并按网络设置 HCCL / Gloo 网卡。准备专用 Ray 集群：

```bash
# 头节点：HEAD_IP 替换为实际头节点 IP
ray start --head --node-ip-address="$HEAD_IP" --port=6379 \
  --num-gpus=0 --resources='{"NPU":16}'

# 其余三个节点：NODE_IP 替换为各自 IP
ray start --address="$HEAD_IP:6379" --node-ip-address="$NODE_IP" \
  --num-gpus=0 --resources='{"NPU":16}'
```

然后在头节点运行：

```bash
export DSV4_WORKSPACE=/workspace/dsv4-vision
export RECIPE=/path/to/verl-ascend-recipe/DeepSeek-V4-Flash-Vision
export MODEL_PATH=/models/DeepSeek-V4-Flash-Vision-Exp-bf16
export DSV4_PROCESSOR_DIR="$DSV4_WORKSPACE/processor"
export DATA_DIR=/datasets/countbenchqa
export DSV4_PERF_DIR=/logs/deepseek-v4-vision/my-run

# Graph（默认）
ROLLOUT_ENFORCE_EAGER=False bash "$RECIPE/run.sh"

# 若需 Eager，另一次启动时设置 ROLLOUT_ENFORCE_EAGER=True
```

`DSV4_PERF_DIR` 是日志目录占位配置，脚本会创建目录并传给 Ray worker；该路径在每个节点上都必须可写，也可以使用共享日志挂载。其他模型、数据、processor 和源码路径必须在所有节点上可用。

默认运行 3 step，`train_batch_size=64`、`rollout.n=8`，即每批 64 个 prompt、512 条采样轨迹；prompt / response 上限均为 1024，正常 EOS，不保存 checkpoint。可通过脚本末尾的配置覆盖，例如 `bash "$RECIPE/run.sh" trainer.total_training_steps=100`。Graph / Eager 模式必须在引擎初始化前选择，不支持在运行中的引擎上切换。
