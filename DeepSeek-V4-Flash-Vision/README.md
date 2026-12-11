# DeepSeek V4 Flash Vision on Ascend

2026-12-11 更新。

本 recipe 在四台 Atlas A3（64 个逻辑 NPU）上运行 **DeepSeek V4 Flash Vision 全量 BF16 模型**的 GRPO。模型有 43 层、256 个 routed experts。Actor 使用 TP1 / PP4 / DP16 / EP16、CP1、原生 Attention 和 THD 输入，Rollout 使用 vLLM V1、TP8 / DP8 / EP64。启动时通过 `ROLLOUT_ENFORCE_EAGER` 选择 Graph 或 Eager。Graph 使用 `FULL_DECODE_ONLY` 和捕获尺寸 `[2,4,8,16]`，实际执行尺寸由各 rank 的工作量和通信组协商决定。

## 补丁和依赖

| 补丁 | 负责的功能 |
| --- | --- |
| `vllm-ascend.patch` | 图像块完整 prefill、视觉计算、wo_b 的 FP32 TP 求和、小行数 BF16 projection、C4 缓存页、V1 Graph 的 EP 模式协商、CaMem 分块卸载、专家权重重载和 Graph 参数布局校验 |
| `mindspeed-bridge.patch` | 将 processor 特征转换为 Actor 图像输入，处理视觉 Attention 窗口和 ViT 计算，加载视觉路由 bias，并在 Actor 重计算时恢复对应 micro-batch 的路由 token IDs。打包序列的位置、CP 的 KV 通信和 PP stage 形状使用上游实现 |
| `verl.patch` | 选择 Vision processor 和 Continuous Token builder，保留图片占位符和 EOS，接入 Actor、pageable 参数备份以及 Rollout 权重同步。在有效响应 token 上检查 Actor/Rollout 的 Probability MAE 小于 0.01 且数值有限 |
| `transformer-engine-npu.patch` | 单个文件的零 token 修复。EP 分发可能使本地专家收到空输入。空 GEMM 返回形状正确的空输出，零贡献的权重梯度跳过底层 NPU 算子 |

vLLM、Megatron Core、Megatron Bridge 和 TransferQueue 使用原仓源码。每个依赖的 commit、补丁 SHA256 和 processor 文件校验值见 [manifest](patch/manifest.json)。

| 组件 | 版本 / 要求 |
| --- | --- |
| 硬件 | Linux ARM64 / Atlas A3，四机，每机 16 个逻辑 NPU，每逻辑 NPU 64 GiB HBM |
| Python / Driver | 3.12.16 / 26.2.rc1 |
| CANN / ATB | 9.2.1 / 9.2.1 |
| torch / torch_npu | 2.10.0+cpu / 2.10.0.post7 |
| verl | 源码基线 `b151d444f4a7ebd9ed54cdbf0242ff572b9d7424` |
| vLLM / vLLM-Ascend | 0.30.0 版本元数据；使用 manifest 中的源码基线 |
| MindSpeed / MindSpeed-Bridge | 0.18.0 / 0.5.0；Bridge 分支 `26.3.0_v0.5.0`，固定提交 `626fd9220ad09e51babcd2f3b1306af394f3fed1`。[上游提交](https://gitcode.com/Ascend/MindSpeed-Bridge/commit/626fd9220ad09e51babcd2f3b1306af394f3fed1) |
| Megatron Core / Bridge | 0.18.0 / 0.5.0 |
| TransformerEngine NPU | 2.17.1 版本元数据；使用 manifest 中的源码基线及匹配扩展 |
| Transformers / Ray / TensorDict | 5.10.0 / 2.48.0 / 0.10.0 |
| Triton Ascend / flash-linear-attention | 3.6.0.post2 / 0.5.2 |

## 准备与应用

在四个节点上使用相同的源码路径、Python 环境和编译扩展。将各仓库放在 `DSV4_WORKSPACE` 下，根据 manifest 中的 `base_commit` 或 `unpatched_dependencies` 检出对应版本。在共享源码目录上只需应用一次。以下目录均可替换。

```bash
source /usr/local/Ascend/cann-9.2.1/set_env.sh
export DSV4_WORKSPACE=/workspace/dsv4-vision
export RECIPE=/path/to/verl-ascend-recipe/DeepSeek-V4-Flash-Vision
set -e
components=(vllm-ascend mindspeed-bridge verl transformer-engine-npu)
for component in "${components[@]}"; do
    git -C "$DSV4_WORKSPACE/$component" apply --check "$RECIPE/patch/$component.patch"
done
for component in "${components[@]}"; do
    git -C "$DSV4_WORKSPACE/$component" apply "$RECIPE/patch/$component.patch"
done
```

准备完整 BF16 权重、对应的 tokenizer 配置和配套的 `DeepseekV4Processor`。模型侧三个文件 `processing_deepseek_v4.py`、`image_processor.py`、`encoding_dsv4.py` 需放在同一目录，默认读取 `MODEL_PATH`，也可通过 `DSV4_PROCESSOR_DIR` 指向单独的目录。如果权重分发包缺少这些文件，可将固定版本的 processor 补丁下载到本地，在空 processor 目录中执行 `git apply /绝对路径/processor.patch`，并按 manifest 核对三个文件。只从可信来源加载 processor。[配套 processor 源码](https://raw.githubusercontent.com/verl-project/verl-ascend-recipe/80fc923513f0e7c27dcc1f6a8cd3435ec0c5bc3c/DeepSeek-V4-Flash-Vision/patch/processor.patch)

示例数据为 CountBenchQA，使用 verl 格式的 `train.parquet` 和 `val.parquet`，须包含 `prompt`、`images` 和 `reward_model.ground_truth`。训练脚本使用同目录的整数答案评分函数。[CountBenchQA reward](countbenchqa_reward.py)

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
# 若 processor 与权重分开存放，设置 DSV4_PROCESSOR_DIR=/models/DeepSeek-V4-Processor
export DATA_DIR=/datasets/countbenchqa
export DSV4_PERF_DIR=/logs/deepseek-v4-vision/my-run

# Graph（默认）
ROLLOUT_ENFORCE_EAGER=False bash "$RECIPE/run.sh"

# 若需 Eager，另一次启动时设置 ROLLOUT_ENFORCE_EAGER=True
```

`DSV4_PERF_DIR` 是日志目录占位配置，脚本会创建目录并传给 Ray worker。trainer.log 记录头节点训练输出，该路径在每个节点上都必须可写，也可以使用共享日志挂载。其他模型、数据、processor 和源码路径必须在所有节点上可用。

默认运行 3 step，`train_batch_size=64`、`rollout.n=8`，即每批 64 个 prompt、512 条采样轨迹。prompt / response 上限均为 1024，正常 EOS，不保存 checkpoint。可通过脚本末尾的配置覆盖，例如 `bash "$RECIPE/run.sh" trainer.total_training_steps=100`。Graph / Eager 模式必须在引擎初始化前选择，不支持在运行中的引擎上切换。

## 验证范围

历史四机全量模型在原生 Actor Attention、V1 Graph 配置下完成四个 RL step。四步有效响应 token 的 Probability MAE 分别为 0.006740、0.006617、0.006801、0.007011，前三次 Actor 更新后的下一轮均观察到真实 Graph replay。首响应 token 的误差需单独评估。这组数据来自精简前的运行环境。

本次拆分将图像调度和 PP4 路由恢复迁到模型适配仓。对应代码的四机验收项是用同一轨迹复核概率，再检查一次 Actor 更新后的权重同步和下一轮实际 Graph replay。
