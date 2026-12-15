# DeepSeek-V4 Flash Vision 四机 A5 GRPO

沿用 c05 四机基线的训练与推理配置。训练使用 Megatron PP4，Rollout 使用 vLLM 0.30.0、TP1/DP32/EP32、BF16 KV 和 sleep level 2。默认目标环境为标准 A5 CANN 9.2.1、torch-npu 2.10.0.post7 和 Transformers 5.14.1。

| Profile | 评测 | Checkpoint |
| --- | --- | --- |
| `baseline50` | 每 10 步 | 关闭保存和恢复，对照历史前 50 步。保留历史配置的 100 步上限 |
| `checkpoint` | 每 5 步 | 每 20 步保存，默认关闭恢复 |

训练使用固定版本 veRL 的默认 Geo3K 奖励、batch 64、每题采样 8 次。原始版本和指标见 [验证记录](#验证)。

### Geo3K 奖励与历史基线的差异

默认奖励为 **90% 答案准确率 + 10% 格式分**。历史 c05 四机基线只取同一个答案判分器的准确率。答对但格式不通过时，默认得 0.9，历史基线得 1.0。答错但格式通过时，默认得 0.1，历史基线得 0.0。 [固定版本的 veRL Geo3K 实现](https://github.com/verl-project/verl/blob/5b550b0c3dad8c7bb7aab834a3fe195f8cdfc517/verl/utils/reward_score/geo3k.py)

本 recipe 保留历史训练配置的其他参数。更换奖励后，训练奖励和由此产生的更新轨迹可能变化。历史奖励和后续训推指标仅供参考，使用默认奖励的四机指标需重新测量。

## 1. 准备源码和运行环境

| | 默认 post7 候选 | 历史 post4 |
| --- | --- | --- |
| 运行环境 | 标准 A5 CANN 9.2.1，torch-npu 2.10.0.post7 | CANN 9.2.0，torch-npu 2.10.0.post4 |
| 推理源码 | vLLM 0.30.0，vLLM Ascend `83c11467` 与 19 文件补丁（+479 / −116） | 历史 IE3 源码和配套 wheel |
| 源码回放 | 默认或 `--source-profile post7` | `--source-profile post4` |
| 启动器 | 默认或 `--runtime post7` | `--runtime post4` |
| 验收 | 10 仓源码和 13 份补丁可回放。配套 wheel、A5 训推和四机指标待验收 | 已记录历史四机结果及 post4 wheel 导入检查 |

[REQUIRED_VERL.txt](REQUIRED_VERL.txt) 记录 veRL 基础提交。回放脚本根据 [post7 源码清单](source-lock-post7.json) 校验 [精简补丁 ZIP](https://github.com/RiceOnlyPig/verl-ascend-recipe/releases/download/c05-post4-draft-inputs-v1/c05-post7-minimal-source-patches.zip)，并使用 PR 内的 [veRL 补丁](../patch/A5/verl-dsv4-vision-a5.patch)。使用 Linux、Python 3.12、Git 和 curl。已下载 ZIP 时可通过 `--archive /path/to/patches.zip` 指定，单独使用 `--archive` 可验证归档。

```bash
python3 replay_source_patches.py --output "$PWD/sources"
export VERL_DIR="$PWD/sources/verl"
bridge="$PWD/sources/MindSpeed-Bridge"
third_party="$bridge/3rdparty"
export LEGACY_PYTHONPATH="$VERL_DIR:$bridge:$third_party/Megatron-LM:$third_party/Megatron-Bridge/src:$third_party/MindSpeed:$third_party/MegatronAdaptor:$third_party/TransformerEngineNPU"
```

按 [vLLM Ascend 0.30.0 发布说明](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0.post2) 准备 post7 的 A5 构建环境，从回放后的 `sources/vllm` 和 `sources/vllm-ascend` 构建并安装配套 wheel。将 `HC_POST_LIBRARY` 指向这套环境对应的 HC post 原生共享库。扩展缓存也应由该环境独立准备。

post7 精简补丁排除了 Kimi 分片 Indexer、Mamba 配对缓存、量化特例和调试代码，并复用上游的 Attention Sink 和视觉恢复修复。MindSpeed-Bridge 使用同一商发提交上的精简运行补丁。当前源码可回放，安装和启动步骤仍需用新构建的 post7 wheel 验收。

<details>
<summary>历史 post4 源码与 wheel</summary>

用 `python3 replay_source_patches.py --source-profile post4 --output "$PWD/sources"` 回放 [post4 清单](source-lock.json)，启动器加 `--runtime post4`。

从[公开预发布](https://github.com/RiceOnlyPig/verl-ascend-recipe/releases/tag/c05-post4-draft-inputs-v1)下载以下两个 IE3 wheel。环境配置和构建记录见 [验证记录](#验证)。自行构建时使用 [A5 CMake 兼容补丁](../patch/A5/vllm-ascend-a5-post4-cmake.patch)。

```bash
CORE_WHEEL=vllm-0.30.0+empty-cp312-cp312-linux_aarch64.whl
ASCEND_WHEEL=vllm_ascend-0.30.0-cp312-cp312-linux_aarch64.whl
printf '%s  %s\n' \
  ad3a430f78528612949639d46a9c85a2ab91f293e02183e0b8663d43e02cdc6f "$CORE_WHEEL" \
  a5fb5a08d82f048fcfd33478f3a14e3b3b3952f695ad6e505921e1d630029362 "$ASCEND_WHEEL" | sha256sum -c
python -m pip install --no-deps --target "$PWD/vllm-core" "$CORE_WHEEL"
python -m pip install --no-deps --target "$PWD/ie3-wheel" "$ASCEND_WHEEL"
export HC_POST_LIBRARY="$(find "$PWD/ie3-wheel/vllm_ascend" -maxdepth 1 -name 'vllm_ascend_C*.so' -print)"
bridge="$PWD/sources/MindSpeed-Bridge"
third_party="$bridge/3rdparty"
export LEGACY_PYTHONPATH="$VERL_DIR:$bridge:$third_party/Megatron-LM:$third_party/Megatron-Bridge/src:$third_party/MindSpeed:$third_party/MegatronAdaptor:$third_party/TransformerEngineNPU:$PWD/vllm-core:$PWD/ie3-wheel"
```

</details>

## 2. 准备模型和数据

按[公开输入准备包](https://github.com/RiceOnlyPig/verl-ascend-recipe/releases/tag/c05-post4-draft-inputs-v1)内的说明构建 Processor 和 BF16 权重。需要预检时，从解压后的准备包运行 `python check_checkpoint.py /path/to/bf16-model`。启动器也会检查模型配置和 48 个分片是否齐全。

使用已有的 veRL 格式 Geo3K 数据，或下载[固定版本的原始数据](https://huggingface.co/datasets/hiyouga/geometry3k/tree/fd21e533e1e50d0662a2bf7b223e60511bd5f8b7)。将两个 Parquet 文件放入 `geo3k-raw/data/`，再运行固定 veRL 版本自带的预处理脚本。将下列路径换成实际目录。

```bash
# 已有 veRL 格式数据时，跳过预处理，直接设置 TRAIN_FILE 和 VAL_FILE。
python "$VERL_DIR/examples/data_preprocess/geo3k.py" \
  --local_dataset_path "$PWD/geo3k-raw" --local_dir "$PWD/geo3k"
export TRAIN_FILE="$PWD/geo3k/train.parquet"
export VAL_FILE="$PWD/geo3k/test.parquet"
export MODEL_PATH=/shared/models/dsv4-vision-bf16
export PROCESSOR_DIR=/shared/models/dsv4-vision-processor
```

## 3. 启动四机任务

四个节点使用同一运行环境、源码和共享输入路径，各有八张可见 A5 卡。以下为示例地址。每个 worker 的 `NODE_IP` 填自己的地址，`COMM_IFACE` 填四节点共用的通信网卡名。

```bash
# 每个节点都设置 RAY_HEAD_IP、RAY_PORT 和自己的 NODE_IP。
export RAY_HEAD_IP=192.0.2.10 RAY_PORT=26950
export NODE_IP=192.0.2.10

# 在 head 节点执行。
ray start --head --node-ip-address="$NODE_IP" --port="$RAY_PORT" --resources='{"NPU":8}'

# 在其余节点执行。各节点先将 NODE_IP 设为自身地址。
ray start --address="$RAY_HEAD_IP:$RAY_PORT" --node-ip-address="$NODE_IP" --resources='{"NPU":8}'
```

在 head 节点启动训练。`EXTENSIONS_DIR` 使用本次任务专用的扩展缓存副本，`OUTPUT_ROOT` 应尚未存在。

```bash
export COMM_IFACE=eth0
export RAY_ADDRESS="$RAY_HEAD_IP:$RAY_PORT"
export RAY_NODE_IPS=192.0.2.10,192.0.2.11,192.0.2.12,192.0.2.13
export EXTENSIONS_DIR=/shared/dsv4/extensions/run-01
export OUTPUT_ROOT=/shared/dsv4/runs/run-01

python ../examples/launch_dsv4_vision_a5_grpo.py --profile baseline50 --check-config
python ../examples/launch_dsv4_vision_a5_grpo.py --profile baseline50 --launch
```

[启动脚本](../examples/launch_dsv4_vision_a5_grpo.py) 内含训练、Rollout、HCCL／TransferQueue 和数值对齐参数。已移除固定源码和历史加载路径均未使用的相关性转储与不匹配暂停开关。`--example` 可查看启动参数示例，`--dry-run` 可预览实际参数。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| [README.md](README.md) | 说明四机运行步骤、默认 Geo3K 奖励与历史基线的差异，以及验证结果。 |
| [REQUIRED_VERL.txt](REQUIRED_VERL.txt) | 记录 veRL 基础提交和通用安装器使用的版本信息。 |
| [source-lock.json](source-lock.json) | 锁定 10 个仓库、13 份补丁及其哈希，并记录预期 Git tree。 |
| [replay_source_patches.py](replay_source_patches.py) | 读取仓内的 veRL 补丁和 Release ZIP 中其余补丁，校验后应用到固定源码。 |
| [launch_dsv4_vision_a5_grpo.py](../examples/launch_dsv4_vision_a5_grpo.py) | 内嵌四机 Hydra 参数，检查运行输入和 Ray 资源，启动 GRPO。 |
| [verl-dsv4-vision-a5.patch](../patch/A5/verl-dsv4-vision-a5.patch) | 提供固定 veRL 版本所需的 DSv4 Vision 训练和 Rollout 适配。 |
| [vllm-ascend-a5-post4-cmake.patch](../patch/A5/vllm-ascend-a5-post4-cmake.patch) | 提供从源码构建 post4 IE3 wheel 时使用的 A5 CMake 修正。 |
| [readme_A5.md](../readme_A5.md) | 在现有 A5 指南中添加这套四机 Vision recipe 的入口。 |

## 验证

| 历史四机实验 | Actor/Rollout Pearson | 保存与评测 |
| --- | ---: | --- |
| checkpoint | Step 19，0.9975802302 | 每 5 步评测，已保存 Step 20 checkpoint |
| baseline50 | Step 50，0.9980226159 | 每 10 步评测，关闭 checkpoint 保存 |

- CPU 已通过公开源码补丁重放、固定 veRL 的 Geo3K 视觉输入检查、两个 profile 的 Hydra 配置对照，以及两份 IE3 wheel 的配对导入和 `npu_hc_post` 注册。
- post4 公开候选镜像固定为 `quay.io/ascend/vllm-ascend@sha256:9d9f92deae77ad3a71081b3b7a6d087751c8856f0a777ffaf29ee6f58949e25a`。镜像运行、A5 原生算子执行、完整 BF16 加载及使用默认奖励的四机 50 步指标对照仍待实测。
- 历史源码版本、脚本指纹和 wheel 构建记录见[完整验证记录](https://github.com/RiceOnlyPig/verl-ascend-recipe/blob/d8b7a95b104e3bc467d16c62dc90aa026b16eda8/DeepSeek-V4-Flash/vision_a5_4node_legacy/validation.json)。
