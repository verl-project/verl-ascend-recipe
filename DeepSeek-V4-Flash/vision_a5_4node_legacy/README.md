# DeepSeek-V4 Flash Vision 四机 A5 GRPO

沿用 c05 四机基线的训练与推理配置。训练使用 Megatron PP4 和非 THD BSHD，Rollout 使用 IE3 vLLM 0.30.0、TP1/DP32/EP32、BF16 KV 和 sleep level 2。环境为 CANN 9.2.0、torch-npu 2.10.0.post4 和 Transformers 5.14.1。

| Profile | 评测 | Checkpoint |
| --- | --- | --- |
| `baseline50` | 每 10 步 | 关闭保存和恢复，对照历史前 50 步。保留历史配置的 100 步上限 |
| `checkpoint` | 每 5 步 | 每 20 步保存，默认关闭恢复 |

训练使用固定版本 veRL 的默认 Geo3K 奖励、batch 64、每题采样 8 次。原始版本和指标见 [验证记录](validation.json)。

### Geo3K 奖励与历史基线的差异

默认奖励为 **90% 答案准确率 + 10% 格式分**。历史 c05 四机基线只取同一个答案判分器的准确率。答对但格式不通过时，默认得 0.9，历史基线得 1.0。答错但格式通过时，默认得 0.1，历史基线得 0.0。 [固定版本的 veRL Geo3K 实现](https://github.com/verl-project/verl/blob/5b550b0c3dad8c7bb7aab834a3fe195f8cdfc517/verl/utils/reward_score/geo3k.py)

本 recipe 保留历史训练配置的其他参数。更换奖励后，训练奖励和由此产生的更新轨迹可能变化。历史奖励和后续训推指标仅供参考，使用默认奖励的四机指标需重新测量。

## 1. 准备源码和运行环境

[REQUIRED_VERL.txt](REQUIRED_VERL.txt) 记录 veRL 基础提交。通用安装器只安装基础版本。本 recipe 使用 `replay_source_patches.py` 从 [公开预发布](https://github.com/RiceOnlyPig/verl-ascend-recipe/releases/tag/c05-post4-draft-inputs-v1) 获取补丁包，按 [源码清单](source-lock.json) 回放并校验 10 个仓库及 13 份补丁。使用 Linux、Python 3.12、Git 和 curl。已有补丁包时，在命令中加 `--archive /path/to/patches.zip`。只传 `--archive` 可校验归档。

```bash
python3 replay_source_patches.py --output "$PWD/sources"
export VERL_DIR="$PWD/sources/verl"
```

从同一个预发布下载以下两个 IE3 wheel。环境配置和构建记录见 [验证记录](validation.json)。自行构建时使用 [A5 CMake 兼容补丁](../patch/A5/vllm-ascend-a5-post4-cmake.patch)。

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

## 2. 准备模型和数据

按预发布的输入准备包构建 Processor，并转换完整 BF16 权重。将示例路径替换为实际目录。完整 BF16 权重约 609 GB，转换时请预留量化源权重的空间。

```bash
export MODEL_PATH=/shared/models/dsv4-vision-bf16
export PROCESSOR_DIR=/shared/models/dsv4-vision-processor
python check_safetensors_checkpoint.py "$MODEL_PATH"
bash prepare_geo3k.sh "$VERL_DIR" "$PWD/geo3k"
export TRAIN_FILE="$PWD/geo3k/prepared/train.parquet"
export VAL_FILE="$PWD/geo3k/prepared/test.parquet"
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

## 验证

- 公开源码树已重放；Processor 已通过固定 veRL 的视觉输入检查；两份 IE3 wheel 已在 post4 CPU 容器中配对加载。
- 切换奖励前，两个 profile 已通过 Hydra 配置对照。切换后，启动参数对照确认仅移除了自定义奖励配置。
- 历史四机实验的 Step 50 Actor/Rollout Pearson 为 0.9980226159。公开镜像运行、完整 BF16 权重加载及最终入口的四机指标对照仍待执行。
