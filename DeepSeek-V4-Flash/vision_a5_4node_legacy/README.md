# DeepSeek-V4 Flash Vision 四机 A5 GRPO

模型代码基于已完成 100 步完整 BF16 验收的 post7 THD/R3 源码；移除 A5 IPC 快路径和环境缓存保护后的运行稳定性尚待验证。训练使用 Megatron PP4，Rollout 使用 vLLM 0.30.0、TP1/DP32/EP32、BF16 KV 和 sleep level 2。默认目标环境为标准 A5 CANN 9.2.1、torch-npu 2.10.0.post7 和 Transformers 5.14.1。

启动器固定使用 post7，默认训练 100 步、每 10 步评测，不保存或恢复 checkpoint；不再提供 runtime 或 profile 选择。

训练使用固定版本 veRL 的默认 Geo3K 奖励、batch 32、每题采样 8 次。原始版本和指标见 [验证记录](#验证)。

### Geo3K 奖励与历史基线的差异

默认奖励为 **90% 答案准确率 + 10% 格式分**。历史 c05 四机基线只取同一个答案判分器的准确率。答对但格式不通过时，默认得 0.9，历史基线得 1.0。答错但格式通过时，默认得 0.1，历史基线得 0.0。 [固定版本的 veRL Geo3K 实现](https://github.com/verl-project/verl/blob/5b550b0c3dad8c7bb7aab834a3fe195f8cdfc517/verl/utils/reward_score/geo3k.py)

当前验收使用默认 Geo3K 奖励，完整 BF16、THD 和 R3。历史 c05 的奖励、batch 和运行路径不同，不应直接比较 reward 或吞吐。

## 1. 准备源码和运行环境

| | 默认 post7 候选 | 历史 post4 |
| --- | --- | --- |
| 运行环境 | 标准 A5 CANN 9.2.1，torch-npu 2.10.0.post7 | CANN 9.2.0，torch-npu 2.10.0.post4 |
| 推理源码 | vLLM 0.30.0，vLLM Ascend `83c11467` 与锁文件中的补丁 | 历史 IE3 源码和配套 wheel |
| 源码回放 | 从本仓 `patch/A5/dsv4-vision-post7/` 回放 | 使用下方锁定的历史提交 |
| 启动器 | 固定 post7，无需版本参数 | 切换到下方历史提交后使用 `--runtime post4` |
| 验收 | 10 仓源码、6 份补丁可回放；模型路径已完成四机 100 步；移除 IPC/缓存保护后待运行检查 | 已记录历史四机结果及 post4 wheel 导入检查 |

根目录安装器从 [REQUIRED_VERL.txt](REQUIRED_VERL.txt) 读取 veRL 基础提交和安装命令。补丁的版本信息统一由源码清单维护。回放脚本根据 [post7 源码清单](source-lock-post7.json) 校验[仓内补丁目录](../patch/A5/dsv4-vision-post7/)的顺序、SHA-256 和预期 Git tree。使用 Linux、Python 3.12 和 Git。单独运行 `python3 replay_source_patches.py` 可离线验证清单和补丁文件；加 `--output` 会获取固定上游源码并回放补丁。

```bash
python3 replay_source_patches.py --output "$PWD/sources"
export VERL_DIR="$PWD/sources/verl"
bridge="$PWD/sources/MindSpeed-Bridge"
third_party="$bridge/3rdparty"
export LEGACY_PYTHONPATH="$VERL_DIR:$bridge:$third_party/Megatron-LM:$third_party/Megatron-Bridge/src:$third_party/MindSpeed:$third_party/MegatronAdaptor:$third_party/TransformerEngineNPU"
```

按 [vLLM Ascend 0.30.0 发布说明](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0.post2) 准备 post7 的 A5 构建环境，从回放后的 `sources/vllm` 和 `sources/vllm-ascend` 构建并安装配套 wheel。将 `HC_POST_LIBRARY` 指向这套环境对应的 HC post 原生共享库。扩展缓存也应由该环境独立准备。

post7 保留完整 BF16 的 Vision 接入、THD/R3 路由接线和视觉注意力修复。已删除验收通过的 Shared SwiGLU、FP32 RoPE 和 MoE combine 对齐覆盖；保留模型自身的 clamp 语义。补丁不包含 Top16 测试适配、wheel、原生共享库或扩展缓存。

<details>
<summary>历史 post4 源码与 wheel</summary>

复现历史 post4 时先切换到[旧版 recipe 的固定提交](https://github.com/RiceOnlyPig/verl-ascend-recipe/tree/d2a3618a171e423051d716211a68828c797bf93d/DeepSeek-V4-Flash/vision_a5_4node_legacy)，再按该版本说明回放源码并使用 `--runtime post4`。当前目录的默认源码和补丁面向 post7。

从[公开预发布](https://github.com/RiceOnlyPig/verl-ascend-recipe/releases/tag/c05-post4-draft-inputs-v1)下载以下两个 IE3 wheel。环境配置和构建记录见 [验证记录](#验证)。自行构建时使用 [固定历史提交中的 A5 CMake 兼容补丁](https://github.com/RiceOnlyPig/verl-ascend-recipe/blob/d2a3618a171e423051d716211a68828c797bf93d/DeepSeek-V4-Flash/patch/A5/vllm-ascend-a5-post4-cmake.patch)。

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

python ../examples/launch_dsv4_vision_a5_grpo.py --check-config
python ../examples/launch_dsv4_vision_a5_grpo.py --launch
```

[启动脚本](../examples/launch_dsv4_vision_a5_grpo.py) 内含训练、Rollout、HCCL／TransferQueue 和数值对齐参数。已移除固定源码和历史加载路径均未使用的相关性转储与不匹配暂停开关。`--example` 可查看启动参数示例，`--dry-run` 可预览实际参数。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| [README.md](README.md) | 说明四机运行步骤、默认 Geo3K 奖励与历史基线的差异，以及验证结果。 |
| [REQUIRED_VERL.txt](REQUIRED_VERL.txt) | 记录 veRL 基础提交和通用安装器使用的版本信息。 |
| [source-lock-post7.json](source-lock-post7.json) | 锁定 10 个仓库、6 份补丁的顺序与 SHA-256，并记录预期 Git tree。 |
| [replay_source_patches.py](replay_source_patches.py) | 校验仓内补丁并应用到固定源码。 |
| [launch_dsv4_vision_a5_grpo.py](../examples/launch_dsv4_vision_a5_grpo.py) | 内嵌四机 Hydra 参数，检查运行输入和 Ray 资源，启动 GRPO。 |
| [verl-dsv4-vision-a5.patch](../patch/A5/dsv4-vision-post7/verl-dsv4-vision-a5.patch) | 提供固定 veRL 版本所需的 DSv4 Vision 训练和 Rollout 适配。 |
| [readme_A5.md](../readme_A5.md) | 在现有 A5 指南中添加这套四机 Vision recipe 的入口。 |

## 验证

### 清理前 post7 完整权重验收

四机 32 张 A5，训练/Reference TP1、PP4、EP8、CP1；Rollout TP1、DP32、EP32、sleep2。
BS32、每题 8 个响应、输入上限 1024、输出上限 512，100 steps、4 epochs，每 10 步评测、不保存 checkpoint。
训练与 Reference 使用 THD，Rollout Routing Replay 开启，MTP 关闭。推理 token budget 4096、最大并发 8、chunked prefill 关闭。

| 指标 | 结果 |
| --- | ---: |
| 完成步数 / 主进程退出码 | 100 / 0 |
| Step 100 reward | 0.678516 |
| Step 100 测试集准确率 | 67.6872% |
| Step 100 Pearson | 0.998528 |
| Step 100 log_ppl_diff mean | 0.00069144 |
| 100 步最低 Pearson | 0.998518 |
| 100 步内最大的逐步 log_ppl_diff mean | 0.00129035 |
| 最后 20 步平均 step 时间 | 231.27 s |
| 最后 20 步全机 / 每卡吞吐 | 592.55 / 18.52 tokens/s |
| 全程训练 step 全机 / 每卡吞吐 | 566.42 / 17.70 tokens/s |

吞吐定义为累计 `perf/total_num_tokens` 除以累计 `timing_s/step`，每卡值再除以 32；不含单独评测时间，不是纯生成吞吐或 MFU。
每一步均满足 Pearson ≥ 0.99、log_ppl_diff mean ≤ 0.01。平均 step 尚未达到 200 秒目标。
最终评测后有 DataLoader worker 清理警告，主进程正常退出；本轮没有验证 checkpoint 保存与恢复。

发布补丁按实际运行覆盖合并回源码，并从锁定上游提交重新应用、验证 Git tree。MindSpeed-Bridge 原六份顺序补丁合并为一份，避免保留已撤销的中间实现。
100 步实测版本包含 A5 IPC 早返回和扩展缓存保护。当前提交已移除这两类运行环境改动，恢复上游 IPC 与缓存检查；模型计算代码保持相同，不能把此前结果视为精简版本已完成 100 步验收。

### 历史参考

| 历史四机实验 | Actor/Rollout Pearson | 保存与评测 |
| --- | ---: | --- |
| checkpoint | Step 19，0.9975802302 | 每 5 步评测，已保存 Step 20 checkpoint |
| baseline50 | Step 50，0.9980226159 | 每 10 步评测，关闭 checkpoint 保存 |

- CPU 已通过公开源码补丁重放、固定 veRL 的 Geo3K 视觉输入检查、两个 profile 的 Hydra 配置对照，以及两份 IE3 wheel 的配对导入和 `npu_hc_post` 注册。
- post4 公开候选镜像固定为 `quay.io/ascend/vllm-ascend@sha256:9d9f92deae77ad3a71081b3b7a6d087751c8856f0a777ffaf29ee6f58949e25a`。镜像运行、A5 原生算子执行、完整 BF16 加载及使用默认奖励的四机 50 步指标对照仍待实测。
- 历史源码版本、脚本指纹和 wheel 构建记录见[完整验证记录](https://github.com/RiceOnlyPig/verl-ascend-recipe/blob/d8b7a95b104e3bc467d16c62dc90aa026b16eda8/DeepSeek-V4-Flash/vision_a5_4node_legacy/validation.json)。

### 环境准备代码的范围

正式补丁不再修改 MindSpeed 和 MindSpeed-Bridge 的扩展缓存清理函数，也不包含定位数据目录与 level3 诊断开关。源码回放和版本锁保留，用于验证模型补丁的来源。

MindSpeed-Bridge 补丁另移除了当前固定调用链未启用的 `vision_active` 重计算包装器和 Feature 注册，保留通过 THD 元数据恢复每个 microbatch 路由 ID 的路径。CPU 已检查包装器透传、路由源码等价、槽位概率与梯度，以及补丁重放；这不替代删除包装器后的 NPU 重计算或四机验收。

上面的 100 步运行使用了本地缓存保护与 A5 IPC 早返回。原 IPC 路径此前出现过外部 npu-smi 查询退出码 206；移除早返回后该风险尚未重新验收。上游初始化在扩展目录存在锁文件时可能删除整个目录；撤销保护后的冷启动、多 worker 并发初始化与热启动尚未验收，不能将这些结果表述为清理后环境已通过整机验证。模型数值修复保持不变。

Megatron-Bridge 补丁已移除量化导出保护和 E8M0 scale 转换，仅保留当前 BF16 recipe 所需候选。固定普通导出仍会按源权重中的配对 `.scale` 决定是否重新量化；当前基线索引的 36,915 个键中没有 `.scale`。两项 CPU 分支检查和固定提交上的补丁应用检查通过，但此次删减尚未进行四机回归，不代表量化权重路径已验证。

Megatron-Bridge 中重复的 DSv4 Layer Spec 与 mHC 配置补丁也已移除，复用固定 MindSpeed-Bridge 视觉 Bridge 的 `_apply_text_provider_defaults()`。24 组 CPU 配置对照的最终字段一致；该检查提取真实函数并使用轻量 Provider 对象，不覆盖完整模型构造或 NPU 前向。

HF 导出缺项时从原 checkpoint 补齐的 30 行兜底已移除，`hf_pretrained/state.py` 恢复为固定上游版本。当前四机配置为 `save_freq=-1`，训练中的 IPC 权重同步不经过该写盘函数；指定基线日志未发现补齐记录。固定基线补丁重放与文件身份检查通过，未新增 HF 导出或四机运行验收。

普通权重导出的 PP 保护仅跳过固定上游异常 `Object must exist on at least one PP rank`，其他 `ValueError` 原样抛出。四机归档存在后续层 `tid2eid` 的实际跳过记录，因此保留该行为；11 项 CPU 方法级检查通过，通信为模拟，尚未重新执行真实 PP 回归。异常文本依赖固定版本，升级时需复查。

vLLM core 已恢复固定上游提交的源码，不再应用 `vllm.patch`：权重加载使用原生 `copy_()`，DP Coordinator 地址握手等待恢复为 120 秒，同时撤销 Minimax 专用入口及额外 shape 提示。BF16/FP32 加载复制的 12 项 CPU 对照通过，但不覆盖 NPU 复制算子；本轮精简属于待硬件回归候选，尚未验证恢复 120 秒后的实际启动及四机训推。历史运行结果不能替代本轮验收。

veRL 候选改为仅显式注册视觉 Bridge，复用商发配置分发，撤销对 `AutoBridge.__init__` 的全局包装；视觉识别采用 `vision_config`／`vision_n_layers` 配置字段。固定 Bridge 分发 CPU 测试 21 项通过，但未覆盖完整训练环境初始化。checkpoint 恢复上游 Processor 保存接口，不再以只保存 tokenizer 代替完整 Processor。专家接收过滤和图像边界处理仍待进一步验证，本轮未执行 NPU 回归。

Processor 加载已统一为标准 `AutoProcessor.from_pretrained()`，删除缺少 `auto_map` 时直接执行本地 Python 文件的兜底。请使用公开输入准备包生成的完整 Processor 目录（含 `processor_config.json` 的 `auto_map` 和配套源码）；旧的非标准目录不再兼容。固定公开文件的 SHA-256 校验、Transformers 5.14.1 标准加载、三种尺寸合成图像的逐 Tensor 对照、媒体 Token 展开／收回和保存后重新加载均通过 CPU 验证；未覆盖真实数据集、模型前向或 NPU 训推。

补充运行原有 `test_tokenizer_normalize_on_cpu.py` 时，Windows 测试收集因 TransferQueue 使用 Linux 专用 `os.register_at_fork` 而中止，该测试不计为通过。上述 Processor 功能回归直接加载实际 tokenizer 模块，未导入完整 veRL／TransferQueue 包。
