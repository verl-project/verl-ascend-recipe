# DeepSeek-V4 Flash Vision 四机 A5 GRPO

用于四机、每机八张 A5 的完整 BF16 视觉 GRPO 训练。训练使用 THD 和 Rollout Routing Replay（R3），MTP 关闭；默认训练 100 步、每 10 步评测，不保存或恢复 checkpoint。

训练 batch 为 32，每题采样 8 次。复用固定 veRL 的默认 Geo3K 奖励：90% 答案准确率＋10% 格式分。

以下命令从 `DeepSeek-V4-Flash-Vision/a5/` 目录执行。

## 1. 准备源码和运行环境

| 组件 | 固定版本或配置 |
| --- | --- |
| 系统与 Python | Linux，Python 3.12 |
| A5 运行环境 | CANN 9.2.1，torch-npu 2.10.0.post7 |
| Transformers | 5.14.1 |
| veRL 基础版本 | [`5b550b0c3dad8c7bb7aab834a3fe195f8cdfc517`](https://github.com/verl-project/verl/commit/5b550b0c3dad8c7bb7aab834a3fe195f8cdfc517) |
| veRL 配套补丁 | [verl-dsv4-vision-a5.patch](../patch/verl-dsv4-vision-a5.patch)，必须应用到上述基础提交 |
| 推理 | vLLM 0.30.0，vLLM Ascend `83c11467`，应用锁文件中的补丁 |
| 源码 | 10 个仓库的精确提交、6 份补丁，见 `source-lock-post7.json` |

实际运行的 veRL 为上述基础提交加配套补丁，不能只安装基础提交；应用后的预期 Git tree 和补丁 SHA-256 由 `source-lock-post7.json` 校验。

根目录安装器从 [REQUIRED_VERL.txt](REQUIRED_VERL.txt) 读取 veRL 基础提交和安装命令。补丁的版本信息统一由源码清单维护。回放脚本根据 [post7 源码清单](source-lock-post7.json) 校验[仓内补丁目录](../patch/)的顺序、SHA-256 和预期 Git tree。使用 Linux、Python 3.12 和 Git。单独运行 `python3 replay_source_patches.py` 可离线验证清单和补丁文件；加 `--output` 会获取固定上游源码并回放补丁。

```bash
python3 replay_source_patches.py --output "$PWD/sources"
export VERL_DIR="$PWD/sources/verl"
bridge="$PWD/sources/MindSpeed-Bridge"
third_party="$bridge/3rdparty"
export LEGACY_PYTHONPATH="$VERL_DIR:$bridge:$third_party/Megatron-LM:$third_party/Megatron-Bridge/src:$third_party/MindSpeed:$third_party/MegatronAdaptor:$third_party/TransformerEngineNPU"
```

按 [vLLM Ascend 0.30.0 发布说明](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0.post2) 准备 post7 的 A5 构建环境，从回放后的 `sources/vllm` 和 `sources/vllm-ascend` 构建并安装配套 wheel。将 `HC_POST_LIBRARY` 指向这套环境对应的 HC post 原生共享库。扩展缓存也应由该环境独立准备。

补丁包含完整 BF16 Vision 接入、THD/R3 路由接线和视觉注意力适配，不包含 wheel、原生共享库或扩展缓存。源码回放不代替依赖安装和原生扩展构建。

## 2. 准备模型和数据

按[公开输入准备包](https://github.com/RiceOnlyPig/verl-ascend-recipe/releases/tag/c05-post4-draft-inputs-v1)内的说明构建 Processor 和 BF16 权重。需要预检时，从解压后的准备包运行 `python check_checkpoint.py /path/to/bf16-model`。启动器也会检查模型配置和 48 个分片是否齐全。 Processor 必须使用准备包生成的完整目录，包含 `processor_config.json` 的 `auto_map` 和配套源码；加载统一使用 `AutoProcessor.from_pretrained()`。

使用已有的 veRL 格式 Geo3K 数据，或下载[固定版本的原始数据](https://huggingface.co/datasets/hiyouga/geometry3k/tree/fd21e533e1e50d0662a2bf7b223e60511bd5f8b7)。将两个 Parquet 文件放入 `geo3k-raw/data/`，再运行固定 veRL 版本自带的预处理脚本。将下列路径换成实际目录。

```bash
# 已有 veRL 格式数据时，跳过预处理，直接设置 TRAIN_FILE 和 VAL_FILE。
python "$VERL_DIR/examples/data_preprocess/geo3k.py" \
  --local_dataset_path "$PWD/geo3k-raw" --local_dir "$PWD/geo3k"
export TRAIN_FILE="$PWD/geo3k/train.parquet"
export VAL_FILE="$PWD/geo3k/test.parquet"
export MODEL_PATH=/shared/models/dsv4-vision-bf16
```

### 将 Processor 放入模型目录

运行时只使用 `MODEL_PATH`，不再设置 `data.processor` 或 `PROCESSOR_DIR`。在新准备的独立模型目录中执行以下步骤，勿直接覆盖正在使用的共享模型目录。先按公开输入准备包构建 Processor，再将 `PROCESSOR_ARTIFACT` 设为该产物路径。

```bash
export PROCESSOR_ARTIFACT=/path/to/prepared-processor
python - <<'PY'
import os
from pathlib import Path
from transformers import AutoProcessor, AutoTokenizer

model = Path(os.environ["MODEL_PATH"])
artifact = Path(os.environ["PROCESSOR_ARTIFACT"])
# 保留模型配置与 Tokenizer；先核对词表和特殊 Token 身份。
a = AutoTokenizer.from_pretrained(model, trust_remote_code=True, local_files_only=True)
b = AutoTokenizer.from_pretrained(artifact, trust_remote_code=True, local_files_only=True)
assert a.get_vocab() == b.get_vocab()
assert a.all_special_ids == b.all_special_ids
names = ("processor_config.json", "processing_deepseek_v4.py", "encoding_dsv4.py",
         "LICENSE.deepseek", "LICENSE.vllm-ascend")
files = [(model / name, (artifact / name).read_bytes()) for name in names]
for path, data in files:
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"Refusing to overwrite different file: {path}")
for path, data in files:
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(data)
processor = AutoProcessor.from_pretrained(model, trust_remote_code=True, local_files_only=True)
assert processor.image_processor is not None
print(type(processor).__name__)
PY
```

不要将 Processor 产物的 `config.json` 覆盖模型配置，也不要将 `save_pretrained()` 直接写入权重目录。若 BF16 转换产物没有 Tokenizer，应先加入同一固定模型版本的 `tokenizer.json` 和 `tokenizer_config.json`，再执行上述检查。权重分片、索引及 BF16 配置保持不变。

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

python launch_dsv4_vision_a5_grpo.py --check-config
python launch_dsv4_vision_a5_grpo.py --launch
```

[启动脚本](launch_dsv4_vision_a5_grpo.py) 内含训练、Rollout、HCCL／TransferQueue 和数值对齐参数。已移除固定源码和历史加载路径均未使用的相关性转储与不匹配暂停开关。`--example` 可查看启动参数示例，`--dry-run` 可预览实际参数。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| [README.md](README.md) | 说明四机运行步骤、默认 Geo3K 奖励与历史基线的差异，以及验证结果。 |
| [REQUIRED_VERL.txt](REQUIRED_VERL.txt) | 记录 veRL 基础提交和通用安装器使用的版本信息。 |
| [source-lock-post7.json](source-lock-post7.json) | 锁定 10 个仓库、6 份补丁的顺序与 SHA-256，并记录预期 Git tree。 |
| [replay_source_patches.py](replay_source_patches.py) | 校验仓内补丁并应用到固定源码。 |
| [launch_dsv4_vision_a5_grpo.py](launch_dsv4_vision_a5_grpo.py) | 内嵌四机 Hydra 参数，检查运行输入和 Ray 资源，启动 GRPO。 |
| [verl-dsv4-vision-a5.patch](../patch/verl-dsv4-vision-a5.patch) | 提供固定 veRL 版本所需的 DSv4 Vision 训练和 Rollout 适配。 |
| [readme_A5.md](../../DeepSeek-V4-Flash/readme_A5.md) | 在现有 A5 指南中添加这套四机 Vision recipe 的入口。 |
| [training-100steps.png](training-100steps.png) | 完整 BF16 四机 100 步的 reward、准确率和训推一致性趋势图。 |
| [training-100steps.csv](training-100steps.csv) | 趋势图对应的逐步指标，包含评测点和 step 耗时。 |

## 验证

### 清理前 post7 完整权重验收

![四机完整 BF16 权重 100 步训练趋势](training-100steps.png)

数据来自 `four62-fix6-ipc-retry1-20261221` 的 TaskRunner 指标，见[逐步数据](training-100steps.csv)。浅色曲线为每步实测值，深色为后向 5 步均值；测试集准确率每 10 步评测一次，连线仅辅助阅读。图表对应清理前运行版本，当前补丁的验证范围见[当前补丁的验证范围](#当前补丁的验证范围)。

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

### 当前补丁的验证范围

| 检查 | 结果与边界 |
| --- | --- |
| 源码与补丁 | 固定提交上的补丁重放、SHA-256 和预期 Git tree 校验通过。 |
| Processor | 标准加载、三种尺寸图像对照与保存重载通过 CPU 检查；Linux／Transformers 5.14.1 下两个独立进程通过同目录 `HFModelConfig` 加载、视觉 Builder 选择和媒体 Token 往返。未启动 Ray 服务或模型前向。 |
| Bridge 与权重导出 | 配置分发、Provider 字段和 PP 导出异常处理的 CPU 检查通过；不替代真实模型构造和 PP 通信。 |
| 权重复制 | BF16/FP32 复制的 CPU 对照通过；NPU 加载尚待回归。 |
| 完整包测试 | Windows 上原 tokenizer 测试收集被 TransferQueue 的 Linux 专用 `os.register_at_fork` 接口阻断，不计为通过。 |
| 四机运行 | 当前精简版本尚未完成硬件回归；checkpoint 保存与续训未验收。 |

清理前运行使用了 A5 IPC 早返回及扩展缓存保护。当前版本恢复上游 IPC、缓存处理、vLLM 权重复制和 120 秒 Coordinator 等待，并精简了 Bridge／Processor 加载和导出兼容逻辑。因此仍需验证冷启动、多 worker 并发初始化、权重同步及训推一致性。原 IPC 路径曾出现 `npu-smi` 查询退出码 206，扩展缓存锁处理也存在删除缓存目录的风险；请使用任务专属扩展缓存目录。

初始加载使用原生 HF 权重入口（`use_dist_checkpointing=False`）。当前配置关闭保存和续训；若需要分布式 checkpoint，应显式配置对应路径并另行验收。TP1 数值对齐复用 veRL 的 `logprobs_from_logits_naive()`，保留 FP32 计算和 TP 分支条件。

上述配置替代与函数复用已通过 36 组 CPU 输出／梯度逐元素对照、6 组分支检查和初始 HF 加载调用对照；TP 组和分布式 CE 在该检查中使用测试替身，不作为真实 TP 通信或 checkpoint 保存恢复的验收。
