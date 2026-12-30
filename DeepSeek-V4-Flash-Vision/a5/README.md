# DeepSeek-V4 Flash Vision 四机 A5 GRPO

用于四机、每机八张 A5 的完整 BF16 视觉 GRPO 训练。训练使用 THD 和 Rollout Routing Replay（R3），MTP 关闭；默认训练 100 步、每 10 步评测，不保存或恢复 checkpoint。

训练 batch 为 32，每题采样 8 次。复用固定 veRL 的默认 Geo3K 奖励：90% 答案准确率＋10% 格式分。

以下命令从 `DeepSeek-V4-Flash-Vision/a5/` 目录执行。

## 1. 准备源码和运行环境

候选版本固定 veRL e7dff250，使用原版 Processor，Megatron-Bridge fcbb6031 仅保留 Qwen3-ASR 修复，Megatron-LM ba7b5ebc 仅保留 NVRX 修复。Ray worker 的 PYTHONPATH 需包含实际 HF_MODULES_CACHE 目录。四机实测范围见[验证](#验证)。

### 训练和推理版本

| 运行项 | 配置 |
| --- | --- |
| 系统 | Linux AArch64，Python 3.12，CANN 9.2.1，PyTorch 2.10.0，torch-npu 2.10.0.post7 |
| Transformers | 5.19.0，与 vLLM-Ascend 一致。Bridge 使用下述配方覆盖，待 A5 验收 |
| 训练与参考模型 | veRL + Megatron-LM，use_mbridge=True，TP1 / PP2 / CP1 / EP16 / ETP1 |
| 推理 | vLLM + vLLM-Ascend，Worker V2，TP1 / DP32 / EP32。R3 的 AuxOutput Connector 需要开启前缀缓存 |

下表按[源码锁](source-lock-post7.json)列出全部 10 个仓库。提交短码用于阅读，回放使用完整 commit。MindSpeed-Bridge 的基线为 `26.3.0_v0.5.0`，其余 6 个训练依赖位于该仓库的 `3rdparty/` 下。锁中的 `patch_prs` 记录来源，回放脚本在子模块基线上依次应用 upstream_commits 指定的上游提交（含测试），再应用剩余本地补丁，核对最终 Git 树。无需手工 cherry-pick。

| 组件 | 基础提交 | 上游提交或本地补丁 |
| --- | --- | --- |
| verl | [`e7dff250`](https://github.com/verl-project/verl/commit/e7dff25022de99cd5bf71dbb843373a5bf826539) | [#9620](https://github.com/verl-project/verl/pull/9620) + [#9285](https://github.com/verl-project/verl/pull/9285) + [#7483 单文件](https://github.com/verl-project/verl/pull/7483) + [verl-dsv4-vision-a5.patch](../patch/verl-dsv4-vision-a5.patch) |
| MindSpeed-Bridge | [`626fd922`](https://gitcode.com/Ascend/MindSpeed-Bridge/commit/626fd9220ad09e51babcd2f3b1306af394f3fed1) | [!315](https://gitcode.com/Ascend/MindSpeed-Bridge/merge_requests/315) + [!299 两个文件](https://gitcode.com/Ascend/MindSpeed-Bridge/merge_requests/299) + [MindSpeed-Bridge.patch](../patch/MindSpeed-Bridge.patch) |
| Megatron-Bridge | [`fcbb6031`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/commit/fcbb6031103d0ca845c1a54d4fee55ecfcca17b6) | [上游 PR #4876](https://github.com/NVIDIA-NeMo/Megatron-Bridge/pull/4876) |
| Megatron-LM | [`ba7b5ebc`](https://github.com/NVIDIA/Megatron-LM/commit/ba7b5ebce12af60627a80985792a1449ce45f46c) | [上游 PR #7247](https://github.com/NVIDIA/Megatron-LM/pull/7247) |
| MindSpeed | [`83654268`](https://gitcode.com/Ascend/MindSpeed/commit/83654268ad10020d332a40718eee1a49f9c5178c) | 无 |
| TransformerEngineNPU | [`87b4ded2`](https://gitcode.com/Ascend/TransformerEngineNPU/commit/87b4ded237b18cddb87aecb57c366016766411a4) | 直接检出 [!457](https://gitcode.com/Ascend/TransformerEngineNPU/merge_requests/457) 的 [b8523065](https://gitcode.com/Ascend/TransformerEngineNPU/commit/b85230658f8add3cb5c7507908c50af1077f2163) |
| MindSpeed-Ops | [`d8a49661`](https://gitcode.com/Ascend/MindSpeed-Ops/commit/d8a496617404245c02d2f91fb65fafffda9072dd) | 无 |
| MegatronAdaptor | [`76688321`](https://gitcode.com/Ascend/MegatronAdaptor/commit/76688321d3cd26759ce714f4c7eb612d787ae232) | 无 |
| vllm | [`c410543d`](https://github.com/vllm-project/vllm/commit/c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15) | 无 |
| vllm-ascend | [`bca75e4f`](https://github.com/vllm-project/vllm-ascend/commit/bca75e4f6bca22932eedcde181ce3c98184f1f1d) | [#26717 四个文件](https://github.com/vllm-project/vllm-ascend/pull/26717) + [#26205 视觉编码器](https://github.com/vllm-project/vllm-ascend/pull/26205) + [vllm-ascend.patch](../patch/vllm-ascend.patch) |

启动器在 driver 和 Ray worker 的 `VERL_USE_EXTERNAL_MODULES` 中追加 `mindspeed_bridge.runtime.autoload`，保留已有模块，并将 `MINDSPEED_BRIDGE_AUTOREG_MODE` 设为 `strict`。AutoBridge 创建实例时加载同架构选择插件，依据 HF 配置中的 `vision_n_layers` 选择视觉 Bridge。此路径面向当前 BF16 全量权重训练，量化导出和 LoRA 需单独验证。

本轮从 vLLM `ced6857a`、vLLM-Ascend `83c11467` 升级到上表的 0.34 开发提交。实验环境对应的本地包标识分别为 `0.34.0rc1.dev388+gc410543d` 和 `0.34.0.dev0+gbca75e4f`。这些标识用于排查旧包混用，构建以源码提交为准。veRL 基线选用 [#9168](https://github.com/verl-project/verl/pull/9168) 的提交，复用视觉模板和占位符折叠校验。相对原基线 d1ad280f 共变更 85 个文件，包含其他上游修改。另固定使用 #9620 的 7f1dbcf8，单请求取消传入 generate 使用的外部 ID，避免与其他请求的内部 ID 冲突，Ascend 补丁复用原生 Indexer 写入并适配视觉 C128 和 Worker V2 缓存。

### 视觉分支联调限制

vLLM-Ascend #26205 固定到 c3f9af7b，只取 vision.py。该文件在 PR 基线与配方基线的内容完全相同。复用融合 RoPE、RMSNorm、SwiGLU，配方在视觉模型构造时显式启用 use_fused，并保留与 A5 训练侧一致的 V1/TND 注意力。上游的 V3/BSND 路径未在本配方验收。

vLLM-Ascend #26717 固定到 e364d877，取 vl_model.py、attention/utils.py、model.py 和 worker/v2/attn_utils.py。后两者因相邻接口不同，按单侧至少三行完全相同的上下文唯一定位每处上游修改，再核对最终 Git 树。后续版本引入了当前 vLLM 0.34 缺少的 ModelState 接口。当前 Worker V2 只传递非空的图片区间，裁剪时按有效请求数过滤。

从 #7483 的 8 个提交中仅取 single_turn_agent_loop.py 的净差异，保留服务端返回的完整专家路由。图片展开前的提示词长度可能偏短，提前切片会丢失回应位置的路由。其余 V4.1 逻辑未引入。

本候选将 #9285 与 MindSpeed-Bridge !315 配套使用。Bridge 实际检出 c919cb9，原基线只用于追溯。启动器在训练进程和 Ray worker 导入前设置 DSV4_VISION_RL=1。图片解析由 Bridge 的 prepare_packed_images 接管，训练配置仍按 CP1 验收。

在 !315 的代码上叠加 !299 的三个提交净差异，固定到 7740605，仅选择视觉模型与 Provider。Provider 将 vp_stage 直接传入模型，以区分非首阶段的视觉特殊参数存储键。!299 的原始单测使用单层模拟包，无法解析 !315 新增的上级 image_records 导入，因此不随配方回移。

含图样本的生成文本中若额外出现保留的图像起始 ID 129257，!315 会拒绝该批次。未确认推理侧会屏蔽此 ID，且未验证完整 A5 训练。请保留上一版用于回退，不要将本候选标为生产验收通过。

### 从干净源码回放

[REQUIRED_VERL.txt](REQUIRED_VERL.txt) 只指定 veRL 基础版本。请用 [回放脚本](replay_source_patches.py) 将源码检出到新目录，自动应用 3 个上游单提交和 #9285 的 7 个提交合并差异，从 #7483 仅应用 single_turn_agent_loop.py，从 #26717 取四个文件的净差异，从 #26205 仅取 vision.py，直接检出 2 个 MR，在 !315 上回移 !299 的模型和 Provider，应用 3 份源码补丁。无需手动重复应用。

```bash
# 离线检查清单、文件集合与摘要
python3 replay_source_patches.py
# 联网拉取源码、顺序应用 3 个上游单提交和 #9285 的 7 个提交合并差异，从 #7483 仅应用 single_turn_agent_loop.py，从 #26717 取四个文件的净差异，从 #26205 仅取 vision.py，直接检出 2 个 MR，在 !315 上回移 !299 的模型和 Provider，应用 3 份源码补丁并验证 10 个 Git tree
python3 replay_source_patches.py --output "$PWD/sources"
export VERL_DIR="$PWD/sources/verl"
bridge="$PWD/sources/MindSpeed-Bridge"
third_party="$bridge/3rdparty"
export LEGACY_PYTHONPATH="$VERL_DIR:$bridge:$third_party/Megatron-LM:$third_party/Megatron-Bridge/src:$third_party/MindSpeed:$third_party/MegatronAdaptor:$third_party/TransformerEngineNPU"
```

在独立的 A5 构建环境里，从本目录使用 [a5-overrides.txt](a5-overrides.txt) 统一安装版本。MindSpeed-Bridge 的 requirements.txt 声明 5.3.0，Megatron-Bridge 的 pyproject.toml 声明 >=5.8.1,<5.9.0。这里保留上游源码，通过 uv 显式覆盖这些约束。其他包若也使用 uv 安装，请传入相同的覆盖文件，避免 veRL 的项目级配置改写版本。请先检查解析计划是否更换 torch 或 torch-npu。

```bash
uv --no-config pip install --dry-run --overrides a5-overrides.txt -r "$bridge/requirements.txt"
uv --no-config pip install --overrides a5-overrides.txt -r "$bridge/requirements.txt"
```

ARM64、Python 3.12、torch 2.10.0 的纯 wheel 解析在 manylinux 2.39 上通过。manylinux 2.28 缺少适配的 nvidia-resiliency-ext wheel，须先确认目标镜像已有兼容依赖或可用构建产物。该检查只覆盖 Bridge requirements.txt，不代表整套 A5 环境可安装。

当前仅验证 CPU 侧 Processor、KDA 导入和部分 veRL 测试。完整 Bridge 安装和 A5 运行仍待验证。

按锁定提交准备 post7 的 A5 构建环境，从回放后的 `sources/vllm` 和 `sources/vllm-ascend` 构建并安装配套 wheel。将 `HC_POST_LIBRARY` 指向这套环境对应的 HC post 原生共享库。扩展缓存也应由该环境独立准备。同步构建匹配的 A5 OPP 与主机扩展，避免旧镜像中的同名模块或版本元数据覆盖新构建。

在每个节点的训练环境中检查版本和导入位置。veRL 应指向回放后的工作树，推理包应来自本次构建。排除旧 0.30 安装路径、重复的 dist-info 及旧 OPP 后，再启动 Ray。

```bash
export HC_POST_LIBRARY=/path/to/matching/hc_post.so
PYTHONPATH="$LEGACY_PYTHONPATH" python3 - <<'PY'
from importlib import metadata, util
for package, module in [('torch','torch'), ('torch-npu','torch_npu'), ('transformers','transformers'),
                        ('vllm','vllm'), ('vllm-ascend','vllm_ascend')]:
    print(package, metadata.version(package), util.find_spec(module).origin)
print("verl", util.find_spec("verl").origin)
from transformers import Glm5NextTextConfig
for package, expected in [("transformers", "5.19.0"), ("tokenizers", "0.23.3"), ("huggingface-hub", "1.33.0")]:
    if metadata.version(package) != expected:
        raise RuntimeError(f"{package} requires {expected}")
PY
```

源码回放不包含依赖安装、wheel、原生共享库或扩展缓存。

## 2. 准备模型和数据

图片展开沿用锁定版 vLLM 的 mm_preprocess.py。图片角色使用词表内 ID 129257 至 129261。请勿直接传入参考实现的 vocab_size + type（129280 至 129284），该格式不在本配方的输入范围内。

按[公开输入准备包](https://github.com/RiceOnlyPig/verl-ascend-recipe/releases/tag/c05-post4-draft-inputs-v1)内的说明构建 Processor 和 BF16 权重。从解压后的准备包运行 `python check_checkpoint.py /path/to/bf16-model`。转换器会删除配对的 .scale 张量。推理使用上游加载器，未转换的量化权重、混有 .weight_scale 的目录均不适用。启动器只检查模型配置和分片完整性，不能代替权重检查。 Processor 必须使用准备包生成的完整目录，包含 `processor_config.json` 的 `auto_map` 和配套源码；加载统一使用 `AutoProcessor.from_pretrained()`。

使用校验过的原始输入包直接构建 Processor。

```bash
export RECIPE_ROOT=/path/to/verl-ascend-recipe/DeepSeek-V4-Flash-Vision
export INPUT_PREPARATION=/path/to/extracted-input-preparation
# 先按 source-lock-post7.json 的 processor 校验准备包 SHA-256。

python "$INPUT_PREPARATION/build_processor.py" --cache /path/to/public-input-cache --output /path/to/new-processor
```

边界与图片展开使用同一套原始 Token ID，在去 padding 和 THD 打包前生成；不要用解码后的文本位置替代。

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
assert all(callable(getattr(processor, k, None)) for k in ("expand_media_blocks", "collapse_media_blocks"))
print(type(processor).__name__)
PY
```

不要将 Processor 产物的 `config.json` 覆盖模型配置，也不要将 `save_pretrained()` 直接写入权重目录。若 BF16 转换产物没有 Tokenizer，应先加入同一固定模型版本的 `tokenizer.json` 和 `tokenizer_config.json`，再执行上述检查。权重分片、索引及 BF16 配置保持不变。

## 3. 启动四机任务

在 head 节点设置完下方变量后运行 `--dry-run` 核对参数。下方 `--check-config` 检查文件、torch-npu 和 Hydra 配置，未执行模型前向。仅在检查通过且节点就绪后执行 `--launch`。训练日志位于 `$OUTPUT_ROOT/console.log`。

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

python launch_dsv4_vision_a5_grpo.py --dry-run
python launch_dsv4_vision_a5_grpo.py --check-config
python launch_dsv4_vision_a5_grpo.py --launch
```

[启动脚本](launch_dsv4_vision_a5_grpo.py) 内含训练、Rollout 和通信参数。可用 `--example` 查看示例。

## 验证

当前配方包含 [veRL #9513](https://github.com/verl-project/verl/pull/9513) 的计数修复，排除不从 checkpoint 加载的专家路由缓冲区 `expert_ids_per_ep_rank`。该修复已完成单机 8 卡 3 步对照，完整权重四机验证仍待完成。!457 相对 Bridge 子模块基线多 145 个提交，覆盖 522 个文件。回放会核对子模块基线，实际构建使用 upstream_mr.commit 锁定的完整源码。

### 历史单机 CountBenchQA（2026-12-26，veRL cc4a859f）

veRL 补丁 +165/-30，vLLM-Ascend 补丁 +170/-36。两轮使用 8 张 A5、TP1/PP1/EP8、BF16、batch 8，均完成 10 步，训练退出码为 0。精度指标取 10 步平均，性能取第 2–10 步平均。

| 单机版本 | Pearson | 概率绝对差 | 对数概率绝对差 | 秒/步 | tokens/s/卡 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原推理版本，veRL +161 | 0.99983260 | 0.00298285 | 0.02549554 | 157.06 | 38.81 |
| 新推理版本，Ascend +170 | 0.99985083 | 0.00287300 | 0.02449737 | 127.29 | 47.65 |

新版本使用前缀缓存、单机专家映射和训练侧 Bridge 覆盖。单机专用适配已移除。该结果不覆盖当前四机完整权重配置、checkpoint 保存和续训。

### 四机完整 BF16 实测记录（Geo3K，full03）

`full03` 基于 `ee91294` 和当时的运行时覆盖，使用历史专家布局恢复路径，主进程退出码为 0。下表记录该次实验的启动参数。当前启动器已同步这些训练和推理参数，未引入历史源码覆盖。该次运行早于 #9513 计数修复，不能用于判断该修复在四机上的效果。

| 项目 | 实测配置 |
| --- | --- |
| 规模与数据 | 4 × 8 A5，完整 BF16，Geo3K，默认奖励，GRPO，BS32，每题 8 条，输入上限 1024，输出上限 512 |
| Actor / Ref | TP1、PP2、CP1、EP16、ETP1，THD，Actor 开启 R3，MTP 关闭 |
| 动态分批 | Actor、Ref、旧策略 logp 均开启，每卡 token 上限分别为 1536、3072、1536，配置的 microbatch 分别为 1、1、2 |
| 推理 | V2，TP1、DP32、EP32，显存比例 0.50，最大并发 8，token 预算 4096，前缀缓存开启，分块预填充关闭 |
| 图与采样 | `FULL_DECODE_ONLY`，捕获 1、2、4、8，temperature 1.0，top_p 1.0，top_k −1 |
| 训练计划 | 学习率 1e-6，mini-batch 32，4 epochs，最多 100 步，每 10 步评测，关闭 checkpoint 保存 |

![四机完整 BF16 权重 100 步训练趋势](training-100steps.png)

[逐步数据](training-100steps.csv)含 100 条训练记录和 10 次测试结果。未评测的步数留空。图中深线为最近 5 步均值，测试准确率按实际评测点连线。

| 指标 | 第 100 步 | 100 步均值 |
| --- | ---: | ---: |
| 训练 reward | 0.703125 | 0.556348 |
| 训推 Pearson | 0.998885 | 0.998923 |
| log_ppl_diff mean | 0.00077784 | 0.00083808 |

第 100 步 Geo3K 测试准确率为 **67.2379%**。全程最低 Pearson 为 0.998555，100 步均满足 Pearson > 0.995 且 log_ppl_diff mean ≤ 0.01。

| 统计区间 | 平均训练步耗时 | 四机合计 tokens/s | 每卡 tokens/s |
| --- | ---: | ---: | ---: |
| 第 1–100 步 | 201.48 s | 781.57 | 24.42 |
| 第 2–100 步 | 191.18 s | 822.28 | 25.70 |
| 第 81–100 步 | 187.30 s | 857.17 | 26.79 |

四机吞吐按累计 `perf/total_num_tokens` 除以累计 `timing_s/step` 计算，每卡值再除以 32。首步耗时 1220.76 秒。单独评测共 1054.65 秒，未计入训练步耗时。本轮未验证 checkpoint 保存与恢复。

## 补丁维护

部署现有版本只需按第 1–3 节操作。以下命令用于维护 [源码锁](source-lock-post7.json) 和 [补丁目录](../patch/)。每个仓库按数组顺序应用补丁，路径相对补丁目录。跨仓库改动分别导出。Bridge 子仓库需在对应的 `3rdparty/<仓库名>` 内执行 Git 命令。

<details>
<summary>展开查看追加、合并与版本升级命令</summary>

### 追加增量补丁

以 vLLM-Ascend 为例。在同一个 Bash 会话中分段执行。指定新的回放目录和未占用的补丁文件名。

```bash
set -euo pipefail
export REPO=vllm-ascend
export EXTRA=vllm-ascend-followup.patch
export SRC="$PWD/sources-edit/$REPO"
python3 replay_source_patches.py --output "$PWD/sources-edit"
BEFORE=$(git -C "$SRC" write-tree)
export BEFORE
git -C "$SRC" diff --exit-code
```

回放使用 `git apply --index`，原补丁已在暂存区。此时 HEAD 仍是上游基础提交。先记录上面的树，再编辑源码。下方用一个文件演示，按实际改动替换路径，新增文件也要明确加入暂存区。

```bash
git -C "$SRC" add -- vllm_ascend/attention/dsa_v1.py
git -C "$SRC" diff --exit-code
git -C "$SRC" diff --cached --check "$BEFORE"
git -C "$SRC" diff --cached --stat "$BEFORE"
AFTER=$(git -C "$SRC" write-tree)
export AFTER
test -n "$AFTER" && test -n "$BEFORE"
test "$AFTER" != "$BEFORE"
test ! -e "../patch/$EXTRA"
git -C "$SRC" diff --cached --binary --full-index --no-ext-diff --no-textconv "$BEFORE" > "../patch/$EXTRA"
```

以 `BEFORE` 为基准可排除原补丁。用下面的命令将新文件追加到对应数组末尾，更新摘要和最终树。摘要按数组顺序对所有补丁原始字节直接拼接后计算，文件之间不加分隔符。

```bash
python3 - <<'PY'
import hashlib, json, os
from pathlib import Path

lock = Path('source-lock-post7.json')
data = json.loads(lock.read_text(encoding='utf-8'))
pin = data['sources'][os.environ['REPO']]
assert pin['expected_candidate_tree'] == os.environ['BEFORE']
series = pin.setdefault('candidate_patch_series', [])
extra = os.environ['EXTRA']
assert extra not in series and Path(extra).name == extra and extra.endswith('.patch')
series.append(extra)
payload = b''.join((Path('../patch') / name).read_bytes() for name in series)
pin['candidate_patch_series_sha256'] = hashlib.sha256(payload).hexdigest()
pin['expected_candidate_tree'] = os.environ['AFTER']
data['runtime_validated'] = False
lock.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
PY
python3 replay_source_patches.py
python3 replay_source_patches.py --output "$PWD/sources-verify"
```

离线模式检查文件集合、摘要和提交格式。指定新的输出目录才会按 commit 拉取仓库，逐份执行 `git apply --index --check`、`git apply --index`，逐仓比较 `git write-tree`。核对目标仓库打印的树等于 `AFTER`。验证失败时先排查基线、补丁顺序、漏加文件或换行符。不要仅改预期树来消除报错。

### 合并补丁或升级版本

如果希望维持每仓一份补丁，在上面完成暂存后改用以下命令生成完整替换版本。选择追加和替换中的一种。

```bash
git -C "$SRC" diff --cached --binary --full-index --no-ext-diff --no-textconv HEAD > "$PWD/replacement.patch"
git -C "$SRC" write-tree
sha256sum "$PWD/replacement.patch"
```

先核实 HEAD 等于目标基础提交，再以该文件替换原仓库补丁。将该仓库的数组改为只列完整补丁，去掉已合并的旧增量文件。用命令输出更新预期树和 SHA-256，重新执行两种校验。使用新基线时，在新提交上重建和审查差异，已经由上游提供的改动无需保留。

- 升级 veRL 时同步修改 [REQUIRED_VERL.txt](REQUIRED_VERL.txt) 的 COMMIT 与 PIP_INSTALL、锁文件和版本表。
- 升级训练子仓库时核对 MindSpeed-Bridge 对应 gitlink 和子仓库 commit，检查训练端导出及推理端重载。
- 升级 vLLM 或 vLLM-Ascend 时共同核对接口、主机扩展、A5 OPP 和依赖版本。重新构建受影响的 wheel 和原生产物，并按第 1 节 检查每台机器的实际导入路径。
- 提交补丁和锁文件时同步更新版本表、补丁数量与验收范围。回放成功后还需重新执行适用的 CPU 检查和设备验收。

### 更新 Processor

构建前核对 processor.base_asset_sha256，构建后核对 processor.processor_source_sha256，并验证相邻多图的展开和折叠。



</details>
