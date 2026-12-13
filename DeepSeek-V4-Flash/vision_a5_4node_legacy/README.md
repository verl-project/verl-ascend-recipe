# DSv4 Flash Vision 四机旧环境 recipe

在已有旧容器和 c05 源码快照上复跑四机 GRPO。运行环境使用 IE3 vLLM 0.30.0、c05 的 vLLM Ascend 覆盖层、CANN 9.2.0 路径和 torch-npu 2.10.0.post4。环境身份见 historical-baseline.json。

source-lock.json 固定当前源码候选的公开提交、补丁顺序与应用后的 Git 树。训练使用商发 MindSpeed-Bridge 26.3.0_v0.5.0 的固定提交及其六个 gitlink。推理沿用 IE3 的 vLLM 和 vLLM Ascend 公开基底及覆盖层。候选使用 Transformers 5.14.1。historical-baseline.json 记录历史运行的版本，用于对照。源码候选包含 13 份补丁。veRL 使用一份补丁，包括公开 Processor 加载兼容改动以及训练和权重同步所需修改，公开分发包的最终 Git tree 为 `b59315aa1ff20cdb6c930f6a049e21fb143c8f89`。

当前已验证公开源码包重放、无历史源码挂载的旧 post4 CPU 容器模块导入及公开 IE3 wheel 的独立 CPU 安装。公开基础镜像的运行时、A5 原生算子执行及候选四机 50 步结果仍待验证。

| 项目 | boundary05_ckptpp4 |
| --- | --- |
| 硬件与布局 | 4 × 8 A5，非 THD BSHD |
| 模型 | 完整 BF16 safetensors，43 个主层，256 个专家，48 个分片 |
| Actor 和 Ref | TP1 / PP4 / CP1 / EP8 / ETP1 |
| Rollout | TP1 / DP32 / EP32，IE3，safetensors 初始化，sleep level 2 |
| 训练 | Geo3K，原准确率奖励，batch 64，n=8，prompt 1024，response 512 |
| 推理 | BF16 KV，关闭 Prefix Cache，page size 128 |
| 步数与保存 | 配置 100 步，每 5 步验证，每 20 步保存分布式 checkpoint |

grpo_overrides.txt 保留历史参数顺序和覆盖关系，包括固定分块 GEMM、SMLA 数值开关和 TransferQueue。节点地址、网卡、数据路径和输出路径由运行者提供。默认的 `checkpoint` 配置用于第 20 步保存。复跑 12 月 12 日晚的 50 步参照时，选择 `--profile baseline50`。它保持历史 100 步上限，每 10 步评测，关闭 checkpoint 和恢复，对照实际记录的 step 1–50。

## 所需 veRL 版本

[REQUIRED_VERL.txt](REQUIRED_VERL.txt) 记录 veRL 基础提交与补丁校验值。仓库根目录的安装器可预览基础版本的安装命令。

```bash
# 在 recipe 仓库根目录执行
bash install_verl.sh --recipe DeepSeek-V4-Flash/vision_a5_4node_legacy --show
```

四机 Vision 运行使用下面重放后的 veRL 源码。设置 `VERL_DIR` 和 `LEGACY_PYTHONPATH` 时，指向重放目录中的版本，确保实际导入包含视觉和 Rollout 修改的源码。

## 输入和运行

### 从固定公开版本准备源码和数据

使用 Python 3.12、Git 和能够访问公开 Git 仓库的 Linux 环境。从 [A5 post4 源码与输入准备预发布](https://github.com/RiceOnlyPig/verl-ascend-recipe/releases/tag/c05-post4-draft-inputs-v1) 下载补丁包和 Processor 准备包。补丁包 SHA-256 由 `source-lock.json` 校验。准备包 README 提供 Processor 重建和 BF16 转换命令。在有 veRL Python 依赖的环境中执行以下命令。将模型和 Processor 路径替换为准备包生成的产物目录。

```bash
curl -fLO https://github.com/RiceOnlyPig/verl-ascend-recipe/releases/download/c05-post4-draft-inputs-v1/c05-post4-source-patches.zip
python replay_source_patches.py source-lock.json c05-post4-source-patches.zip --output "$PWD/sources"
export VERL_DIR="$PWD/sources/verl"
bash prepare_geo3k.sh "$VERL_DIR" "$PWD/geo3k"
export TRAIN_FILE="$PWD/geo3k/prepared/train.parquet"
export VAL_FILE="$PWD/geo3k/prepared/test.parquet"
export MODEL_PATH=/shared/models/dsv4-vision-bf16
export PROCESSOR_DIR=/shared/models/dsv4-vision-processor
python check_safetensors_checkpoint.py "$MODEL_PATH"
```

源码重放会逐仓校验固定提交、补丁顺序和最终 Git tree。Bridge 的子仓按 gitlink 固定在 `3rdparty` 下。Geo3K 准备脚本从固定的公开版本下载并验证原始数据。权重检查要求完整的 BF16 checkpoint，并验证分片索引与文件结构。

IE3 构建使用 CANN 9.2.0、torch-npu 2.10.0.post4 和 ascend950 目标。从同一个 GitHub 预发布下载 vLLM core 和 vLLM Ascend 两个公开 wheel，并按 `ie3-wheel-manifest.json` 校验。源码重放后自行构建 IE3 时，在 vLLM Ascend 目录应用 `vllm-ascend-a5-post4-cmake.patch`。

```bash
CORE_WHEEL=vllm-0.30.0+empty-cp312-cp312-linux_aarch64.whl
ASCEND_WHEEL=vllm_ascend-0.30.0-cp312-cp312-linux_aarch64.whl
printf '%s  %s\n' \
  ad3a430f78528612949639d46a9c85a2ab91f293e02183e0b8663d43e02cdc6f "$CORE_WHEEL" \
  a5fb5a08d82f048fcfd33478f3a14e3b3b3952f695ad6e505921e1d630029362 "$ASCEND_WHEEL" | sha256sum -c
python -m pip install --no-deps --target "$PWD/vllm-core" "$CORE_WHEEL"
python -m pip install --no-deps --target "$PWD/ie3-wheel" "$ASCEND_WHEEL"
export HC_POST_LIBRARY="$(find "$PWD/ie3-wheel/vllm_ascend" -maxdepth 1 -name 'vllm_ascend_C*.so' -print)"
export BRIDGE_DIR="$PWD/sources/MindSpeed-Bridge"
export LEGACY_PYTHONPATH="$VERL_DIR:$BRIDGE_DIR:${BRIDGE_DIR}/3rdparty/Megatron-LM:${BRIDGE_DIR}/3rdparty/Megatron-Bridge/src:${BRIDGE_DIR}/3rdparty/MindSpeed:${BRIDGE_DIR}/3rdparty/MegatronAdaptor:${BRIDGE_DIR}/3rdparty/TransformerEngineNPU:$PWD/vllm-core:$PWD/ie3-wheel"
```

这两个 wheel 已在旧 post4 镜像的隔离 CPU 容器中配对验证，覆盖实际导入路径、Ascend 插件加载和原生扩展注册。候选公开镜像为 `quay.io/ascend/vllm-ascend@sha256:9d9f92deae77ad3a71081b3b7a6d087751c8856f0a777ffaf29ee6f58949e25a`。已核对 registry 中的 ARM64 配置与 CANN 9.2.0，实际运行验收仍待完成。

### 启动四机任务

| 环境变量 | 值 |
| --- | --- |
| VERL_DIR | c05 的 veRL 覆盖目录 |
| LEGACY_PYTHONPATH | 提供已准备的训练、推理、veRL 和 CANN Python 路径。验证商发候选时将已打补丁的商发 Bridge 放在历史 Bridge 覆盖层之前 |
| HC_POST_LIBRARY | IE3 使用的 vLLM Ascend 原生扩展 |
| EXTENSIONS_DIR | 本次运行专用的历史扩展缓存副本 |
| MODEL_PATH, PROCESSOR_DIR | 完整 BF16 权重与原 Processor |
| TRAIN_FILE, VAL_FILE | veRL 格式的 Geo3K 训练及评测数据 |
| REWARD_FILE | 可选，默认使用本目录的 `geo3k_accuracy_reward.py` |
| OUTPUT_ROOT | 新的共享输出目录 |
| COMM_IFACE, RAY_ADDRESS, RAY_NODE_IPS | 通信网卡名、Ray head 地址和四个 Ray 节点 IP |

在四个节点准备相同的 post4 容器、源码、CANN 运行时及 IE3 OPP。每个 Ray 进程须能看到本节点的八张 A5 卡。下例使用文档专用地址，运行时将四个地址、网卡和路径替换成实际值。四个节点使用相同的源码和共享输入路径。

```bash
# 在每台节点的任务容器中执行。把 NODE_IP 替换为当前节点的通信地址。
export RAY_HEAD_IP=192.0.2.10
export RAY_PORT=26950
export NODE_IP=192.0.2.10

# Head 节点执行
ray start --head --node-ip-address="$NODE_IP" --port="$RAY_PORT" --resources='{"NPU":8}'

# 其余三个节点各自执行。NODE_IP 分别是该节点自己的地址。
ray start --address="$RAY_HEAD_IP:$RAY_PORT" --node-ip-address="$NODE_IP" --resources='{"NPU":8}'
```

四个节点连接后，在 head 节点设置运行参数。`COMM_IFACE` 会传给所有 Ray worker，需在四个节点上使用相同的网卡名。

```bash
export RAY_ADDRESS="$RAY_HEAD_IP:$RAY_PORT"
export RAY_NODE_IPS=192.0.2.10,192.0.2.11,192.0.2.12,192.0.2.13
export COMM_IFACE=eth0
export EXTENSIONS_DIR=/shared/dsv4/extensions/run-01
export OUTPUT_ROOT=/shared/dsv4/runs/run-01
ray status --address="$RAY_ADDRESS"
```

`EXTENSIONS_DIR` 使用本次运行专用的扩展缓存副本。`OUTPUT_ROOT` 由启动器创建，运行前应尚未存在。启动器会校验 Ray 中恰好有四个各注册八张 NPU 的节点。

```bash
python launch_grpo.py --profile baseline50 --example
python launch_grpo.py --profile baseline50 --dry-run
python launch_grpo.py --profile baseline50 --check-config
python launch_grpo.py --profile baseline50 --launch
```

## 审阅训练配置

| 配置 | 审阅要点 |
| --- | --- |
| 数据和训练 | Geo3K 准确率奖励、batch 64、每个 prompt 采样 8 次、BSHD，以及 Actor/Ref 的 PP4 和 EP8 |
| 推理和权重同步 | IE3、safetensors 初始化、TP1/DP32/EP32、BF16 KV、sleep level 2 和 Logprob |
| 分布式 | Ray、TransferQueue、HCCL / Gloo 和通信网卡 |
| 数值对齐 | `DSV4_ALIGN_*`、固定分块 GEMM、SMLA 与压缩器配置，随当前基线保留 |
| 两个 profile | `checkpoint` 每 5 步评测、每 20 步保存。`baseline50` 每 10 步评测、关闭保存和恢复。 |

## 验证状态

- 历史 boundary05_ckptpp4 的 step 19 Pearson 为 0.9975802302360535，另有 global_step_20 checkpoint 目录。尚未复验 checkpoint 恢复。
- 12 月 12 日晚的四机运行达到 step 50，Pearson 为 0.9980226159095764。该轮沿用完整 BF16、IE3 与 sleep 2，每 10 步验证，关闭 checkpoint 保存。
- 本入口已在旧镜像中通过 266 项参数的 Hydra 合成，验证了四机八卡、PP4、Rollout TP1/DP32/EP32、BSHD、sleep 2，以及评测与保存间隔。此次检查为 CPU-only。由新入口发起的四机复跑仍待执行。
- `baseline50` 也已在 `torch-npu 2.10.0.post4`、Transformers 5.14.1 的旧镜像中完成 CPU-only Hydra 合成。正确解析为 100 步上限、每 10 步评测、关闭保存及恢复。该验证仅编译配置。
- 四个节点的旧容器使用同一 Docker 镜像 ID。公开镜像引用和历史覆盖层的可下载版本仍待落实。
- 最终 veRL 补丁已在隔离索引重放。公开 Processor 和公开 Geo3K 产物在同一个 post4 CPU 容器中通过 `baseline50` Hydra 合成及 veRL `RLHFDataset` 输入检查。训练、评测各抽取 16 条样本，经实际视觉提取入口验证图像、视觉 token 展开与折叠。此容器仍使用历史原生库。
- 已核对公开量化模型全部 48 个分片的文件头。按原分片布局重建 BF16 的预计载荷约 609 GB，输入与输出共约 777 GB。全量 BF16 转换和模型加载仍待验证。
- 本目录的准确率奖励与历史回调的代码结构一致。四组合成答案及非法来源检查的结果相同。
- 公开 IE3 源码构建的 vLLM Ascend 0.30.0 wheel 已在另一套无设备 post4 容器离线安装，扩展与 OPP 加载通过，`npu_hc_post` 注册成功。
- 移除五项视觉边界和 runner 张量转储配置。参数对照确认其余启动参数一致。精简版的 CPU 检查通过公开 Dataset、重建扩展路径和 `baseline50` 配置合成。
- 在旧 post4 CPU 容器对比了移除六项诊断配置前后的两个 profile。除预定删除的环境变量及每次运行随机生成的标识外，Hydra 配置相同。旧容器启动钩子仍使用的 Level 3 配置保留。
