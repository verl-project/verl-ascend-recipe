# HunYuan4 Top64 GRPO on Ascend 950DT

本配方用于 4 台各 8 张 Ascend 950DT 的图文强化学习，使用 78 层 BF16 HY4-VL Top64、verl V0 trainer、Megatron 和 vLLM V2。只覆盖从模型权重开始的新训练。输入为每题至多一张图片的 CountBenchQA 数据，推理返回原始分布 logp 和逐 token 专家 ID。

## Required `verl` version

[REQUIRED_VERL.txt](REQUIRED_VERL.txt) 固定的 07ba1a85 仅是 [R3 与温度缩放补丁](patch/verl.patch) 的公开兼容性检查点。历史训练使用 0.10.0.dev0 的 HY4 定制源码，未记录原始 Git commit。**仅安装公开版本无法复现训练。** 需要已授权的 HY4 运行环境，包含适配原生处理器、图文占位符、CPU 主权重导出和增量同步的 verl 基线。以 [文件指纹](patch/sha256.json) 的 before 字段确认版本。after 字段用于核对镜像实际加载的代码。

**vLLM-Ascend 依赖私仓。** 本目录不分发私仓源码、补丁、仓库地址、凭据或镜像。需自行取得授权版本及匹配 CANN 9.1.0 的原生算子，支持 HY4-VL、V2 多模态 mRoPE、返回真实路由、按 EP 装载权重、分离采样约束与原始打分、分级睡眠和恢复。公开同名包未经本配置验证。运行环境还需提供模型注册、视觉编码器、`hy4_media_spans` 和 `top32_countbenchqa_weighted_reward`。后者提供 `score_components(solution_str, ground_truth)`，返回严格正确、合法 boxed 和 0.9 × 正确 + 0.1 × 合法格式的加权分。

## 代码与补丁

| 仓库 | 配方基线 | 修改范围 |
| --- | --- | --- |
| verl | 有 HY4 前置适配的 0.10.0.dev0，见文件指纹 | [路由记录与 logits 温度缩放](patch/verl.patch)和[训练增量](patch/verl-hy4.patch)，包含样本配对、提示词视觉布局、重打分及同步版本 |
| Megatron-LM | ba7b5ebce12af60627a80985792a1449ce45f46c | [CPU offload、PP 通信、梯度类型及 MoE 合并](patch/megatron-lm.patch) |
| Megatron-Bridge | fcbb6031103d0ca845c1a54d4fee55ecfcca17b6 | [CPU 权重映射与进程组](patch/megatron-bridge.patch) |
| MindSpeed-Bridge | HY4-VL 分支 1b58158f1a8f998430dd5a352799839b2e7a0c10 | [视觉序列并行、DSA、SwiGLU](patch/mindspeed-bridge.patch) |
| vLLM core | ced6857afa0ea7b2e3f0846a62e1394e90f15607 | [V2 位置、权重切片和算术对齐](patch/vllm.patch) |

以上基线的模型补丁已包含 CPU 参数锁页开关和 DSA 越界修复。使用已内置补丁的授权镜像时直接进入数据准备。源码方式只在专属副本操作。把下列变量设为相应源码根目录，verl 的 16 份文件需先对应清单中的 before 版本。默认仅检查，确认后在原命令末尾追加 `--apply`。运行时需让 Python 优先导入这些副本，设置 `HY4_ACTIVATE` 指向环境激活脚本。

```bash
python3 apply_patches.py --verl "$VERL" --megatron-lm "$MCORE" \
  --megatron-bridge "$MBRIDGE" --mindspeed-bridge "$MSBRIDGE" --vllm "$VLLM"
```

### verl 温度缩放回归测试

有梯度的 logits 可能是自定义 autograd 函数返回的转置视图。原地除法会触发 PyTorch 的视图保护，导致训练在更新前失败。[verl.patch](patch/verl.patch) 对有梯度的 logits 做非原地除法，无梯度重打分继续复用原存储。该修复只需应用一次，不需要另行合入 verl。使用上面的安装器按顺序应用两份 verl 补丁后，可在加载相同依赖和源码副本的环境中运行以下测试。测试覆盖非均匀温度的前向结果、梯度与无梯度路径的存储复用，不启动分布式训练。

```bash
PYTHONPATH="$VERL:$PWD/runtime:$PYTHONPATH" python3 -m pytest -q tests/test_logits_temperature.py
```

## 数据与启动

准备带有 tokenizer、处理器和完整 safetensors 分片的原始 Top64 目录，使用与其对应的筛选训练集和 CountBenchQA Lite 验证集。Parquet 使用 verl 多模态格式，含 prompt、images、data_source、reward_model.ground_truth 和 extra_info.index。训练使用 no_think 模板。启动前检查索引 SHA-256 和所有分片是否存在。权重、数据、驱动均由运行环境提供。

每台机器使用一个独立的 ARM64 容器。共享输出卷支持硬链接和原子重命名，本机 checkpoint 卷各自独立、容器内路径相同且每机可用空间超过 1.5 TB。为每个容器预留 96 GiB 共享内存以及挂在 `/hy4-weight-spool` 的空 tmpfs，参考上限 1 TiB。使用可互通的业务网，预留 Ray 55051–55250、HCCL 55400–55599。以下地址使用文档示例网段，四机填写相同顺序，本机分别设置 NODE_RANK 为 0 至 3。

```bash
export NODE_IPS="192.0.2.1 192.0.2.2 192.0.2.3 192.0.2.4" NODE_RANK=0 IFACE=eth0
export MODEL_PATH=/model TRAIN_FILE=/datasets/train.parquet VAL_FILE=/datasets/val.parquet
export OUTPUT_ROOT=/output LOCAL_CKPT_ROOT=/checkpoints RUN_ID=run001
entry=examples/ray_start_4nodes.sh
```

1. 头节点执行 `bash "$entry" prepare`，在已挂载的共享根目录创建全新运行目录及[长跑开关](examples/features.json)。重复使用同一目录会退出。
2. 头节点在无设备环境执行 `bash "$entry" config` 解析配置，检查下表各项。此阶段需要完整运行依赖。
3. 资源就绪后先在头节点、再在三个工作节点分别执行 `bash "$entry" ray`，保持各进程前台运行。
4. 在头节点同一容器的另一个终端设置相同环境变量，执行 `bash "$entry" train`。入口核对 Ray 节点及资源后调用 [train.sh](examples/train.sh)。作业结束后由调度系统回收对应容器。

| 项目 | 配置 |
| --- | --- |
| Actor | TP4 / PP4 / DP2 / EP8 / ETP1，21、20、20、17 层，训练 micro-batch 1，重打分 16 |
| Rollout | TP4 / DP8 / EP32，FULL_DECODE_ONLY，KV 10 GiB，IPC 512 MiB |
| GRPO | 每步 32 题 × 8 条轨迹，提示和回复上限 1024 / 512，学习率 1e-5，冻结视觉塔及投影 |
| 内存 | 参数和 AdamW 状态在 CPU 上卸载，延迟初始化优化器，关闭激活卸载、重计算、快照与 profiler |
| 更新前检查 | R3，逐有效 token 用 FP64 计算概率 Pearson，要求大于 0.99 且有符号 logp 均差绝对值小于 0.01 |
| 保存 | 计划 120 步，每 10 步同步保存模型、优化器和额外状态。合并四机 DCP 后读回校验并发布到共享目录 |

## 历史验证范围

原环境首步 256 条轨迹、74,341 个有效 token，概率 Pearson 0.999531108，actor 减 rollout 的平均 logp 差为 −0.001185713，MAE 0.026349349。首步耗时 900.60 秒，包含更新和版本 1 热同步。重打分和更新各记录 32 份 rank 文件、616 条路由抽样记录。该数据只覆盖原环境首步。尚无本配方独立构建后跑满 120 步的结论。
