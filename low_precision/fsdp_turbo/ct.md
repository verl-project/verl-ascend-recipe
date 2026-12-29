# Qwen3.5-35B-A3B 的 MXFP8 在线量化与路由重放

[启动脚本](examples/Qwen3.5-35B-A3B/run_qwen3_5_35b_fsdp_turbo_ct.sh) 使用 VERL 的 compressed-tensors 接口。加载原始 Hugging Face 检查点，Actor 在同步时为 rollout 生成量化权重和 scale。无需离线生成 ModelSlim 权重。训练侧由 FSDPTurbo 配置 Linear 和 MoE 的 MXFP8 计算，训练与推理均跳过 linear_attn。

## 环境

使用一台八卡 Ascend 服务器。先按 [VERL 的 Ascend 环境说明](https://github.com/verl-project/verl/tree/main/docker/ascend) 准备与设备匹配的 PyTorch、torch_npu、CANN、vLLM 和 vLLM-Ascend。安装支持 R3 的 FSDPTurbo、torchao-ascend、compressed-tensors 和支持 NPU 的 TileLang。vLLM V2 需支持返回路由专家，脚本已为该功能开启前缀缓存。两组均需要包含 Qwen3.5 R3 适配的 FSDPTurbo !687。此入口独立于本目录旧版安装脚本和补丁。

本草稿以 [VERL fd999d4a](https://github.com/verl-project/verl/commit/fd999d4aafc296496da94e455056410764669607)、[FSDPTurbo d2d4e6d8](https://gitcode.com/Ascend/FSDPTurbo/commit/d2d4e6d838e8bb2ae4a64fb3b682b238e647aba7)、[torchao-ascend 809b881e](https://gitcode.com/Ascend/torchao-ascend/commit/809b881ef6a9d53654ef17a0a406cc00a9e41aa8) 和 [vLLM-Ascend d332c00b](https://github.com/vllm-project/vllm-ascend/commit/d332c00bb4ddd0d02475f551d5449091e214c176) 为适配基点。已检查脚本参数，主线组合仍需八卡验证。

## 准备与运行

在 VERL 源码根目录准备 Geo3K。已有相同格式的文件时可跳过。

```bash
mkdir -p "$HOME/data/geo3k"
python examples/data_preprocess/geo3k.py --local_save_dir "$HOME/data/geo3k"
```

在本配方仓库根目录执行。将 MODEL_PATH 指向实际的原始模型目录。可通过 TRAIN_FILE 和 VAL_FILE 指定其他 parquet 文件。

```bash
export MODEL_PATH="$HOME/models/Qwen3.5-35B-A3B"
script=low_precision/fsdp_turbo/examples/Qwen3.5-35B-A3B/run_qwen3_5_35b_fsdp_turbo_ct.sh
bash "$script" --cfg job
TOTAL_STEPS=1 bash "$script"
```

默认采用静态微批。每步 128 条输入，每条生成 5 个回复。输入上限 2048，回复上限 6144，ignore_eos 开启。Actor、old logprob、Ref 的每卡微批分别为 4、1、2 条。训练使用 FSDP8 和 EP8，推理使用 TP1、DP8 和 EP8。R3 开启，bypass 关闭。训练保留主线 FP32 主参数默认值，Actor 梯度归约为 BF16。默认关闭评估和保存检查点。

## 可选优化

只有以下四个改动都在当前 Python 环境中时再设置 MXFP8_OPT=1。

| 组件 | 额外行为 |
| --- | --- |
| [VERL 集成分支](https://github.com/JingSiyu1/verl/commit/4e9f50ee9bb5142ff8f450bd7288e32658af7bc3) | 导出前将 NPU 上的 FP32 权重转换为 BF16，按目标 EP 端点筛选专家。无法验证静态归属时回退全量导出。 |
| [FSDPTurbo !687](https://gitcode.com/Ascend/FSDPTurbo/merge_requests/687) | 在一次前反向窗口内复用支持低精 AllGather 的权重量化结果。 |
| [torchao-ascend !377](https://gitcode.com/Ascend/torchao-ascend/merge_requests/377) | 在同一次注意力调用内复用 QKV 输入量化结果，支持低精度 AllGather 的延迟搬运。 |
| [vLLM-Ascend #27956](https://github.com/vllm-project/vllm-ascend/pull/27956) | 对符合条件的 MXFP8 MoE AllGather 输入先排序，再显式量化。该开关不改变 MC2 路径。 |

```bash
# 普通缓存
bash "$script" --mxfp8-opt 1 --total-steps 1
# 普通缓存和两类提前查询
bash "$script" --mxfp8-opt 1 --linear-pre-h2d 1 --expert-pre-h2d 1 --total-steps 1
```

优化组为 Actor 和 Ref 分别开启权重量化缓存。默认不设容量上限（`null`），按需分配，每次前反向窗口退出后释放缓存引用。显存紧张时可用 `--cache-bytes 536870912` 将每个引擎限制在 512 MiB。指定字节数时必须为正整数，超出预算的条目直接走原量化路径。可用 `--weight-cache 0` 关闭权重缓存和两类提前查询。

优化组默认在搬运后查询缓存。需要提前查询时，分别用 `--linear-pre-h2d 1` 和 `--expert-pre-h2d 1` 控制 Linear 和路由专家的延迟搬运。仅支持 native FSDP、CPU offload、按需低精度 AllGather 和 E4M3 的均匀分片。PyTorch 2.13 直接调用收集入口时才查询缓存，其他入口正常拷贝。命中时复用已有的 MXFP8 权重和 scale，未命中时走常规搬运与量化。单卡专家分片无跨卡聚合。关闭提前查询不会关闭普通缓存，也不会改变符合条件的单分片专家的量化模式。两个参数分别写入 Actor 和 Ref 的 `fsdp_config.linear_pre_h2d_cache` 和 `fsdp_config.expert_pre_h2d_cache`。旧版 `quantization_plan.extra_args.expert_pre_h2d_cache` 请迁移到引擎字段。通过日志的 `linear_pre_h2d_bound`、`expert_pre_h2d_bound`、`linear_pre_h2d_hits`、`expert_pre_h2d_hits`、`bypass_budget` 和 `peak_cached_bytes` 核对实际执行情况。

首步应核对路由重放、有效回复长度、训练和推理的 logprob 差、梯度范数、权重同步与八卡峰值显存。比较两组时固定初始模型和数据，记录实际生成 token 数。

命令行选项优先于同名环境变量。也可在默认组仅传单个 Hydra 参数做对照。

~~~bash
bash "$script" --total-steps 3 ++actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.explicit_mxfp8_ag_quant=True
~~~

显式设置 false 可覆盖旧版量化环境开关。该配置只影响符合条件的 MoE AllGather，保留 MC2 和已量化输入的处理方式。
