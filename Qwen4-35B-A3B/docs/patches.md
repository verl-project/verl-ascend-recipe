# Qwen4-35B-A3B 四仓补丁技术说明

这组补丁让 rollout、actor 重算和训练更新能对同一批回答逐 token 比较 log-prob。重点是让三条路径使用相同的 prompt 边界、权重视图和浮点归约顺序。是否达到逐位一致，仍需按[训推一致性检查](zero_mismatch.md)在目标设备上验证。

## 从一次训练步看四仓分工

| 阶段 | 主要入口 | 传给下一阶段的内容 |
| --- | --- | --- |
| 生成请求 | [verl](../patch/verl.patch) 的 `agent_loop.py`、`vllm_async_server.py` | prompt token、采样参数 |
| 调度和生成 | [vLLM](../patch/vllm.patch) 的 `scheduler.py`、`model_runner.py` | 每个请求的逻辑起点、本轮 token 数、prompt 长度和图类型 |
| NPU 执行 | [vLLM-Ascend](../patch/vllm_ascend.patch) 的 `gdn.py`、`qsa.py`、`hc_fused.py` | 按请求布局计算的中间状态与输出，供 rollout 采样和计算 log-prob |
| 重算与更新 | [FSDPTurbo](../patch/fsdp_turbo.patch) 的 `modeling_qwen4_moe.py` 和 verl 的 `fused_lm_head.py` | actor 重算的 old log-prob、更新前向的 log-prob 和梯度 |
| 权重同步 | verl 的 `transformer_impl.py`、`qwen4_ple.py` | 按 rollout 所需名称、分片和精度导出的权重 |

例如，一个未填充的 1024-token prompt 进入模型时，GDN 使用前 992 个 token 做分块计算，保留最后 32 个 token 走递推路径。QSA 的稠密区间则按整条序列的逻辑位置计算。如果回答使总长度超过 2048，后续位置进入稀疏路径。两个边界服务于不同的算子。

## verl 负责数据、权重和比对

- **输入与调度。** `padding.py` 在去除 padding 前记录 `q4_prompt_tokens`。`transformer_impl.py` 读取有效 prompt 长度，将完整长度传给 `q4_hc_prompt_tokens`，将分块长度传给 `q4_phase_prefix`。同步训练使用 TransferQueue 且未开启 DAPO 动态采样时，worker 完成通知可提前唤醒轮询。样本是否可用仍由队列元数据判定。
- **初始化与 PLE 同步。** 对非 LoRA、非只做前向的 `qwen4_moe`，rank 0 读取 checkpoint，其余 rank 在 meta 设备构建模型。`iter_ple_shards` 按 checkpoint 的 BF16 表分片，逐段从持有对应行的 rank 广播所需数据。当前支持复制的参数或单个 mesh 轴按第 0 维分片。`linear_attn.A_log` 同步时采用 actor 前向的 BF16 视图。
- **打分与证据。** `q4_lm_head.Score` 使用 FSDPTurbo 的 `q4_vocab_mask.restrict` 屏蔽词表中的 248056、248057，再调用 vLLM-Ascend 的 `compute_token_logprobs`。该路径要求温度为 1，且没有 top-k labels、bias 和 softcap。`q4_logprob_evidence.capture` 在 `trainer_base.py` 比较 rollout 与 old，在 `losses.py` 比较 old 与 update。`q4_policy_snapshot` 另存诊断所需的 prompt 和部分权重。

## FSDPTurbo 负责 actor 前向与反向

- **注意力。** `q4_actor_indexer.select` 从 actor 自己的隐藏状态生成索引。`q4_ple_projection.project` 处理 QKV 投影后的归一化和旋转位置编码。模型把注意力拆成四份，按序列长度选择下表的实现。`q4_sparse_backward`、`q4_four_sparse_grad` 等模块负责对应反向计算。
- **GDN 与 PLE。** `q4_actor_gdn.gdn` 在前向中使用 AscendC 卷积、分块前缀和递推算子。`q4_autograd.Recompute` 保存输入，反向时通过分解实现重建梯度路径，分块计算由 `q4_chunk_gdn` 提供。`q4_ple_projection.ple` 同样区分融合前向与反向重算。
- **归约顺序。** 专家并行的 `dispatcher.py` 保留四份投影结果，模型分别加上共享专家贡献。MoE 和注意力输出均按 `(0 + 2) + (1 + 3)` 的顺序相加。调整分块或交换加法顺序可能改变 BF16 舍入结果。

| 去除 padding 后的序列长度 `t` | 额外条件 | actor 注意力路径 |
| --- | --- | --- |
| `256 ≤ t ≤ 2048` | 无 | `DenseShards` 合并四份稠密计算 |
| `t > 2048` | prompt 长度不超过 2048 | `AlignedSparseShards` 处理稠密前缀和稀疏后缀 |
| 其他 | 包括短序列和长 prompt | `q4_actor_attention.Attention` 逐份处理 |

## vLLM 负责调度、图选择与 TP 通信

1. 对 `qwen4_moe` 和 `qwen4_exp`，当投机解码和 prefix caching 均关闭时，`Scheduler._q4_clip_prompt` 将仍位于 GDN 分块前缀内部的调度终点向下对齐到 32 的倍数。`model_runner.py` 把调度区间传给注意力、GDN 和 TextGR。
2. `q4_decode_classes.route` 在满足模型、图尺寸、并行和批次条件时按每个请求的结束位置选择图。全部不超过 2048 时选稠密图，全部超过时选长序列图，混合批次用通用图。没有匹配的专用图时尝试通用图。
3. `parallel_state.py` 对 TP=4、BF16、二维且宽度为 2048 的输入做专门处理。行数在 6144 至 8192 且未使用量化 all-reduce 时，`q4_tp_pairwise.gather_pairwise` 收集四份数据，按 actor 的配对顺序相加并保留中间 BF16 舍入。其余满足分块条件的输入走分段 all-reduce。

## vLLM-Ascend 负责 NPU 算子及布局

- **GDN。** `q4_phase_gdn.prefix_length` 使用 `max(0, (prompt_tokens - 1) // 32 * 32)`。`make_plan` 对照调度区间与实际请求长度，检查分块边界。`prefix_forward` 的末状态供后续递推使用。actor 和 rollout 共享这份前缀逻辑。
- **QSA。** `q4_prefill_rows` 按逻辑位置划分 prefill 行。`q4_sparse_attention.sparse_rows` 根据 dtype、头数、KV 页形状和索引宽度选择向量计算、`q4_response_union` 或 `q4_virtual_sparse`。`q4_gbsa_whole_rows` 识别特定的 CANN v8 元数据布局，该代码对设备和算子版本敏感。
- **TextGR。** `q4_capped_textgr` 注册 `q4_a5::textgr_capped`。`q4_prompt_textgr.plan` 按 prompt 内的逻辑位置安排宽块，普通块调用 `q4_textgr_chunks.forward`。actor 通过 `q4_textgr_backward` 保存反向所需的中间结果，通用路径位于 `q4_textgr_generic`。默认使用 [Python 分块实现](../ops/q4_textgr_chunks.py)，仍需 CANN 算子。
- **内存。** `device_allocator/camem.py` 使用非锁页 CPU 备份，并在设备与主机间复制时传入目标缓冲区字节数、检查 ACL 返回值。

## 复现与排查

[安装脚本](../install.sh)从 [版本清单](../REQUIRED_VERL.txt) 读取四个基线和预期 Git 树。补丁应用到各仓的暂存区，可在 `$WORKSPACE_DIR` 下执行 `git -C FSDPTurbo diff --cached --stat` 查看改动。对照原始 6645 快照时，先按模块职责定位文件，原始快照中的实验编号已从模块名中移除。

- **导入失败。** [env.sh](../env.sh) 依次加入 TextGR 目录、verl、FSDPTurbo、vLLM、vLLM-Ascend。例子中的 `q4_*.py` 多位于各仓根目录。两份 `q4_vision.py` 必须相同，否则 Python 搜索顺序会影响加载结果。源码准备后可按 [README](../README.md) 运行 CPU 测试，检查跨仓导入和同名模块。
- **训练初期就出现差异。** 先检查单序列 micro-batch、有效 prompt 长度、`Q4_LEVEL` 日志及完整权重来源，再按 [old 和 update 的比对口径](zero_mismatch.md) 分阶段定位。首个更新后才出现差异时，优先核对 PLE 分片、`A_log` 的精度和 rollout 权重重载。
- **切换硬件或镜像。** 保留 `environment.json` 和[镜像摘要](images.md)，核对扩展加载与 TextGR 实现。只有设备实际执行才能验证算子兼容性、数值一致性和[整步吞吐](performance.md)。
