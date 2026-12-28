# 长序列全参 Actor 与注意力显存

Run the following commands from the repository root. CSV is written to stdout. The offline HTML report uses the default sweep and requires a new output file.

```bash
python -m memory_estimator.attention_profiles --tokens 262144 524288 1048576 --world 128 --cp 8 --chunk 512
python -m memory_estimator.attention_profiles --model Kimi-K3 Kimi-K3.1-Pro Hy4 GLM-5.3 --tokens 1048576
python -m memory_estimator.attention_profiles --html report.html
python -m unittest memory_estimator.tests.test_attention_profiles
```

所有新模型数字都是张量规模估计。CPU 测试对照实际分配字节数，未运行新的 Ascend 注意力算子。
旧的 DeepSeek 在 8 机上计算第 1 层，其余 39 层只分配静态状态。
它不校准本报告中任何其他模型的工作区。1M 表示 1048576，extrapolated 标记超出配置位置范围的估算。

## 训练口径

- batch 1，BF16 参数和梯度，CPU 保存 FP32 主权重和 Adam 两个矩。设全模型参数量 P，路由专家 R，大表 E，总卡数 W。
  理想全分片静态状态为 4P/W，主机 Adam 平均每进程 12P/W。每节点 16 进程时后者乘 16。
  仅专家和大表分片时，普通参数 P−R−E 在每卡复制。路由专家按整专家分配，最忙卡每层持有 ceil(专家数/W) 个专家。
  这是目标布局，未验证框架是否支持相应 EP 和 CP 组合。单独的 routed_only_floor_GiB 可绕开总量取整误差。
- Qwen4 的约 35B 主干加约 20B 行分片 n-gram 表，排除约 2B MTP。若改为复制大表，128 卡每卡另增约 73.92 GiB。
  Kimi 2.8T 和 Hy4 770B 使用模型卡约数，差分得到的普通参数量存在显著不确定性。
  Kimi 仅专家部分为 92×896×3×3584×3072 个参数。8 机理想全分片仅此就需要每卡 79.24 GiB。
  对照上轮 61.27 GiB 设备，该布局需要更多卡或卸载权重/梯度。仅卸载优化器仍不足。
- 每卡序列长度 L=ceil(T/CP)。一份 BF16 残差为 2×L×隐藏宽度×流数，Qwen4、Hy4、DeepSeek V4.1 按 4 流。
  全层输入假定每层恰存一份，不涵盖 AttnRes 历史、MoE 中间量、通信和临时拷贝。
  PPO 序列向量沿用原实验的每 token 16 字节。所有列可单独分析，生命周期有重叠，禁止直接求和当成峰值。
- layer_history 表示重算一层时保留完整本地 KV 或压缩潜变量。delta_boundaries 假设单个线性层每块保存一个 FP32 循环矩阵。
  qkv_output 是当前块 Q、紧凑 KV 和输出形状的合计，线性层和全注意力层取较大者，未计门控和展开的多头 KV。
  dense_logits 是每层显式物化 BF16 全矩形得分的反事实对照。selected_logits_tile 按选中上限保留一个查询块的 BF16 得分。
  online_score_tile 只计算单个 FP32 得分块。以上均不代表实际 fused kernel 会分配对应大小的 HBM。
  topk_int32_tile 按展开 token ID 计，QSA 若只保留块号，索引量可缩小到约四分之一。

## 推理与计算口径

- rollout 为单条序列全模型常驻缓存，未按卡切分。MHA、GQA、MQA 每层每位置 2 个 BF16 KV 向量乘 KV 头数。
  滑窗只留窗口内的 KV。MLA/DSA 按 512 维潜变量及 64 维 RoPE 存储，索引生产层额外保留 128 维 BF16 键。
  共享索引只缩减索引键的份数。QSA 每 4 个位置保留一个索引键，原始 GQA KV 仍常驻。
- GDN/KDA 每个值头保存一个 128×128 FP32 矩阵，宽度 4 的因果卷积保存最近 3 个 BF16 输入。
  实际内核的状态精度、填充、量化、分页、卷积预留和前缀共享都会改变结果。
- QK 配对上界按每个查询头累加因果可见的键数。DSA 限 2048，QSA 另计最多 3 个未完成块内位置。
  DeepSeek V4.1 按 40 层 128 滑窗、18 层半速与 20 层全速压缩候选、最多 512 个选中键估算。
  仅保存 3 个半速和 1 个全速 KV 来源、3 个半速和 5 个全速索引来源。未计候选池暂存和 Engram 运行时。
  配对数排除了索引扫描、线性递推、不同头维度、FFN 与通信。不能换算成吞吐加速比。

## 配置依据

- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 与 [QSA 配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)，30 层 GDN 加 10 层 QSA。
- [Kimi K3](https://huggingface.co/moonshotai/Kimi-K3) 和 [K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json)，69 层 KDA 加 24 层 Gated MLA 或 Gated DSA。
- [腾讯 Hy4](https://huggingface.co/tencent/Hy4/blob/main/config.json) 和 [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json)，78 层中 21 层创建索引、57 层复用。Hy4 的 iHC 与 GLM 的普通残差单独计算。
- [Falcon-7B](https://huggingface.co/tiiuae/falcon-7b/blob/main/config.json) 作为 MQA 对照。
- 其余结构来自服务器 checkpoint 下对应配置。GLM-5.2、GLM-5.3-BF16、GLM-4.5-Air-Base、Qwen3.6-35B-A3B、Qwen3.8-27B、Olmo-3-7B-Instruct 读取 safetensors 张量形状，排除视觉与 MTP，GLM-5.x 排除第 78 号附加层。
  DeepSeek V3/V3.2 按主干投影及 FFN 矩阵计算，忽略归一化和小型偏置。
  DeepSeek V4.1 在 128 卡时沿用 EP128 记录的混合精度静态状态。Llama-3.1-8B 按文本主干配置计算。
