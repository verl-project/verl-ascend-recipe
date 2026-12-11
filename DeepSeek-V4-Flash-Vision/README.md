# DeepSeek V4 Flash Vision on Ascend

2026-12-11 更新。

本 recipe 在四台 Atlas A3（64 个逻辑 NPU）上运行 **DeepSeek V4 Flash Vision 全量 BF16 模型**的 GRPO。模型有 43 层、256 个 routed experts。Actor 使用 TP1 / PP4 / DP16 / EP16、CP1、原生 Attention 和 THD 输入，Rollout 使用 vLLM V1、TP8 / DP8 / EP64。启动时通过 `ROLLOUT_ENFORCE_EAGER` 选择 Graph 或 Eager。Graph 使用 `FULL_DECODE_ONLY` 和捕获尺寸 `[2,4,8,16]`，实际执行尺寸由各 rank 的工作量和通信组协商决定。

## 补丁和依赖

下表按执行顺序说明每项改动解决的问题。历史 NPU 数字标出比较对象；CPU 用例检验具体接口，不能据此推算四机 MAE 或吞吐。

| 触发条件与代码 | 省略后的后果 | 保留的处理及依据 |
| --- | --- | --- |
| 多图或追加图片。verl 的 `tokenizer`、`continuous_token_wiring`、`deepseek`、`agent_loop`，vLLM-Ascend 的 `mm_preprocess` | 文本 builder 无法编码追加图片。把相邻相同占位符合并，可能使两张图只剩一个位置。对已展开的 prompt 再找占位符也会失败。 | 从可信 processor 目录加载配套实现，保留 V4 EOS 和前缀规则，按完整图像块还原占位符并检查图片数。Rollout 直接识别已展开的块。CPU 用例覆盖相邻两图、占位符丢失和普通 processor。 |
| 四机 Actor 初始化及输入。verl 的 `transformer_impl`、`model_forward`、`util`，Bridge 的 `image_records`、Vision model | 在当前环境省掉注册会选中 `MLAModelProvider`。即使模型选对，通用 VLM 路径也可能传入 dense IDs，而图像记录按另一份 packed IDs 定位。 | 显式注册，按 HF 配置构造 Vision provider 并检查结果。把处理后的 patch、grid 和排列映射到同一份 token buffer，配置构造的 Bridge 按配置导出同步权重。四台新进程均复现了注册前后 provider 的变化；CPU 用例检查图像偏移和 grid 不匹配。 |
| 图像双向 Attention。vLLM-Ascend 的 `platform`、`scheduler`、`dsa_v1`，Bridge 的 `csa` 和 `csa_kvallgather_context_parallel` | chunk 边界切进图像时，早先的图像 token 看不到块尾。只使用文本的因果滑窗也会遗漏图像内可见的 key。 | 调度器在图像双向区间前截断或一次处理完整区间；Actor 按文档生成图像窗口。Rollout 的 ratio-4 prefill 仅重算实际索引越出原滑窗的行，并沿用该行的压缩 key。20 个同步/异步 CPU 调度用例覆盖边界。显式重算对吞吐的单项影响尚未测量。 |
| 视觉塔。两端的 `vision.py`、`attn_fused.py` 和 Vision model | 同一张图在 Actor 与 Rollout 上走不同精度的 RoPE、不同 Attention 布局或 SwiGLU，可能产生不同视觉特征并传入语言模型。 | 两端对齐 half-mode RoPE、RMSNorm、BSND v3 Attention 和 SwiGLU 的实现。依据是两端的算子调用和布局；历史四步结果未分离每个算子的 MAE 贡献。 |
| TP8 归约及小行数 BF16 投影。vLLM-Ascend 的 `model`、`projection` | 相同 `wo_b` 局部输出在 BF16 求和后不同。共享专家 gate/up、CV KV 和 C4 indexer 的小行数输入也可能因 GEMM 形状不同给出不同结果。 | 只把 TP 求和升到 FP32，再转回原 dtype；小投影统一到 16 行后切回真实行。Run69/70 的 `wo_b` 局部 Max 从 0.0625 降到 0；Run100/111 覆盖固定轨迹。16 行仅用于这些局部 GEMM，5/6/7 个请求仍可使用 Graph8。 |
| C4 页表示。vLLM-Ascend 的 `c4_pages`、`model_runner_v1` | 同一逻辑 KV 内容分布在不同物理页时，原生 C4 路径可产生不同 logits。仅固定 capture size 无法约束物理页分配。 | 校验块表，再按表顺序构造供原生算子读取的页和映射，保留无效页标记。Run101 有自然页与重排页对照；Run105 在混合 DP 上追加三轮通过。此处理有复制成本，尚无单项加速结论。 |
| 视觉路由及 PP4 重算。Bridge 的 `router`、Vision checkpoint 映射和 `attention` | 丢掉 `bias_vl` 或用文本 ID 表路由图像 token 会选错专家。PP 交错时只保存最后一次 forward 的 ID，较早 micro-batch 的 backward 重算可能使用另一批 ID。 | 加载 FP32 视觉偏置并区分图像与文本路由。将 IDs 绑定到各 micro-batch 的 packed metadata，重算到该层时恢复。本地用固定 Megatron 的 checkpoint 闭包验证了两种反向顺序。 |
| 尚待单独验证的 Rollout 路由选择。vLLM-Ascend 的 `fused_topk_router` | 撤销这一行后，支持视觉 hash 算子的硬件会恢复上游融合实现。上游已经传递 `bias_vl`；当前固定版本没有证据证明切回必然导致选错专家。 | 暂沿用历史验收环境的显式 sqrt-softplus 视觉路由。最小删除判据是只恢复上游分支，对同一组实际 logits 比较五类图像 sentinel 和文本 token 的专家 ID、权重，再通过既有固定轨迹完整 logits 门槛。 |
| EP64 的 Graph 模式协商。vLLM-Ascend 的 `model_runner_v1` | 只在 DP 组收集意见会漏掉同一 TP 组的其他 rank。参与同一 EP collective 的 rank 可能选择不同执行模式。 | 汇总 TP 与 DP 的 token 数和模式再统一选择。历史 Run105 的混合负载 4/5/6/7 实际协商到共同 Graph8，64 rank 有真实 replay 记录。 |
| 全量模型 offload。vLLM-Ascend 的 `camem` 和 verl 的 `megatron_utils` | Rollout sleep 和 Actor 参数备份都可能一次申请很大的锁页内存。历史 Actor 侧记录过 8 GiB 申请失败，Eager 也可触发。 | Actor 使用可分页备份。Vision Rollout 使用可分页备份和可复用的 16 MiB 锁页 DMA 缓冲，实际搬运时才申请；其他模型继续使用直接锁页搬运。CPU 用例检查双向分块、尾块和错误返回。此项针对内存可用性。 |
| 更新后的 Rollout。vLLM-Ascend 的 `expert_layout`、`rl_lifecycle`、`worker` 和 verl 的 IPC 接口 | 推理态专家权重的两条轴与 checkpoint 加载布局不同。若更新替换了参数存储或改变 stride，已捕获的图可能引用旧布局。 | 收桶前用转置视图恢复加载布局，沿用上游每轮一次的加载器安装和收完全部桶后的处理；Graph 模式在捕获后记录布局，同步后核对。CPU 两桶用例覆盖实际 verl IPC 回调顺序、写入值和存储地址。布局检查本身无法证明真实 replay。 |
| 更新前数值验收。verl 的 `trainer_base` 和 `debug/metrics` | 普通训练指标只记录差异。跳过 Actor 重算会让两份 logprob 来自同一侧，失去比较意义。 | 要求独立 Actor logprob；只统计 `response_mask` 内的位置，拒绝非有限值或总体 Probability MAE ≥ 0.01。全部、首个及后续响应 token 的 Probability/Raw MAE、P99、Max 和有定义的 Pearson 进入 trainer 日志。CPU 用例覆盖 padding NaN、有效位置非有限和禁用重算。 |
| EP 出现零 token。TransformerEngine-NPU 的 `ops/gemm.py` | 空专家也可能进入 NPU grouped GEMM 或权重梯度累加；零长度维度与非连续权重组合有底层算子失败风险。 | 前向直接返回对应形状和 dtype 的空结果，反向跳过零贡献的累加。CPU 用例检查两个 group type 的形状和非空回到原路径。 |

vLLM、Megatron Core、Megatron Bridge 和 TransferQueue 使用原仓源码。MindSpeed-Bridge 的 packed 位置、KV 通信和 mHC 的 PP 宽度使用固定版本已有实现。CountBenchQA 评分函数只负责示例数据的整数答案解析；换数据集时可替换。每个依赖的 commit、补丁 SHA256 和 processor 文件校验值见 [manifest](patch/manifest.json)。

| 组件 | 版本 / 要求 |
| --- | --- |
| 硬件 | Linux ARM64 / Atlas A3，四机，每机 16 个逻辑 NPU，每逻辑 NPU 64 GiB HBM |
| Python / Driver | 3.12.16 / 26.2.rc1 |
| CANN / ATB | 9.2.1 / 9.2.1 |
| torch / torch_npu | 2.10.0+cpu / 2.10.0.post7 |
| verl | 源码基线 `b151d444f4a7ebd9ed54cdbf0242ff572b9d7424` |
| vLLM / vLLM-Ascend | 0.30.0 版本元数据；使用 manifest 中的源码基线 |
| MindSpeed / MindSpeed-Bridge | 0.18.0 / 0.5.0；Bridge 分支 `26.3.0_v0.5.0`，固定提交 `626fd9220ad09e51babcd2f3b1306af394f3fed1`。[上游提交](https://gitcode.com/Ascend/MindSpeed-Bridge/commit/626fd9220ad09e51babcd2f3b1306af394f3fed1) |
| Megatron Core / Bridge | 0.18.0 / 0.5.0 |
| TransformerEngine NPU | 2.17.1 版本元数据；使用 manifest 中的源码基线及匹配扩展 |
| Transformers / Ray / TensorDict | 5.10.0 / 2.48.0 / 0.10.0 |
| Triton Ascend / flash-linear-attention | 3.6.0.post2 / 0.5.2 |

## 准备与应用

在四个节点上使用相同的源码路径、Python 环境和编译扩展。将各仓库放在 `DSV4_WORKSPACE` 下，根据 manifest 中的 `base_commit` 或 `unpatched_dependencies` 检出对应版本。在共享源码目录上只需应用一次。以下目录均可替换。

```bash
source /usr/local/Ascend/cann-9.2.1/set_env.sh
export DSV4_WORKSPACE=/workspace/dsv4-vision
export RECIPE=/path/to/verl-ascend-recipe/DeepSeek-V4-Flash-Vision
set -e
components=(vllm-ascend mindspeed-bridge verl transformer-engine-npu)
for component in "${components[@]}"; do
    git -C "$DSV4_WORKSPACE/$component" apply --check "$RECIPE/patch/$component.patch"
done
for component in "${components[@]}"; do
    git -C "$DSV4_WORKSPACE/$component" apply "$RECIPE/patch/$component.patch"
done
```

准备完整 BF16 权重、对应的 tokenizer 配置和配套的 `DeepseekV4Processor`。模型侧三个文件 `processing_deepseek_v4.py`、`image_processor.py`、`encoding_dsv4.py` 需放在同一目录，默认读取 `MODEL_PATH`，也可通过 `DSV4_PROCESSOR_DIR` 指向单独的目录。如果权重分发包缺少这些文件，可将固定版本的 processor 补丁下载到本地，在空 processor 目录中执行 `git apply /绝对路径/processor.patch`，并按 manifest 核对三个文件。只从可信来源加载 processor。[配套 processor 源码](https://raw.githubusercontent.com/verl-project/verl-ascend-recipe/80fc923513f0e7c27dcc1f6a8cd3435ec0c5bc3c/DeepSeek-V4-Flash-Vision/patch/processor.patch)

示例数据为 CountBenchQA，使用 verl 格式的 `train.parquet` 和 `val.parquet`，须包含 `prompt`、`images` 和 `reward_model.ground_truth`。训练脚本使用同目录的整数答案评分函数。[CountBenchQA reward](countbenchqa_reward.py)

## 启动四机 RL

在启动 Ray 前，四台机器均需 source CANN，激活相同 Python 环境，并按网络设置 HCCL / Gloo 网卡。准备专用 Ray 集群：

```bash
# 头节点：HEAD_IP 替换为实际头节点 IP
ray start --head --node-ip-address="$HEAD_IP" --port=6379 \
  --num-gpus=0 --resources='{"NPU":16}'

# 其余三个节点：NODE_IP 替换为各自 IP
ray start --address="$HEAD_IP:6379" --node-ip-address="$NODE_IP" \
  --num-gpus=0 --resources='{"NPU":16}'
```

然后在头节点运行：

```bash
export DSV4_WORKSPACE=/workspace/dsv4-vision
export RECIPE=/path/to/verl-ascend-recipe/DeepSeek-V4-Flash-Vision
export MODEL_PATH=/models/DeepSeek-V4-Flash-Vision-Exp-bf16
# 若 processor 与权重分开存放，设置 DSV4_PROCESSOR_DIR=/models/DeepSeek-V4-Processor
export DATA_DIR=/datasets/countbenchqa
export DSV4_PERF_DIR=/logs/deepseek-v4-vision/my-run

# Graph（默认）
ROLLOUT_ENFORCE_EAGER=False bash "$RECIPE/run.sh"

# 若需 Eager，另一次启动时设置 ROLLOUT_ENFORCE_EAGER=True
```

`DSV4_PERF_DIR` 是日志目录占位配置，脚本会创建目录并传给 Ray worker。trainer.log 记录头节点训练输出，该路径在每个节点上都必须可写，也可以使用共享日志挂载。其他模型、数据、processor 和源码路径必须在所有节点上可用。

默认运行 3 step，`train_batch_size=64`、`rollout.n=8`，即每批 64 个 prompt、512 条采样轨迹。prompt / response 上限均为 1024，正常 EOS，不保存 checkpoint。可通过脚本末尾的配置覆盖，例如 `bash "$RECIPE/run.sh" trainer.total_training_steps=100`。Graph / Eager 模式必须在引擎初始化前选择，不支持在运行中的引擎上切换。

## 验证范围

历史四机全量模型在原生 Actor Attention、V1 Graph 配置下完成四个 RL step。四步有效响应 token 的 Probability MAE 分别为 0.006740、0.006617、0.006801、0.007011，前三次 Actor 更新后的下一轮均观察到真实 Graph replay。首响应 token 的误差需单独评估。这组数据来自精简前的运行环境。

本次拆分将图像调度和 PP4 路由恢复迁到模型适配仓。对应代码的四机验收项是用同一轨迹复核概率，再检查一次 Actor 更新后的权重同步和下一轮实际 Graph replay。
