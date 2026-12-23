# verl 源码映射

估算器基线为 Ascend Recipe `d186dec`，真实调用链检查针对本地 verl `c41d5ef947633efd9a6d94c3e84d6cbcd92856fd`。估算器分支本身没有锁定 verl 版本。原 Recipe 基线 `80eb4f0` 中，DAPO 的运行与复现分别记录 `bcb6386`、`4f80e46`，OPD 记录 `release/v0.8.0`，MOPD 记录 `bc72e38`；这些版本的路径不能互相代用。

| 阶段 | 源码入口与调用关系 | 资源验证 |
| --- | --- | --- |
| 启动与资源池 | `verl/trainer/main_ppo.py` 的 `main → run_ppo → TaskRunnerV1.run` 调用 `PPOTrainer.init/fit`；资源池由 `verl/single_controller/ray/base.py` 的 `ResourcePoolManager` 和 `RayWorkerGroup` 管理 | 使用 Ray 实际 rank、卡号和池映射 |
| 初始化与加载 | `TrainingWorker.reset → FSDPEngine.initialize → _build_model_optimizer`；训练恢复由 `PPOTrainer._load_checkpoint` 管理 | 构造期参数、初始化和反序列化临时峰值须采样 |
| Rollout | `PPOTrainer._submit_batch_to_rollout` 提交生成，`_step_once` 从 TransferQueue 的 replay buffer 取样；名为 gen 的计时可能只是等待 | 用推理 worker 的实际时间、KV、批和队列计数拆分 |
| 旧策略 / Ref / Critic | `PPOTrainer._compute_old_log_prob / _compute_ref_log_prob / _compute_values`，Actor worker 的 `compute_log_prob / compute_ref_log_prob` 委托 `TrainingWorker.infer_batch` | 记录 TensorDict 输入、输出 Storage；检查 rollout 复用 logprob、adapter 共享 |
| Reward、Advantage | `_compute_reward_colocate` 按 reward loop 部署条件调用；`_compute_advantage` 计算优势；v1 中间数据以 `KVBatchMeta` 表示，旧接口使用 `verl/protocol.py::DataProto` | 按域记录 CPU、HBM、TransferQueue 资源 |
| Actor / Critic | `_update_actor / _update_critic → TrainingWorker.train_mini_batch/train_batch → FSDPEngine.forward_backward_batch/optimizer_step` | 实际微批、梯度累积、裁剪和优化器需 worker 采样 |
| 权重同步 | `ActorRolloutRefWorker.update_weights → FSDPEngine.get_per_tensor_param`，本地走 rollout adapter，分池走 `CheckpointEngineManager.update_weights` | 逐阶段追踪 export、bucket、loader，双版本驻留需要运行时记录 |
| Checkpoint / Validation | `PPOTrainer._fit → _save_checkpoint / _validate` | 独立于常规训练步统计 |
| 并行 | `FSDPEngine._build_fsdp_module` 区分 FSDP/FSDP2；其 mesh 和微批路径使用 Ulysses；`verl/utils/seqlen_balancing.py::rearrange_micro_batches` 作变长批划分 | AllGather、ReduceScatter、AllToAll 按 trace 和 rank 对齐；stream 与 allocator 释放保持独立 |
| Ascend 扩展 | 原 Recipe `DeepSeek-V4-Flash/examples/train_deepseek_v4_grpo_fsdpturbo_vllm_A5.sh` 显式配置 Turbo FSDP、EFSDP、EP、Ulysses 和预取，`Kimi-K3/patch/fsdpturbo.patch` 是另一兼容层 | 外部 Turbo hooks、kernel workspace 和其他 recipe pins 在未对照相应 checkout 时为 **UNVERIFIED** |

`--turbo-source` 可复核 `D:/code/FSDPTurbo-main-1215/FSDPTurbo-main` 中的 `FSDPParamGroup.unshard/wait_for_unshard/post_backward`、`expert_fully_shard_modules`、`chunkmoe_experts_forward_fn`、`kv_all_gather_forward_reduce_scatter_backward` 及 GLM/DeepSeek V4 的 CP 入口。符号已在本地源码中定位，对应 Recipe 的实际 hook/stream 路径和 NPU 峰值仍待 trace。

`memory_estimator/rl` 组合训练及推理存储，`core/parallel` 与 `training/memory` 估算分层、分片和工作区，`utils/profiler` 读取实际 trace 和 allocator snapshot。Portable estimator 的时间轴、静态 MoE 周期和 KV 布局是模型假设。实际调用点可由 adapter 复核；仅凭符号存在无法确认执行分支、shape、stream 或物理峰值，这些项按 **UNVERIFIED** 报告，直到实际观测。
