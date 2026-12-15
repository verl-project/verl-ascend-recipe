# 验证报告

基线 Ascend Recipe `d186dec`，源码 checkout verl `c41d5ef947633efd9a6d94c3e84d6cbcd92856fd`。FSDPTurbo 使用本地 `FSDPTurbo-main-1215/FSDPTurbo-main` 源码包。

| 检查 | 结果 |
| --- | --- |
| Python 3.10 / 3.12 `python -m unittest discover -s memory_estimator/tests -q` | 各 69 项通过，覆盖既有 portable 路径和新的 Mock Worker、DAG、Storage、校准与搜索 |
| Ruff 0.14.10 `ruff check .` 与 `ruff format --check .` | 通过 |
| verl 实际 Hydra 配置 | 从本地 `verl/trainer/config/ppo_trainer.yaml` compose，解析后以小模型和 2 卡配置运行新 CLI，报告 8.928 GiB 模型估算值 |
| 静态源码检查 | 33 个 verl 和 8 个 Turbo 符号定位成功 |
| 真实 Actor/Rollout/Critic 训练、Ascend/GPU 采样、端到端开销与误差 | **UNVERIFIED**。当前 Windows 工作区只有源码及 CPU 验证环境，没有可用的 NPU/GPU 训练运行时和设备采样数据 |

Hydra smoke test 使用 `trainer.n_gpus_per_node=2`、`algorithm.adv_estimator=grpo`、`critic.enable=false`、`actor_rollout_ref.rollout.name=vllm`、`actor_rollout_ref.model.path=tiny-local-example`，以及 4 prompt、64/32 token 上限和 2 样本每卡微批。8.928 GiB 包含按预算配置的推理缓存及模型化的运行时项。它是估算器输出。

实机验收需要同一任务的 verl 配置、模型配置、真实 rank/设备映射、软件栈版本、worker allocator 与设备计数以及 rollout/actor/同步 trace。采集校准和独立验证两组负载，分别报告峰值误差、吞吐和采集开销。旧版 trainer、原生 OPD/MOPD/Reward 推理资源池以及未观测的 Turbo stream/kernels 暂未达到最终验收范围。
