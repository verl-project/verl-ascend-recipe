# 搜索和校准

以 [源码映射](VERL_SOURCE_MAPPING.md) 中的模型、角色及 worker 布局为输入。候选先接受并行整除和模型配置验证，再计算逐卡显存、KV 适配与阶段用时。有效训练 tokens/s 作为主指标，峰值作为次指标。没有实测负载和速率时，推荐只作为模型候选。

使用独立观测按硬件、软件版本及配置分组拟合残差，保存样本和前后误差。后续观测可以重跑搜索更新排序。搜索只生成建议，配置应用和真实训练仍由调用者管理。

`--search` 接受 native `grid` 和 `max_candidates`；缺失时间先验时按容量和显存排序。有独立的资源分组校准样本时，在部署中设置 `calibration_profile`，并在搜索输入中提供 `residual_samples`（每条包括 profile、stage、predicted_allocated_bytes、measured_allocated_bytes）。容量判定采用原始峰值与校准峰值中较大者。分池卡数配比可沿用现有 service rates 搜索。
