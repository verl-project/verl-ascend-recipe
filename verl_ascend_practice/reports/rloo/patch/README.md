# 实验补丁说明

本实验使用的 verl 基准提交为 `1a8a0f5ffd9d3f169ae4432b68526233ba028102`。

实验服务器上的启动脚本和 verl 代码在训练期间经过修改，但对应的可发布补丁文件尚未归档到本仓库。本目录目前不提供可执行的 `git apply` 补丁；此前指向 `/workspace/rloo/rloo/patch/` 的命令引用了不存在的文件，已删除。复现实验前应先取得当时的代码快照，并单独审查改动。

配方中的 Qwen3 非 thinking 设置已写在 [`rloo/run_qwen3_8b_rloo_fsdp_npu.sh`](../../../../rloo/run_qwen3_8b_rloo_fsdp_npu.sh) 中。训练结果不能归因于尚未提交的算法改动。
