# RLOO 补丁

适用基准：verl `1a8a0f5ffd9d3f169ae4432b68526233ba028102`。

- [`verl_qwen3_8b_rloo_model.patch`](verl_qwen3_8b_rloo_model.patch) 来自此前提交的模型示例补丁，给 verl 自带的 Qwen3-8B RLOO 示例添加 `trust_remote_code` 和非 thinking 设置。当前配方的[运行脚本](../../../../rloo/run_qwen3_8b_rloo_fsdp_npu.sh)已经包含这些设置，运行配方时无需应用此补丁。
- [`verl_rloo_vectorized.patch`](verl_rloo_vectorized.patch) 修改 verl 中已有的 `rloo_vectorized` 优势估计器，用 `scatter_add` 汇总组内分数与数量，并支持可哈希的 prompt ID。此补丁依据上述基准版本重新生成；报告中的 100 步训练使用 `rloo`，未使用 `rloo_vectorized`。

在 verl 检出目录中，先将 `RECIPE_REPO` 指向本仓库，再按需检查和应用补丁：

```bash
RECIPE_REPO=/path/to/verl-ascend-recipe
git apply --check "$RECIPE_REPO/verl_ascend_practice/reports/rloo/patch/verl_qwen3_8b_rloo_model.patch"
git apply "$RECIPE_REPO/verl_ascend_practice/reports/rloo/patch/verl_qwen3_8b_rloo_model.patch"
git apply --check "$RECIPE_REPO/verl_ascend_practice/reports/rloo/patch/verl_rloo_vectorized.patch"
git apply "$RECIPE_REPO/verl_ascend_practice/reports/rloo/patch/verl_rloo_vectorized.patch"
```

只需其中一份补丁时，执行对应的两条命令。撤销时使用 `git apply -R <补丁路径>`。
