# DeepSeek V4 source publication (2026-12-04)

Paired branches: [verl](https://github.com/verl-project/verl-ascend-recipe/tree/rl-zero-mismatch-verl) and [vllm-ascend](https://github.com/verl-project/verl-ascend-recipe/tree/rl_zero_mismatch_vllm_ascend).

This publishes the existing remote experiment; it does not claim complete GRPO acceptance. The latest handoff (0031) records two of twenty optimizer updates, with raw FP32 bit equality for the reported recomputation and gradient-enabled paths. No final twenty-update acceptance receipt was available when packaging. Earlier NLL experiments are separate evidence. Historical strict FP64 auxiliary failures and a serving shutdown failure remain documented in the verl example README. No training or NPU test was started for publication.

## Checks run for this snapshot

Inside the prepared container, source `.deepseek_v4_diff0/env.sh`, explicitly set `VIRTUAL_ENV=$DIFF0_ROOT/.venv`, and use `uv run --active --no-project --no-sync`:

```bash
# From the verl repository:
uv run --active --no-project --no-sync python -m pytest -q -p no:cacheprovider \
  tests/workers/test_engine_batch_invariant_on_cpu.py \
  tests/workers/test_deepseek_v4_*_on_cpu.py \
  tests/workers/test_fsdp_turbo_dtype_units_on_cpu.py
# From the vllm-ascend repository:
uv run --active --no-project --no-sync python -m pytest -q -p no:cacheprovider \
  tests/ut/models/test_deepseek_v4_expert_counts.py tests/ut/ops/test_layernorm.py
```

Results: verl **79 passed, 30 warnings** (30.96 s); vllm-ascend **17 passed, 4 skipped, 18 warnings** (0.19 s). The first invocation selected the wrong virtual environment and failed because pytest was absent; the commands above corrected that selection. Skipped tests are not passing NPU evidence.

Ruff check passed on changed Python files and new experiment/tests using each remote repository's own configuration. All four example shell launchers passed `bash -n`; tracked patches passed `git diff --check`. Exported file SHA256 hashes and Python AST parsing passed locally. A preliminary local Ruff invocation incorrectly inherited the parent verl configuration for vllm-ascend; the authoritative checks used each repository's configuration. `bash format.sh ci` could not run because pre-commit is unavailable. The full hardware suite was not rerun.

AI assistance was used to package, check, and publish this source snapshot. No upstream PR was opened.

## Required external dependency

The source uses vLLM without local modifications and FSDPTurbo from https://gitcode.com/Ascend/FSDPTurbo.git at `3ac9ae0e12e582f1d7483489d56e1ab3844c012c`, with a required local fix. The accompanying `patches/fsdp-turbo-nested-wrap-order.patch` includes that fix and its original regression test. It wraps nested descendants before their parents while preserving prefetch order, which is needed for mixed BF16/FP32 FSDP units.

Apply it to a clean checkout of that dependency at the pinned revision:

```bash
git apply --check /path/to/verl/examples/ascend_extras/deepseek_v4_diff0/patches/fsdp-turbo-nested-wrap-order.patch
git apply /path/to/verl/examples/ascend_extras/deepseek_v4_diff0/patches/fsdp-turbo-nested-wrap-order.patch
```

The patch is a reproduction artifact; no third repository was published. The launchers still require the prepared machine's CANN/ATB environment, uv environment, model, and dataset paths documented in README.md. Runtime logs, model weights, datasets, credentials, caches, and handoff files are excluded from these commits.

## Recipe branch integration

The published source commit was cherry-picked onto the existing recipe branch, preserving its prior Qwen and Xing implementations. Source CPU results above belong to the original snapshot; the merged recipe has not undergone a new full CPU or NPU run. Integration checks cover patch equivalence, changed Python syntax, Ruff, and patch whitespace.
