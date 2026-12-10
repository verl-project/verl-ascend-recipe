# DeepSeek V4 Flash Vision on Ascend

This recipe collects the four-node DeepSeek V4 Vision launch example, cross-repository patches, and numerical evidence in one place. It uses Megatron training, MindSpeed-Bridge, and vLLM-Ascend rollout on 64 logical NPUs: actor TP1/PP4/DP16/EP16 and rollout TP8/DP8/EP64. The model has 43 layers, 256 routed experts, and BF16 weights.

**Validation:** the native V1 Graph path completed four full RL steps on four nodes / 64 logical NPUs in Run120, with aggregate Probability MAE below 0.01 in every step and actual replay after weight updates. [The original receipt and metric/log excerpts](docs/VALIDATION.md#run120-evidence-files) are included. Historical runs and the current token-processing adaptation use different source revisions. The TND variant has separate outstanding numerical and lifecycle checks.

## Contents

| Entry | Purpose |
| --- | --- |
| [Required verl version](REQUIRED_VERL.txt) | Historical runtime base and separate current-verl adaptation base |
| [Environment and preparation](docs/ENVIRONMENT.md) | Dependencies, data, processor, CANN, and launch prerequisites |
| [Patch inventory](docs/PATCHES.md) | Component ownership, application boundaries, and remaining portability work |
| [Validation](docs/VALIDATION.md) | Run09 Eager, Run111/120 Graph, Run143/144 TND, and CPU evidence |
| [V1 Eager/Graph launch example](examples/run_deepseek_v4_flash_vision_megatron_eager.sh) | Run09 batch settings: BS64/n8/1024-token cap; configurable execution mode, three steps, normal EOS |
| [Patch manifest](PATCH_MANIFEST.json) | Exact bases and SHA256 of every bundled patch |
| [Data preparation](data/prepare_countbenchqa.py) | Normalize existing verl-format CountBenchQA rows; recover missing labels only from exact question/pixel matches |
| [CountBenchQA reward](data/countbenchqa_reward.py) | Exact integer accuracy; missing labels raise an error |

## Select a source version before applying patches

- `patch/run144/` contains ten cumulative patches against their recorded historical bases. These preserve the exported runtime code, including diagnostic and optional TND paths. Do not stack earlier overlapping patches on top.
- `patch/runtime-compat/verl.patch` is a required follow-up to the historical verl patch. It retains the numerical controls in both V1 Eager and Graph, makes capture/reuse checks conditional on Graph, and creates worker log directories. See the [application order](docs/PATCHES.md#required-runtime-compatibility-follow-up).
- `patch/processor.patch` contains three checkpoint-side processor source files, as additions to an empty directory. A matching tokenizer and processor configuration are still required.
- `patch/verl-main-token-processing.patch` contains the eight-file token-processing adaptation and its CPU tests for verl base `a49f53b0313fb8d14a30bdf8fdb374d924a6b2a8`. It is an alternative porting reference, **not an additional patch for the historical verl base**.

The existing text-only [DeepSeek-V4-Flash recipe](../DeepSeek-V4-Flash/readme.md) uses a different dependency stack. Its installation script does not install this Vision stack.

## Select Eager or Graph

Prepare the same source and binary dependencies on all four nodes, source the matching CANN environment, and start a dedicated four-node Ray cluster. Follow [environment preparation](docs/ENVIRONMENT.md) before running the example. Model, tokenizer/processor, parquet data, and reward paths must be visible to every worker.

The example uses V1 for both modes because the bundled consistency hooks depend on V1 interfaces. Its filename is retained for compatibility. Edit the model/data paths and choose a writable log mount. From the prepared verl checkout:

```bash
# Eager (the default)
DSV4_PERF_DIR=/logs/deepseek-v4-vision/my-eager-run ROLLOUT_ENFORCE_EAGER=True \
  bash ../verl-ascend-recipe/DeepSeek-V4-Flash-Vision/examples/run_deepseek_v4_flash_vision_megatron_eager.sh

# Graph: FULL_DECODE_ONLY, capture sizes [2,4,8,16]
DSV4_PERF_DIR=/logs/deepseek-v4-vision/my-graph-run ROLLOUT_ENFORCE_EAGER=False \
  bash ../verl-ascend-recipe/DeepSeek-V4-Flash-Vision/examples/run_deepseek_v4_flash_vision_megatron_eager.sh
```

Choose the mode before engine initialization; do not change `enforce_eager` on a live engine. CLI overrides are forwarded, including `actor_rollout_ref.rollout.enforce_eager=False`. Graph retains the native capture/replay and minimum available capture-size selection; 5/6/7 requests are not forced to 16. Eager retains the same numerical fixes without requiring captured graphs.

`DSV4_PERF_DIR` defaults to `/logs/deepseek-v4-vision/<timestamp>-<pid>`. The launcher creates it and forwards the absolute path to Ray workers; workers create their own nested timing directory. All nodes need write access at that path. Use a separate directory for each run. No profiler, checkpoint saving, or validation run is enabled by this example.

Historical Run09 used V2 Eager and profiler instrumentation. This V1 launcher reuses its batch settings, so those historical results do not establish numerical correctness or performance of the revised launcher or the assembled patches.

## Acceptance boundaries

Run09 is **CountBenchQA**, V2 Eager, BS64 with eight responses per prompt. Its three probability MAEs were `0.0089003816`, `0.0086639086`, and `0.0094304429`. Run111/120 used V1 Graph and Geo3K; their results are reported separately. Current-verl token processing passed 215 CPU tests in its recorded environment. These are three different validation scopes.

Preserve the original numerical assertions and nonfinite checks. Before using an assembled stack for training, repeat fixed-trajectory numerical checks and the full weight-update/replay lifecycle for that exact stack. See [outstanding checks](docs/VALIDATION.md#outstanding-checks).
