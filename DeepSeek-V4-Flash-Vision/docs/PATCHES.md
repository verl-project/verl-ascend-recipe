# Patch inventory and ownership

The recipe is the single packaging destination. Patches still apply to the component that implements the behavior; placing an Attention patch here does not make Attention part of verl.

## Historical cumulative runtime patches

All files in `patch/run144/` are byte-identical to the cumulative export from Run144 on 2026-12-09. [PATCH_MANIFEST.json](../PATCH_MANIFEST.json) gives their exact bases, hashes, file counts, and validation limits. They include earlier fixes and diagnostic code; ten files do not mean ten independent changes. Do not apply the older overlapping patch catalog as another layer.

| Patch | Main purpose |
| --- | --- |
| `ascend.patch` | Vision DSA, FP32 `wo_b` TP reduction, Graph/DP execution, CaMem chunk offload, role-specific OPP isolation |
| `vllm.patch` | Atomic image-block prefill, immutable transport headers, wake/lifecycle compatibility, and diagnostics |
| `bridge.patch` | Vision inputs and packing semantics, explicit-index TND autograd, and model adaptation |
| `megatron-lm.patch` | Recomputed token IDs, expert bias, optimizer/checkpoint compatibility, and small MoE CPU metadata |
| `verl.patch` | Projection/canonical/indexer consistency, processor integration, pageable parameter backups, expert layout, weight synchronization, and guards |
| `megatron-bridge.patch` | Historical mixed-expert weight mapping; its pruning branch is inactive for full256 |
| `transformer-engine-npu.patch` | Zero-token GEMM and empty-wgrad handling |
| `bootstrap.patch` | Set training vendor before NPU import and reject late role switching; apply in an empty bootstrap directory |
| `ops-transformer.patch` | Explicit-index TND forward/backward and native BF16 score rounding boundaries |
| `tq-wire.patch` | Plain OmegaConf values across Ray and failed-message evidence without swallowing errors |

For each component, obtain the exact clean base, inspect the diff, then check and apply the corresponding patch in that checkout. For example, from the historical verl checkout with this recipe repository beside it:

```bash
test "$(git rev-parse HEAD)" = b151d444f4a7ebd9ed54cdbf0242ff572b9d7424
git apply --check ../verl-ascend-recipe/DeepSeek-V4-Flash-Vision/patch/run144/verl.patch
git apply ../verl-ascend-recipe/DeepSeek-V4-Flash-Vision/patch/run144/verl.patch
```

Keep the ten components consistent before importing the model. A clean apply check does not validate binary ABI, numerical equivalence, or training. The package includes no automatic patch installer and does not modify an existing deployment.

### Required runtime compatibility follow-up

After applying `patch/run144/verl.patch` in the historical verl checkout, apply this additional patch there:

```bash
git apply --check ../verl-ascend-recipe/DeepSeek-V4-Flash-Vision/patch/runtime-compat/verl.patch
git apply ../verl-ascend-recipe/DeepSeek-V4-Flash-Vision/patch/runtime-compat/verl.patch
```

This 2026-12-10 follow-up changes only `rollout_lifecycle112.py` and `dsv4_perf_timer.py`. The ten historical patches remain byte-identical. Both modes install the projection, canonical metadata, and indexer numerical controls. Eager records warmup and weight-sync witnesses without requiring Graph capture; Graph retains capture-shape, replay-counter, and captured-parameter-layout checks. The selected mode must remain unchanged after initialization. Both loggers create missing log-directory parents on each worker.

The launcher uses V1 for both modes and passes `DSV4_PERF_DIR` to Ray. Nine CPU stub tests cover these contracts; they do not validate NPU kernels or numerical accuracy. This follow-up belongs only to the historical runtime stack, not the alternative current-verl token-processing baseline.

### Portability work retained in the historical source

The archive is preserved rather than silently rewritten. Two historical absolute paths remain in added code: an optional native-probe loader in `ascend.patch`, and failed-message output in `tq-wire.patch`. Inspect and adapt these in a separate change before claiming portability. The source set also contains optional trace/gate helpers and older compatibility branches. Their inclusion does not establish that every branch was exercised or is appropriate for an upstream default.

## Checkpoint-side processor

`patch/processor.patch` adds three archived processor source files. Its per-file hashes are in the manifest. Apply it only in a new empty directory, then supply the checkpoint's tokenizer/configuration. It does not modify model weights. Original source text is retained, including its original notices; no blanket ownership claim is made for imported code.

## Current-verl token-processing adaptation

`patch/verl-main-token-processing.patch` preserves commit `d99b134f4bdf7b6ace227cf53ad2b295e9946895`, based on `a49f53b0313fb8d14a30bdf8fdb374d924a6b2a8`. It carries five source files, two test files, and one document:

- Select the processor-backed DeepSeek V4 Vision Continuous Token builder.
- Encode appended image messages through the processor and preserve EOS handling.
- Collapse expanded media spans while retaining adjacent images and checking placeholder round trips.
- Accept the two recorded processor class names without adding MRoPE.

This eight-file adaptation was also proposed in [verl PR #9168](https://github.com/verl-project/verl/pull/9168). The existing PR was not closed or changed by this packaging task. The full historical runtime patch and this current-verl adaptation use incompatible source layouts; **choose one baseline, do not stack them**. Current-verl training-provider and full NPU integration remain separate work.
