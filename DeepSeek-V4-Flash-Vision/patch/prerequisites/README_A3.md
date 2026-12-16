# Independent runtime bug fixes for Ascend A3

These fixes are prerequisites for the pinned dependencies, separate from the model-adaptation patches. Submit them to their respective upstream repositories. Remove them here when the pinned versions include the fixes. The base commits and patch hashes are in [manifest_A3.json](../manifest_A3.json).

| Repository / patch | Trigger and failure | Minimal fix |
| --- | --- | --- |
| Megatron Core / [megatron-lm_A3.patch](megatron-lm_A3.patch), +3/-1 | CPU optimizer offload unconditionally pins parameter copies even with `pin_cpu_params=False`. Full-model copies can exhaust Ascend driver host memory. | Honor the existing flag. Its default True behavior and optimizer algorithm are preserved. |
| TransformerEngine-NPU / [transformer-engine-npu_A3.patch](transformer-engine-npu_A3.patch), +12/-0 | An expert receives zero tokens. GroupedMatmulV5 can fault on zero-token inputs with strided expert weights. Backward can also attempt an empty weight-gradient accumulation. | Return the corresponding empty/zero output and skip the empty gradient contribution. Nonempty inputs retain the original path. |

Local checks cover both empty GEMM group types, output dtype/shape and the nonempty path. These checks establish the boundary behavior. Complete-model validation of the reduced candidate is still pending.
