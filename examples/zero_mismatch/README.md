# Ascend zero-mismatch recipes

The `rl-zero-mismatch-verl` branch contains the native Megatron GEMM and vocabulary
reduction controls, FP32 normalization/export handling, and resident vLLM IPC weight
synchronization support. They are opt-in through the existing engine configuration.

Use the matching `rl_zero_mismatch_vllm_ascend` branch of this repository as the
vllm-ascend source tree. That branch already includes the Qwen3.5 training arithmetic
implementation and its eleven NPU regression tests.

The [Xing4 recipe](xing4/README.md) adds a training bridge and a portable continuous
acceptance runner. Inference arithmetic lives in vllm-ascend, and a small vLLM
general-plugin entry point activates it without editing the upstream model plugin.

The [Qwen4 recipe](qwen4/README.md) uses FSDPTurbo on Ascend A5 and checks
FP32 log probabilities across rollout, old-policy recomputation and the
actor forward pass before each weight update.

For the pinned Qwen3.5-35B-A3B BF16 training setup, enable these engine controls:

```yaml
override_mcore_model_config:
  preserve_gdn_a_log_fp32: true
  preserve_gdn_norm_export_fp32: true
  npu_batch_invariant_matmul: true
  npu_batch_invariant_reduction: true
override_transformer_config:
  use_triton_gdn: false
  use_ascend_gdn: true
```

The matching eager vLLM configuration uses `rl_config.enabled: true`,
`training_tensor_parallel_size: 2`, and all four `training_router_math`,
`training_expert_math`, `training_attention_math`, and `training_logprob_math`
switches enabled. Prepare the Ascend base environment using the
[official verl Ascend quick start](https://github.com/verl-project/verl/blob/main/docs/ascend_tutorial/zh/get_start/quick_start.rst).

### Qwen3.5 historical numerical acceptance

The `full-online-002` run used the full 40-layer BF16 Qwen3.5-35B-A3B model,
Megatron TP2/PP2/EP8/ETP1/CP1 on 16 NPU ranks and eager rollout TP8/EP8 on eight
reused ranks. Four fixed DAPO prompt prefixes of 65, 257, 513, and 1024 tokens
each produced 16 response tokens. The probe ran two native optimizer updates
with fixed nonzero PPO advantages and synchronized weights to resident workers
over device IPC after each update.

The saved audit reported zero mismatches and finite FP32 log probabilities in
all three weight versions. Each version compared 64 response tokens per
decode/prefill and batching check, and 128 per training path, covering native
recomputation and gradient-enabled forward.

| Policy version | Rollout diagnostics (s) | Native diagnostics (s) | Device IPC sync after update (s) |
| --- | ---: | ---: | ---: |
| 0 | 13.82 | 18.37 | 12.02 |
| 1 | 11.75 | 11.37 | 11.84 |
| 2 | 11.72 | 13.00 | No further update |

Rollout diagnostics include generation and batch and single-request prefill.
Native diagnostics include recomputation, forward/backward, and the optimizer
update for versions 0 and 1. This run has no matched BI-off baseline.

These changes were organized with AI assistance. Historical acceptance evidence
applies to the pinned numerical workload described in the recipe; it does not
establish general equivalence for other kernels, model versions, or topologies.
