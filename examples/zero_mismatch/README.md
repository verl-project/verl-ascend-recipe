# Ascend zero-mismatch recipes

## Qwen4-35B-A3B on Ascend A5

Use [verl #9247](https://github.com/verl-project/verl/pull/9247) ([`b5c15d4e`](https://github.com/verl-project/verl/commit/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5)) with
[FSDPTurbo !569](https://gitcode.com/Ascend/FSDPTurbo/merge_requests/569) (`49ad3d201a294be6232fae98506a09aa0cf34f9c`).
FSDPTurbo supplies the actor attention and expert dispatch paths. verl collects
the response mask and log probabilities at two points before the optimizer step.
Follow the [Qwen4 setup and launch guide](https://github.com/verl-project/verl-ascend-recipe/blob/36b31ef1a75c6a65283bf439a5de91d5608a13e7/Zero-Mismatch-RL-Training/Qwen4-35B-A3B/README.md) for the matching
rollout revisions, runtime layout and experiment overrides.

1. The [trainer](https://github.com/verl-project/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/verl/trainer/ppo/v1/trainer_base.py#L1662-L1666)
   passes `rollout_log_probs` and recomputed `old_log_probs` to `capture`
   with phase `old`. Enable `actor_rollout_ref.rollout.calculate_log_probs=True`.
2. The [actor loss](https://github.com/verl-project/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/verl/workers/utils/losses.py#L136-L137)
   passes the old scores and the gradient-enabled forward scores to `capture`
   with phase `update`.

Set `Q4_EXACT_EVIDENCE` to a fresh directory accessible to all workers.
Create `FAIL_ON_NONZERO` inside it to stop on a mismatch.
[The audit](https://github.com/verl-project/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/q4_accept34.py)
selects valid response positions, checks finite FP32 values and compares
their 32-bit patterns. Check both phases for nonempty coverage and zero
`bad` counts. A missing phase cannot establish agreement. Keep raw evidence
private because it can include token IDs.

The original 50-step run covered 6,357,616 valid response tokens per phase
with zero mismatches in each. Against snapshot `1ae6be46`, all 470 FSDPTurbo
files and 402 of 403 verl files matched exactly. The launch script replaces
a private path with a placeholder. The four review revisions have not been retrained together.

## Megatron recipes

The `rl-zero-mismatch-verl` branch contains the native Megatron GEMM and vocabulary
reduction controls, FP32 normalization/export handling, and resident vLLM IPC weight
synchronization support. They are opt-in through the existing engine configuration.

Use the matching `rl_zero_mismatch_vllm_ascend` branch of this repository as the
vllm-ascend source tree. That branch already includes the Qwen3.5 training arithmetic
implementation and its eleven NPU regression tests.

The [Xing4 recipe](xing4/README.md) adds a training bridge and a portable continuous
acceptance runner. Inference arithmetic lives in vllm-ascend, and a small vLLM
general-plugin entry point activates it without editing the upstream model plugin.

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
