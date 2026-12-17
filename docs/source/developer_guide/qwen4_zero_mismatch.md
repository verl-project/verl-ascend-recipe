# Qwen4-35B-A3B rollout on Ascend A5

## Current rollout implementation

[vLLM #75272](https://github.com/vllm-project/vllm/pull/75272) aligns
[prefill chunks](https://github.com/vllm-project/vllm/blob/5d5b545ff0ab581cf44b87b397a02554b0aec88d/vllm/v1/core/sched/scheduler.py#L512)
and separates graph capture for long and dense decode batches.
[vLLM Ascend #26825](https://github.com/vllm-project/vllm-ascend/pull/26825)
matches [sparse attention ordering](https://github.com/vllm-project/vllm-ascend/blob/0fbbc6d9b28dab06a07de16a6165c1acbf80421d/vllm_ascend/models/qwen4_exp/qsa.py#L1271-L1298)
and [recurrent prefill](https://github.com/vllm-project/vllm-ascend/blob/0fbbc6d9b28dab06a07de16a6165c1acbf80421d/vllm_ascend/attention/gdn.py#L1217)
to the actor. Use [verl #9332](https://github.com/verl-project/verl/pull/9332)
and [FSDPTurbo !605](https://gitcode.com/Ascend/FSDPTurbo/merge_requests/605)
for rescoring.

The four main-based drafts use `QWEN4_RL_ALIGNMENT=1` in every worker.
They still need joint validation. The measurements below come from the
original experiments and do not certify the port. Keep all four revisions
and the [recipe helpers](https://github.com/verl-project/verl-ascend-recipe/tree/24f700255fdc61dac729b933f7e6995882f0c140/Qwen4-35B-A3B/alignment) together.

## Fixed-length rollout comparison

BF16, tensor parallelism 4, 1,024 input tokens and 2,048 generated tokens
per request, ignoring EOS. Each group of four cards ran both variants.
The table averages three measured batches per group after warmup, six per
variant. Change is elapsed time relative to native before rounding.
Positive values mean slower generation.

| Concurrent requests | Native (s/batch) | Aligned (s/batch) | Change |
| ---: | ---: | ---: | ---: |
| 32 | 30.189 | 30.355 | +0.55% |
| 40 | 34.373 | 33.943 | -1.25% |
| 64 | 36.830 | 37.209 | +1.03% |

In a separate GSM8K run with a 128-token cap, generation averaged 4.695 s
per step for native and 2.196 s for aligned across all 200 steps. Variable
response lengths and different stack revisions prevent attributing this
difference to a single kernel. The 8,192-token input results below belong
to the earlier stack.

## Historical 50-step rollout

Qwen4 achieved bitwise agreement between rollout and old-policy recomputation
over 50 training steps. All 6,357,616 valid response tokens had identical
FP32 log probabilities.

Use the two rollout revisions below with the training sources in the
[Qwen4 setup and launch guide](https://github.com/verl-project/verl-ascend-recipe/blob/36b31ef1a75c6a65283bf439a5de91d5608a13e7/Zero-Mismatch-RL-Training/Qwen4-35B-A3B/README.md).
The changes are already applied in the linked sources.

1. [vLLM #74303](https://github.com/vllm-project/vllm/pull/74303) ([`4bd9008a`](https://github.com/vllm-project/vllm/commit/4bd9008afc758b21fca755590368da055a578e21)) schedules requests, runs the model and combines tensor-parallel
   partial results. See the [pairwise reduction helper](https://github.com/vllm-project/vllm/blob/4bd9008afc758b21fca755590368da055a578e21/q4_tp_pairwise.py).
2. [vLLM Ascend #26143](https://github.com/vllm-project/vllm-ascend/pull/26143) ([`7f70843d`](https://github.com/vllm-project/vllm-ascend/commit/7f70843d389a2d86b295c8291a33157d09951396)) implements sparse attention and recurrent state handling across
   [prefill](https://github.com/vllm-project/vllm-ascend/blob/7f70843d389a2d86b295c8291a33157d09951396/q4_prefill_rows.py)
   and [decode](https://github.com/vllm-project/vllm-ascend/blob/7f70843d389a2d86b295c8291a33157d09951396/q4_dense_decode.py).

Enable `actor_rollout_ref.rollout.calculate_log_probs=True`. Keep each sampled
token with its rollout log probability. Before the policy update, verl recomputes
the log probabilities for the same response and compares the masked positions
bit for bit. This checks the effect of generating tokens incrementally and
rescoring the complete response at the same policy version.

Against snapshot `1ae6be46`, 4,393 of 4,393 vLLM files and 1,903 of 1,907
vLLM Ascend files matched exactly. Four files replace private paths with
placeholders. The four review revisions have not been retrained together.

### Historical rollout throughput

The fixed-length benchmark measures output tokens per second at each
input length, output length and request concurrency. Change is relative
to native inference at the same settings, calculated before rounding.

| Input tokens | Output tokens | Concurrent requests | Native (tokens/s) | Aligned (tokens/s) | Change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 2,048 | 32 | 2,188.76 | 2,114.74 | -3.38% |
| 1,024 | 2,048 | 64 | 3,523.54 | 3,456.68 | -1.90% |
| 8,192 | 1,024 | 1 | 94.85 | 86.18 | -9.13% |
| 8,192 | 1,024 | 32 | 1,505.78 | 1,312.18 | -12.86% |
| 8,192 | 1,024 | 64 | 2,037.06 | 1,744.37 | -14.37% |

In the separate 50-step online training run, end-to-end performance was
on par with the native baseline using routing replay (R3). The comparison
uses mean training step time over steps 2–50, excluding evaluation.
