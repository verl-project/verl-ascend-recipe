# Qwen4-35B-A3B rollout on Ascend A5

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
