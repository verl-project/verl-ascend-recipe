# Qwen4-35B-A3B on Ascend A5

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
