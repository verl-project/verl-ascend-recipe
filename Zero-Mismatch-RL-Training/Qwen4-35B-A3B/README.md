# Qwen4-35B-A3B setup and launch on Ascend A5

## Current source revisions

Use [vLLM #75272](https://github.com/vllm-project/vllm/pull/75272),
[vLLM Ascend #26825](https://github.com/vllm-project/vllm-ascend/pull/26825),
[verl #9332](https://github.com/verl-project/verl/pull/9332) and
[FSDPTurbo !605](https://gitcode.com/Ascend/FSDPTurbo/merge_requests/605).

The four main-based drafts use `QWEN4_RL_ALIGNMENT=1` in every worker.
They still need joint validation. The measurements below come from the
original experiments and do not certify the port. Keep all four revisions
and the [recipe helpers](https://github.com/verl-project/verl-ascend-recipe/tree/24f700255fdc61dac729b933f7e6995882f0c140/Qwen4-35B-A3B/alignment) together.

## GSM8K training evidence

Each run processed the same ordered prompts for 200 steps with two prompts
per step and four responses per prompt, capped at 128 generated tokens.
Each phase counts valid response positions within its own run. Different
sampled responses can give different totals. A mismatch means unequal
FP32 bit patterns at the same masked position.

| Run | Positions per phase | Rollout vs. old mismatches | Old vs. update mismatches |
| --- | ---: | ---: | ---: |
| Native align0000 + R3 | 149,253 | 85,087 | 0 |
| Aligned | 147,630 | 0 | 0 |

Both checks had nonempty coverage on every aligned step. The maximum
absolute difference was zero in both phases. Zero update mismatches alone
would also pass the native run and would miss its rollout discrepancy.

The following means cover steps 1–200, including warmup and synchronization.
Reward is training reward across 1,600 responses per run. No validation
split was evaluated. The two stacks also differ in training optimizations,
so this comparison cannot isolate the cost of alignment.

| Run | Training reward | Generation (s/step) | Actor update (s/step) | Full step (s) |
| --- | ---: | ---: | ---: | ---: |
| Native align0000 + R3 | 0.664375 | 4.695 | 14.649 | 34.657 |
| Aligned | 0.675000 | 2.196 | 7.332 | 21.348 |

## Prepare the main-based drafts

Start in an empty directory with the build dependencies from the
[pinned recipe](https://github.com/verl-project/verl-ascend-recipe/blob/24f700255fdc61dac729b933f7e6995882f0c140/Qwen4-35B-A3B/README.md).
Use the recipe for its helpers and operator build only. Skip `scripts/prepare.sh`
because the four drafts already contain the source changes.

```bash
set -euo pipefail
export SRC="$PWD"
fetch_revision() {
    git init -q "$1"
    git -C "$1" fetch --depth=1 "$2" "$3"
    test "$(git -C "$1" rev-parse FETCH_HEAD)" = "$4"
    git -C "$1" checkout -q --detach "$4"
}
fetch_revision vllm https://github.com/vllm-project/vllm.git refs/pull/75272/head 5d5b545ff0ab581cf44b87b397a02554b0aec88d
fetch_revision vllm-ascend https://github.com/vllm-project/vllm-ascend.git refs/pull/26825/head 0fbbc6d9b28dab06a07de16a6165c1acbf80421d
fetch_revision verl https://github.com/verl-project/verl.git refs/pull/9332/head d41958e1d44d03b5ad5f537d82fef7fadcdc5cc7
fetch_revision FSDPTurbo https://gitcode.com/Ascend/FSDPTurbo.git refs/merge-requests/605/head 6fab45e801dc216d20cfcde9e6662557145ee928
fetch_revision recipe https://github.com/verl-project/verl-ascend-recipe.git refs/pull/252/head 24f700255fdc61dac729b933f7e6995882f0c140
ops=ad91dee6f8cb639a0a2bb13a0844bf7d81f4bca9
fetch_revision MindSpeed-Ops https://gitcode.com/Ascend/MindSpeed-Ops.git "$ops" "$ops"
export RECIPE="$SRC/recipe/Qwen4-35B-A3B"
export QWEN4_RL_ALIGNMENT=1
```

If a review head moves, fetch the recorded SHA in place of its review ref.
Continue with the pinned recipe from the CANN environment setup through
the editable installs, PYTHONPATH setup, environment check and TextGR build.
For its DAPO smoke test, use the recipe's data preparation and model paths.
Pass the switch explicitly to Ray workers as well.

```bash
cd "$RECIPE"
export OUT="$RECIPE/runs/qwen4-main-smoke"
TOTAL_TRAINING_STEPS=2 bash examples/run_qwen4_35b_a3b_fsdp_turbo.sh     '+ray_kwargs.ray_init.runtime_env.env_vars.QWEN4_RL_ALIGNMENT="1"'
python3 scripts/audit_run.py "$OUT" 2 "$OUT/audit.json" --final-policy-probe
```

This smoke test exercises the DAPO launcher. The GSM8K comparison above
used a separate reward function and prompt schedule.

## Historical 50-step reproduction

The remaining instructions and `REQUIRED_VERL.txt` preserve the original
DAPO snapshot. Use a separate directory and unset `QWEN4_RL_ALIGNMENT`
before following them.

Use this guide for the [Qwen4 numerical acceptance run](../README.md#qwen4-35b-a3b)
on one node with eight Ascend A5 NPUs. Qwen4 uses four source checkouts
instead of the two submodules in the parent recipe.

### Required verl version and environment

[REQUIRED_VERL.txt](REQUIRED_VERL.txt) records the Qwen4 training revision.
Use Linux with a case-sensitive filesystem and Python 3.12. The source check
runs without accelerator libraries. Building the runtime requires matching
installed builds of vLLM and vLLM Ascend, the training dependencies,
`torch_npu`, `fla_npu`, `cann_ops_transformer` and a C++ toolchain.

### Prepare the four source trees

Start in an empty working directory. The following commands fetch
[vLLM #74303](https://github.com/vllm-project/vllm/pull/74303),
[vLLM Ascend #26143](https://github.com/vllm-project/vllm-ascend/pull/26143),
[verl #9247](https://github.com/verl-project/verl/pull/9247) and
[FSDPTurbo !569](https://gitcode.com/Ascend/FSDPTurbo/merge_requests/569).
Keep the directory names as shown. The preparation script looks for these
four siblings under the current directory.

```bash
set -e
fetch_qwen4_source() {
    git init -q "$1"
    git -C "$1" fetch --depth=1 "$2" "$3"
    git -C "$1" checkout --detach "$4"
}

fetch_qwen4_source vllm https://github.com/vllm-project/vllm.git \
    refs/pull/74303/head 4bd9008afc758b21fca755590368da055a578e21
fetch_qwen4_source vllm-ascend https://github.com/vllm-project/vllm-ascend.git \
    refs/pull/26143/head 7f70843d389a2d86b295c8291a33157d09951396
fetch_qwen4_source verl https://github.com/verl-project/verl.git \
    refs/pull/9247/head b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5
fetch_qwen4_source FSDPTurbo https://gitcode.com/Ascend/FSDPTurbo.git \
    refs/merge-requests/569/head 49ad3d201a294be6232fae98506a09aa0cf34f9c

export ALIGN_RUNTIME="$PWD/aligned-runtime"
python3 verl/tools/qwen4_alignment/prepare.py "$PWD" "$ALIGN_RUNTIME" --check-only
```

If a review branch moves, fetch the recorded commit before continuing.
The check should print `All four source trees and helper references checked`.
Use a new output directory outside all four checkouts for each build.
Use the Git revisions above for source comparisons. The historical
`files.json` describes an earlier snapshot.

### Build and launch

Continue in the same shell. The preparation script copies the installed native
libraries and builds the TextGatedResidual extension. Replace the example paths
with your checkpoint and Parquet files. Replace any `USER` path placeholders
if you rebuild the generated operators.

```bash
python3 verl/tools/qwen4_alignment/prepare.py "$PWD" "$ALIGN_RUNTIME"
export PYTHONPATH="$ALIGN_RUNTIME${PYTHONPATH:+:$PYTHONPATH}"
export Q4_EXACT_EVIDENCE="$(mktemp -d "$PWD/qwen4-evidence.XXXXXXXX")"
touch "$Q4_EXACT_EVIDENCE/FAIL_ON_NONZERO"

export MODEL_PATH=/path/to/Qwen4-35B-A3B
export TRAIN_FILE=/path/to/train.parquet
export TEST_FILE=/path/to/validation.parquet
export VLLM_BATCH_INVARIANT=0 HF_DEACTIVATE_ASYNC_LOAD=1
MAX_PROMPT_LENGTH=1024 MAX_RESPONSE_LENGTH=2048 TOTAL_TRAINING_STEPS=50 \
  bash verl/run_qwen4.sh actor_rollout_ref.rollout.calculate_log_probs=True
```

Supply the data, reward and trainer overrides for your experiment. The
launcher has its own defaults. The 50-step results in the parent guide
come from the original experiment. The four review revisions have not been
retrained together.

### Check the evidence

Ensure all workers inherit `PYTHONPATH` and `Q4_EXACT_EVIDENCE`. Look for
`Q4_EXACT` records from both phases in the training logs.

- `old` compares rollout with old-policy recomputation for the sampled response.
- `update` compares the old-policy scores with the actor forward pass before
  the optimizer updates the weights.

For each phase, confirm that the total valid token count is positive and
every mismatch count is zero. The `FAIL_ON_NONZERO` file makes the audit
save evidence and stop on a mismatch. A missing phase leaves the check
incomplete. Keep the evidence directory private because it can contain token IDs.
