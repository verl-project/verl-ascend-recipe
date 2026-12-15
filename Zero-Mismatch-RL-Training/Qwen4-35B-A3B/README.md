# Qwen4-35B-A3B setup and launch on Ascend A5

Use this guide for the [Qwen4 numerical acceptance run](../README.md#qwen4-35b-a3b)
on one node with eight Ascend A5 NPUs. Qwen4 uses four source checkouts
instead of the two submodules in the parent recipe.

## Required verl version and environment

[REQUIRED_VERL.txt](REQUIRED_VERL.txt) records the Qwen4 training revision.
Use Linux with a case-sensitive filesystem and Python 3.12. The source check
runs without accelerator libraries. Building the runtime requires matching
installed builds of vLLM and vLLM Ascend, the training dependencies,
`torch_npu`, `fla_npu`, `cann_ops_transformer` and a C++ toolchain.

## Prepare the four source trees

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

## Build and launch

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

## Check the evidence

Ensure all workers inherit `PYTHONPATH` and `Q4_EXACT_EVIDENCE`. Look for
`Q4_EXACT` records from both phases in the training logs.

- `old` compares rollout with old-policy recomputation for the sampled response.
- `update` compares the old-policy scores with the actor forward pass before
  the optimizer updates the weights.

For each phase, confirm that the total valid token count is positive and
every mismatch count is zero. The `FAIL_ON_NONZERO` file makes the audit
save evidence and stop on a mismatch. A missing phase leaves the check
incomplete. Keep the evidence directory private because it can contain token IDs.
