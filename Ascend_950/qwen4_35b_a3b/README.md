# Qwen4-35B-A3B GRPO with rollout verification on Ascend 950

[Prepare the runtime](prepare.sh) · [Start training](run_8npu.sh) · [Verify scores](verify_scores.py) · [Source revisions](REQUIRED_VERL.txt)

Train the full 40-layer BF16 model with Group Relative Policy Optimization (GRPO).
FSDPTurbo runs the actor and reference model. Two vLLM replicas generate responses.
The launcher checks whether the sampled tokens receive exactly the same log
probabilities during rollout, independent old-policy scoring and the actor forward pass.

## Prepare the runtime

Use one node with eight Ascend 950 devices. Start in the repository root, in a
Python 3.12 environment with the Ascend toolkit, PyTorch, torch_npu, Ray,
Transformers, verl dependencies, NumPy, fla_npu, cann_ops_transformer,
a C++ compiler and Ninja. Use compatible installed vLLM and vLLM-Ascend
builds with their native libraries and Ascend custom operators. The checkpoint
and installed builds must be trusted because the launcher loads model code
and native extensions.

The four [source pins](REQUIRED_VERL.txt) include the applied changes from
[verl #9247](https://github.com/verl-project/verl/pull/9247),
[FSDPTurbo !569](https://gitcode.com/Ascend/FSDPTurbo/merge_requests/569),
[vLLM #74303](https://github.com/vllm-project/vllm/pull/74303) and
[vLLM-Ascend #26143](https://github.com/vllm-project/vllm-ascend/pull/26143).
The root installer covers only verl. Use the commands below for all four
sources. Do not apply the patch set from [#225](https://github.com/verl-project/verl-ascend-recipe/pull/225)
on top of them.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
recipe=Ascend_950/qwen4_35b_a3b
export SOURCE_ROOT="$HOME/qwen4-grpo-sources"

# Optional source check. Run before creating the runtime.
bash "$recipe/prepare.sh" --check-only
bash "$recipe/prepare.sh"
```

Use a fresh directory outside the recipe repository. Both commands fetch missing
checkouts and verify revisions and local changes. The source check needs only
Git, Bash and Python. The full [builder](https://github.com/wangx700/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/tools/qwen4_alignment/prepare.py)
stages the packages in `$SOURCE_ROOT/runtime`, reuses installed native libraries
and compiles the TextGatedResidual extension. It requires an unused runtime
path. Reuse the prepared runtime across training runs.

## Supply the model and data

Set absolute paths to a Qwen4 checkpoint with `model_type=qwen4_moe`, tokenizer,
processor and complete per-layer embeddings (PLE), and two verl-format Parquet
files. The trainer requires a readable validation file even with evaluation disabled.
Use a message list for `prompt` and a string answer in `reward_model.ground_truth`.
For example, one training record can contain the following fields.

```json
{"prompt":[{"role":"user","content":"Compute 2 + 3. Give the answer in a box."}],"data_source":"math_dapo","reward_model":{"style":"rule","ground_truth":"5"},"extra_info":{"index":0}}
```

The built-in `math_dapo` reward scores the final answer. To supply your own
trusted scoring function, set `REWARD_FILE` to a Python file exporting
`compute_score(data_source, solution_str, ground_truth, extra_info=None)`.
Reward changes can alter the training trajectory.

## Start training

Run these commands in the same shell. The preview checks paths and prints the
launcher arguments without starting Ray. The short run and full run each start
from the supplied checkpoint and use separate output directories.

```bash
export MODEL_PATH=/inputs/Qwen4-35B-A3B
export TRAIN_FILE=/inputs/dapo-math-17k/train.parquet
export TEST_FILE=/inputs/math/validation.parquet
export OUTPUT_DIR="$HOME/qwen4-grpo-runs"

bash "$recipe/run_8npu.sh" --dry-run
TOTAL_TRAINING_STEPS=3 bash "$recipe/run_8npu.sh"
TOTAL_TRAINING_STEPS=50 bash "$recipe/run_8npu.sh"
```

The wrapper calls the [pinned training script](https://github.com/wangx700/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/run_qwen4.sh)
and passes through additional Hydra arguments. For example, append
`trainer.save_freq=10` to save checkpoints every ten updates.
Evaluation, checkpoint saving and automatic resume are off by default.

| Setting | Default |
| --- | --- |
| Actor and reference | Fully sharded data, expert and vocabulary parallelism all 8, context parallelism 1 |
| Rollout | Two replicas, tensor parallelism 4, pipeline parallelism 1, prefix caching off |
| Batch | 16 prompts, 5 responses each, one optimizer update |
| Token limits per response | 1,024 input, 2,048 output |
| Sampling | Temperature 1.0, top-p 1.0, processed log probabilities |
| Optimizer | AdamW, learning rate 1e-6, Kullback–Leibler loss coefficient 0.01 |

These settings describe one training update. The verifier expects 80 responses per
update and a single actor forward per response. Keep this batch layout for the check.

## Interpret the result

Each run prints a private directory containing `logs/` and `evidence/`.
Keep the evidence private. It can contain prompt and response token IDs and
model tensors. Only load evidence you generated and trust.

1. The [trainer](https://github.com/wangx700/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/verl/trainer/ppo/v1/trainer_base.py#L1664-L1665)
   compares rollout log probabilities with scores recomputed by the old policy.
2. The [actor loss](https://github.com/wangx700/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/verl/workers/utils/losses.py#L136-L137)
   compares the old-policy scores with the gradient-enabled forward pass before the optimizer step.

The capture hook saves valid response positions and stops on any differing
32-bit floating-point pattern. After training, the verifier checks both
comparisons on CPU, requires finite scores and checks all old-policy steps.
Update records lack step and token IDs. The verifier matches their mask positions
and old-policy score sequences across the entire run, including multiplicity.
It cannot assign identical sequences to unique responses. A successful run prints
two zero mismatch counts with the same positive denominator.

To repeat the check for a completed 50-step run, replace the directory below
with the one printed by the launcher.

```bash
python3 "$recipe/verify_scores.py" "$OUTPUT_DIR/grpo.REPLACE_ME/evidence" --steps 50
```

## Historical reference

The [align6645 experiment](https://github.com/vllm-project/zero-mismatch-rl/pull/14)
used DAPO training data at revision `65877096c24ffa7abc4e4fa5edb95cf3413a5674`.
Length filtering retained 17,907 of 17,917 converted examples. Across updates
1–50, the two comparisons each reported **0 mismatches in 6,357,616 valid
response positions** from 4,000 responses. Both checks cover the same tokens.

That run used a custom math reward and additional audit instrumentation. The
public source trees omit compiled binaries and replace private paths. The
historical counts predate this wrapper and have not been rerun with it.
