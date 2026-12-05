# DeepSeek V4 train/rollout numerical alignment on Ascend

This opt-in experiment runs the native verl `FSDPTurboEngineWithLMHead` and a separate native vLLM Ascend worker. It compares original FP32 response-token log probabilities by their int32 bit patterns. The trainer recomputes probabilities from token IDs; it never substitutes rollout probabilities into the model output.

## Reproduction on the configured machine

Prepare the base environment using the
[official verl Ascend quick start](https://github.com/verl-project/verl/blob/main/docs/ascend_tutorial/zh/get_start/quick_start.rst).
Install the additional dependencies in [VALIDATION.md](VALIDATION.md#required-external-dependency).
Set `VERL_TREE` to the training checkout and create `$DIFF0_ROOT/env.sh` with the
Python environment and dependency paths.

```bash
cd "$VERL_TREE"
export DIFF0_ROOT=${DIFF0_ROOT:-"$PWD/.deepseek_v4_diff0"}
bash examples/ascend_extras/deepseek_v4_diff0/run.sh
```

The launcher sources both CANN/ATB environment scripts and the prepared Python environment at `$DIFF0_ROOT/env.sh`. It uses training devices `0,1,2,3,4,5,6,7` and rollout device `9`; `TRAIN_DEVICES` and `ROLLOUT_DEVICE` can select other idle devices with the same topology. `DIFF0_RUN` chooses a new result directory. Existing run directories are rejected so prior evidence is preserved.

Preparation, if needed, is separate:

```bash
source "$DIFF0_ROOT/env.sh"
python examples/ascend_extras/deepseek_v4_diff0/prepare.py
```

Preparation writes a four-layer config and filtered index under `$DIFF0_ROOT/proxy4`, linking the original read-only shards at `$DIFF0_PROXY_MODEL_PATH`. It preserves hidden size, attention heads, and all 256 experts. Compression ratios are `[0,0,4,128]`; MTP is disabled. GSM8K comes from `$GSM8K_JSONL_DIR`; preparation uses `test_old.jsonl` because this machine's `test.jsonl` is a fixture rather than the full test split.

## Acceptance

The default test uses four distinct GSM8K questions expanded to prompt lengths 2053, 513, 129, and 65, with 16 greedy response tokens each. It tests weight versions 0, 1, and 2, with a genuine AdamW update between versions. These are controlled NLL numerical updates on generated tokens, **not a GRPO reward/quality evaluation**. No SFT quality or performance claim is made.

For every version it checks:

- Single-request versus mixed-batch generation: identical tokens and raw logprob bits.
- Decode probabilities versus teacher-forced prefill probabilities for the same tokens.
- Native training recomputation and the gradient-enabled native forward/backward path against the fresh rollout probabilities, on all eight training ranks.
- Two positive finite gradient norms, changed trainable parameters, and three distinct serving-side weight fingerprints after full online synchronization.

The final `acceptance.json` is written only after both processes exit successfully and the verifier evaluates their saved receipts. A zero process exit alone is insufficient. Run `python examples/ascend_extras/deepseek_v4_diff0/verify.py <run-directory>` to recheck evidence. Failed and interrupted runs remain under `.deepseek_v4_diff0/runs`.

## Numerical and execution contract

The tested configuration is four layers, BF16 projections with original FP32 controls preserved, FSDP=8, TP=EP=SP=1, eager execution, no MTP or prefix caching, and one complete unpadded sequence per training microbatch. Packed multiple examples, cached training decode, larger model depth, other parallel layouts, and graph mode require separate validation. The explicit microbatch guard rejects multiple complete sequences.

The implementation is in `verl/experimental/deepseek_v4_batch_invariant`. It shares mHC reduction order and native attention/compressor operations between the independently executed backends. Training uses autograd-capable subclasses and independently checked mathematical backward implementations for native forward operators lacking autograd. RoPE is computed on NPU; grouped output projection, routed/shared expert activation rounding, and router probability accumulation match Ascend serving. Inference uses deterministic per-request KV page ordering and token-ordered C4/C128 compression. This changes rounding relative to the original unpatched implementations and has substantial overhead; no performance ceiling was specified.

The training adapter must be registered before importing the subclasses, and the Ascend custom-op library must be imported after bootstrapping its OPP environment. `train.py` preserves these side-effect imports explicitly. `modeling.install()` is process-local and opt-in; merely importing the package does not patch Transformers. The serving worker also installs its changes explicitly and guards against repeated installation.

Weights stream through verl's HCCL checkpoint engine in 64 MiB buckets. All training ranks participate in DTensor reconstruction. Transformers 5 names are mapped to Ascend names, and packed experts are split through the existing verl export path. The Ascend expert loader writes through transposed views of the live BF16 storage, followed by native post-load processing, including FP32 router weight refresh. No full model checkpoint is copied to disk. The receiver waits for a version-ready marker before starting a collective.

## Independent gradient evidence and limits

The operator probes use independent CPU FP64 references and preserve their original thresholds. The compressor, grouped projection, and actual-domain compressed-attention gradient checks have passing evidence under `.deepseek_v4_diff0`; packaged-source rechecks are under `runs/operator-package-001`.

Two stricter auxiliary comparisons must not be confused with train/rollout bit equality: the mHC pointwise weight-gradient check had 4 failures among 393216 elements (relative L2 error 1.37e-6), while its independent directional finite-difference checks passed; the native hash router's FP64 forward-reference comparison at logit scale 10 had relative L2 1.1913e-5 against a 1e-5 threshold, while its gradient comparisons passed. These failures are retained and their thresholds were not relaxed. Native hash routing uses `exp -> +1 -> log -> sqrt`, which differs slightly from the numerically stable FP64 softplus reference near cancellation.

This directory supplies an explicit numerical acceptance loop. It does not silently alter the existing multi-node GRPO launcher or claim validation for that launcher's TP/EP topology.

## Validated run (2026-12-02, Asia/Shanghai)

`runs/online-sync-003` under `.deepseek_v4_diff0` completed with both process exit
codes 0. The receipt verifier passed after independently rechecking 192 response
tokens per path (three versions, four prompts, 16 tokens each), on all eight
training ranks. Both recomputation and gradient-enabled forward matched the
serving FP32 bits exactly, including after both online weight updates. The two
AdamW gradient norms were 51.12928009033203 and 12.15588092803955; each update
changed 16386 local head elements on rank 0. Each version synchronized 3176
tensors, and all three serving head digests differed.

The user explicitly accepted the controlled AdamW/NLL numerical acceptance scope.
A separate unchanged GSM8K reward probe returned zero rewards for all 32 sampled
responses; this run does not establish a non-degenerate GRPO update or quality.
The auxiliary operator failures described above remain open and are not waived.

The final CPU suite passed 50 tests; Ruff, launcher shell syntax, and tracked
patch whitespace checks passed. The NPU run used the saved separate training and
inference launch scripts in its result directory. The combined `run.sh` supervisor
has CPU failure/cleanup coverage but has not itself completed an NPU run. The
saved `train.py` and `rollout.py` capture the scripts used for that run; current
scripts additionally state the already-used FP32/raw-logprob defaults explicitly.
Current finalized sources, patches, receipts, and their hashes are collected in
`.deepseek_v4_diff0/delivery-014`. Those hashes describe the delivery snapshot,
not a retroactive claim of a pre-run source manifest.

## Historical NLL fixture: response 8K, twenty updates

```bash
bash examples/ascend_extras/deepseek_v4_diff0/run_8k_20steps.sh
```

This preset generates exactly 8192 response tokens (ignoring EOS) for two distinct
prompts of lengths 129 and 65, performs 20 controlled AdamW/NLL updates, and checks
all 21 weight versions, including the final post-update version. Training uses
NPU 0–7 and rollout uses NPU 9 by default. Every version retains the single/mixed
batch and prefill/decode comparisons plus both independent training paths on all
ranks. Any mismatch fails the run. The acceptance verifier reads the saved
`experiment-config.json` and requires every configured token and update.

The general launcher also accepts `DIFF0_STEPS`, `DIFF0_RESPONSE_TOKENS`, and
`DIFF0_LENGTHS`; their defaults preserve the original two-update experiment.
The 8K preset allows up to 24 hours for each cross-process receipt wait. Runtime
is not bounded by the previous 16-token experiment. Logs and source snapshots are
saved under `.deepseek_v4_diff0/runs/$DIFF0_RUN`. A running process is not evidence
of zero diff; only a successful final `acceptance.json` establishes this matrix.

## Native GRPO integration in progress

The requested target now keeps DeepSeek-V4 and GSM8K, uses actual grouped rewards
and native GRPO advantages, and requires end-to-end rollout/recompute/update
agreement over 20 updates with the current 4096-token response limit and natural EOS.
Use `run_grpo_4k_20steps.sh` for this target. The earlier NLL
acceptance is not evidence that this target has passed.

`actor_rollout_ref.model.external_lib=verl.experimental.deepseek_v4_batch_invariant.register_grpo`
provides explicit model registration for the native trainer. Setting
`VERL_GRPO_DIFF0_DIR` enables raw FP32 receipt checks in native logprob recomputation
and the gradient-enabled PPO loss path. It rejects bypass recomputation and batches
with no finite nonzero advantages. Use synchronous, on-policy training with one PPO
epoch and one optimizer minibatch per rollout batch when enforcing pre-update bit
identity; comparisons after deliberately changing the policy are not meaningful.
The normal PPO loss and GSM8K reward are retained. The audit alone does not establish
weight synchronization, reward quality, or a completed twenty-step run.

The full-model PP16/TP1 reward probe is under
`.deepseek_v4_diff0/runs/full-grpo-reward-001`. It uses original BF16 weights,
unmodified GSM8K strict rewards, and normal EOS stopping with response cap 8192.
This is a reward diagnosis without batch-invariant patches, not a training run.
The experimental native GRPO recipe uses two TP1/PP8 rollout replicas and
16 training ranks with FSDPTurbo offload. Completed startup and reward probes
do not establish optimizer correctness or twenty-step acceptance.

## User-selected top32 checkpoint (2026-12-03)

Set `GRPO_MODEL_PATH` to the Top32 checkpoint. It preserves all 43 layers.
Its first three layers retain 256 experts, while later layers have 32. The
checkpoint is read-only. `expert_config.layer_expert_config` creates independent
per-layer training configurations; the Ascend loader uses matching per-layer
routers/experts and a sufficiently large expert-name mapping. Unsupported MTP,
expert load balancing, and shared-expert fusion are rejected for this configuration.

Header/index auditing found 130930528840 indexed tensor bytes, with expected
expert IDs and router dimensions in all 43 layers. This is a structure audit,
not a checksum of every tensor payload. Training and Ascend helper tests each
passed eight cases; representative HF meta modules confirmed both expert sizes.
Actual startup checks are under `.deepseek_v4_diff0/runs/top32-engine-init-001`
(training NPU 0–7) and `top32-grpo-reward-001` (serving PP8/TP1, NPU 8–15).
Neither startup nor a reward probe is end-to-end GRPO/zero-difference acceptance.


Top32 may store compressor norm parameters in BF16. The shared training adapter
promotes them to FP32 at the Ascend Compressor boundary, matching the serving
kernel contract, while its autograd function returns gradients in the original
parameter dtype. Six NPU regression cases cover BF16/FP32 norm storage, C4/C128
compression, bitwise forward equality, and finite nonzero matching gradients:
`tests/workers/test_deepseek_v4_compressor_on_npu.py`.

The full-model GRPO recipe sets FSDP `output_dtype=null` as well as
`param_dtype=null`. This preserves the adapter's native mixed output types, including FP32 controls, and mixed parameter types. A blanket BF16 output cast changes the
43-layer model's log probabilities; it is not an allowed diff0 approximation.

## Published source snapshot

See [VALIDATION.md](VALIDATION.md) for the paired repository branches, required FSDPTurbo patch, publication checks, and incomplete GRPO acceptance status.
