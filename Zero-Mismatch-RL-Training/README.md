# Zero-Mismatch RL Training on Ascend

This recipe checks whether rollout and training produce bitwise-identical raw FP32
response-token log probabilities for the same tokens at the same policy version.
The validation scope depends on the model, workload, and parallel topology below.

## Check out the recipe

From the `verl-ascend-recipe` root on Linux. The vLLM Ascend branch has paths that differ only by case and needs a case-sensitive filesystem.

```bash
git submodule update --init -- Zero-Mismatch-RL-Training
cd Zero-Mismatch-RL-Training
RECIPE_ROOT="$PWD"
VERL_TREE="$RECIPE_ROOT/rl-zero-mismatch-verl"
ASCEND_TREE="$RECIPE_ROOT/rl_zero_mismatch_vllm_ascend"
```

Both submodules come from branches of this repository. Git checks out the pinned
commits recorded in the parent tree.

| Component | Source branch | Pinned commit |
| --- | --- | --- |
| vLLM Ascend rollout | `rl_zero_mismatch_vllm_ascend` | [`4836f5c7`](https://github.com/verl-project/verl-ascend-recipe/tree/4836f5c70e3c7120bfe794df47b89a86c2084321) |
| verl training | `rl-zero-mismatch-verl` | [`17e74446`](https://github.com/verl-project/verl-ascend-recipe/tree/17e744464dee57f191decbe0613148bad66711ce) |

## Required verl version

See [REQUIRED_VERL.txt](REQUIRED_VERL.txt) for the training revision. For this
recipe, use the submodule checkout and the model-specific setup below.

## Model coverage

| Model | Verified configuration and scope |
| --- | --- |
| Xing4.0-29B-A4B | Historical acceptance on the full 40-layer BF16 model. Megatron TP2/PP2/EP8/ETP1/CP1 on 16 NPU ranks and eager rollout TP8/EP8 on eight reused ranks. 30 real optimizer updates, 31 weight versions, and zero bit mismatches across 155 comparisons and 15,872 FP32 elements. [Raw tensors and audit](https://github.com/verl-project/verl-ascend-recipe/blob/17e744464dee57f191decbe0613148bad66711ce/examples/zero_mismatch/xing4/evidence/README.md) |
| Qwen3.5-35B-A3B | Historical acceptance on the full 40-layer BF16 model with the same training and rollout parallel sizes. Two native optimizer updates and three weight versions, with zero bit mismatches across decode/prefill, batching, native recompute, and gradient-enabled forward. The probe used fixed nonzero PPO advantages and DAPO prompt prefixes. [Independent audit](https://github.com/wucong25/verl/blob/6b4e86ccc4d30996620bd694daa7c2cbbd7135bb/.zero_diff/delivery/verification-summary.json) |
| DeepSeek-V4-Flash-BF16 | Experimental. The four-layer proxy passed two controlled AdamW/NLL updates and checked 192 response tokens per path across three weight versions on all eight training ranks. For the 43-layer Top32 derivative, the published GRPO record covers two of the planned 20 updates with bitwise agreement on the reported paths. Final GRPO acceptance remains pending. [Experiment](https://github.com/verl-project/verl-ascend-recipe/blob/17e744464dee57f191decbe0613148bad66711ce/examples/ascend_extras/deepseek_v4_diff0/README.md) and [publication status](https://github.com/verl-project/verl-ascend-recipe/blob/17e744464dee57f191decbe0613148bad66711ce/examples/ascend_extras/deepseek_v4_diff0/VALIDATION.md) |

The completed runs above are historical. The paired commits have not been
revalidated end to end on NPU as part of this recipe.

## Launch end-to-end RL

Use a prepared Linux Ascend container with CANN, ATB, and the model-specific
dependencies. Activate the container's Python environment before running these
commands. Use separate environments where dependency versions differ.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
python -m pip install --no-deps --no-build-isolation -e "$VERL_TREE" -e "$ASCEND_TREE"
```

### Qwen3.5-35B-A3B GRPO on 16 NPUs

Use one 16-NPU Ascend A3 node and the Megatron, MindSpeed-Bridge, Ascend GDN
(`fla_npu`), and vLLM dependencies listed in the [base Qwen launcher](https://github.com/verl-project/verl-ascend-recipe/blob/17e744464dee57f191decbe0613148bad66711ce/examples/grpo_trainer/run_qwen3_5_35b_megatron.sh).
Use the pinned vLLM Ascend submodule from this recipe. The command below uses
the base launcher's GEO3K workload and enables the train/rollout arithmetic
options from the Qwen numerical recipe. It runs generation, rule-based reward
scoring, GRPO advantage computation, actor optimization, and rollout weight
updates through `verl.trainer.main_ppo`.

```bash
cd "$VERL_TREE"
export HF_MODEL_PATH=/mnt/weight/Qwen3.5-35B-A3B
GEO3K_DIR="$PWD/data/geo3k"
mkdir -p "$GEO3K_DIR"
python examples/data_preprocess/geo3k.py --local_save_dir "$GEO3K_DIR"

export DEVICE=npu NDEVICES_PER_NODE=16 TP=2 PP=2 CP=1 EP=8 ETP=1 GEN_TP=8
export VERL_USE_UV=0 MTP_ENABLE=False VLLM_BATCH_INVARIANT=1
export train_path="$GEO3K_DIR/train.parquet" test_path="$GEO3K_DIR/test.parquet"
bash examples/grpo_trainer/run_qwen3_5_35b_megatron.sh   trainer.logger='[console]'   trainer.experiment_name=qwen35-grpo-aligned   trainer.total_training_steps=20   trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq=-1   actor_rollout_ref.actor.use_kl_loss=False   actor_rollout_ref.actor.ppo_epochs=1   actor_rollout_ref.rollout.expert_parallel_size=8   actor_rollout_ref.rollout.enforce_eager=True   actor_rollout_ref.rollout.enable_chunked_prefill=False   actor_rollout_ref.rollout.enable_prefix_caching=False   actor_rollout_ref.rollout.calculate_log_probs=True   actor_rollout_ref.rollout.logprobs_mode=raw_logprobs   actor_rollout_ref.rollout.temperature=1   actor_rollout_ref.rollout.top_p=1   actor_rollout_ref.rollout.top_k=-1   '~actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config'   ++actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=False   +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.training_tensor_parallel_size=2   +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.training_router_math=True   +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.training_expert_math=True   +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.training_attention_math=True   +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.training_logprob_math=True   +actor_rollout_ref.actor.megatron.override_mcore_model_config.preserve_gdn_a_log_fp32=True   +actor_rollout_ref.actor.megatron.override_mcore_model_config.preserve_gdn_norm_export_fp32=True   +actor_rollout_ref.actor.megatron.override_mcore_model_config.npu_batch_invariant_matmul=True   +actor_rollout_ref.actor.megatron.override_mcore_model_config.npu_batch_invariant_reduction=True   algorithm.rollout_correction.bypass_mode=False
```

Monitor `training/rollout_probs_diff_valid` and
`training/rollout_logprobs_mismatch_count` during training. A valid batch with
zero mismatches indicates numerical equality for that batch's recomputed
response log probabilities. The GEO3K GRPO command is an unverified integration
configuration. The historical bitwise results below apply to the fixed DAPO
prompt numerical probe, which also checks the gradient-enabled path.

### DeepSeek V4 Top32 GRPO on 16 NPUs

Use the 43-layer Top32 checkpoint at `/mnt/deepseekv4_top32`, the pinned vLLM
Ascend tree with compiled custom operators at `/vllm-ascend`, and the vLLM
checkout at `/vllm`. Mount the training submodule at `/home/w00848261/verl`
for the historical launcher. Build the prepared environment with the pinned
FSDPTurbo revision and [supplied nested-wrap patch](https://github.com/verl-project/verl-ascend-recipe/blob/17e744464dee57f191decbe0613148bad66711ce/examples/ascend_extras/deepseek_v4_diff0/VALIDATION.md#required-external-dependency).

Create `/home/w00848261/verl/.deepseek_v4_diff0/env.sh` with these settings,
using the installed FSDPTurbo source path for `FSDPTURBO_ROOT`:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export DIFF0_ROOT=/home/w00848261/verl/.deepseek_v4_diff0
export FSDPTURBO_ROOT=/path/to/FSDPTurbo
export PYTHONPATH="/home/w00848261/verl:/vllm:/vllm-ascend:${PYTHONPATH:-}"
```

Then prepare GSM8K parquet files and start the native GRPO trainer. It uses
two TP1/PP8 vLLM replicas, GSM8K rewards with natural EOS, a 4096-token
response cap, 16-rank FSDPTurbo actor training, and post-update weight sync.

```bash
cd /home/w00848261/verl
source .deepseek_v4_diff0/env.sh
example=examples/ascend_extras/deepseek_v4_diff0
mkdir -p "$DIFF0_ROOT/data"
python examples/data_preprocess/gsm8k.py --local_save_dir "$DIFF0_ROOT/data"
export VERL_GRPO_DIFF0_DIR="$DIFF0_ROOT/runs/grpo-001/audit"
bash "$example/run_grpo_4k_20steps.sh" trainer.resume_mode=disable
python "$example/verify_grpo_receipts.py" "$VERL_GRPO_DIFF0_DIR"
```

Use a new audit directory for each run. The verifier requires all 20 real
optimizer updates, nonzero GRPO advantages, and a final policy check. It writes
`acceptance.json` alongside the audit directory. The published record covers
two updates.

## Reproduce the numerical acceptance runs

### Xing4.0-29B-A4B

Use Python 3.12, torch 2.10.0, torch-npu 2.10.0.post7, and the dependency
checkouts pinned in the [Xing4 setup](https://github.com/verl-project/verl-ascend-recipe/blob/17e744464dee57f191decbe0613148bad66711ce/examples/zero_mismatch/xing4/README.md).
The published runner uses fixed PPO advantages to verify real optimizer updates,
resident IPC weight sync, and bitwise agreement on 16 NPU ranks. The published
Xing4 recipe has no reward-driven end-to-end GRPO launcher.

```bash
cd "$VERL_TREE"
python -m pip install --no-deps 'git+https://github.com/XingChen-AGI/xing4-vllm-plugin.git@b087d14fb517a1000cd9458e7784fb6b910cedda'
python -m pip install --no-deps -e examples/zero_mismatch/xing4/plugin
export XING_MODEL_PATH=/path/to/Xing4.0-29B-A4B
export XING_WORK_DIR=/path/to/short-work-dir
bash examples/zero_mismatch/xing4/run_acceptance.sh smoke-001 1
bash examples/zero_mismatch/xing4/run_acceptance.sh full-001 30
```

Include the `xing4_zero_mismatch` entry point if `VLLM_PLUGINS` is set.
Choose unused run names. The launcher writes raw tensors, weight-sync receipts,
and audit results under `$XING_WORK_DIR/runs/<run-name>`. Check the saved
evidence on CPU with PyTorch and NumPy:

```bash
python examples/zero_mismatch/xing4/verify_saved_evidence.py
```

### Qwen3.5-35B-A3B fixed-prompt acceptance

Use a separate checkout and a prepared 16-NPU environment with the source
stack in the [full-model configuration](https://github.com/wucong25/verl/blob/6b4e86ccc4d30996620bd694daa7c2cbbd7135bb/.zero_diff/review/full-v1.md).
The scripts expect `/home/w00848261/verl`, the checkpoint directory
`/mnt/weight/Qwen3.5-35B-A3B`, and the input file
`/mnt/share/datasets/dapo-math-17k/dapo-math-17k.parquet`. Match these paths
inside a dedicated container or update the historical scripts together. Prepare
Ray token authentication using the local setup recorded in `.zero_diff/env.sh`.

```bash
git clone https://github.com/wucong25/verl.git /home/w00848261/verl
cd /home/w00848261/verl
git checkout --detach 6b4e86ccc4d30996620bd694daa7c2cbbd7135bb
source .zero_diff/env.sh
python .zero_diff/make_case_manifest_full.py
bash .zero_diff/run_full_v1_002.sh
```

Check `.zero_diff/runs/full-online-002/result.json` for `passed: true`.

### DeepSeek V4 four-layer NLL proxy

Use the same DeepSeek environment described above. Proxy preparation reads
the original BF16 weight shards at `/mnt/weight/DeepSeek-V4-Flash-BF16` and
the local GSM8K JSONL files from the
[documented paths](https://github.com/verl-project/verl-ascend-recipe/blob/17e744464dee57f191decbe0613148bad66711ce/examples/ascend_extras/deepseek_v4_diff0/README.md#reproduction-on-the-configured-machine).

```bash
cd /home/w00848261/verl
source .deepseek_v4_diff0/env.sh
example=examples/ascend_extras/deepseek_v4_diff0
python "$example/prepare.py"
export TRAIN_DEVICES=0,1,2,3,4,5,6,7 ROLLOUT_DEVICE=9 DIFF0_RUN=proxy-001
bash "$example/run.sh"
python "$example/verify.py" "$DIFF0_ROOT/runs/$DIFF0_RUN"
```

## Changes and measured performance

| Model | Change | Available performance evidence |
| --- | --- | --- |
| Xing4 | Megatron bridge and FP32 export, batch-invariant GEMM and vocab reductions, resident IPC weight synchronization | Historical optimized native inference, training update, and combined timings below. Individual changes have no isolated baseline. |
| Xing4 | Rollout mHC/Sinkhorn, attention, RoPE, row reduction, router and expert arithmetic. The Sinkhorn kernel fuses 20 iterations while preserving the original summation order. | The fused-Sinkhorn version cut batch-4 rollout time by 23.96% at 16 output tokens and 22.79% at 64 versus the previous aligned implementation. Residual overhead versus ordinary rollout was 19.67% and 14.38%, respectively. [Implementation](https://github.com/verl-project/verl-ascend-recipe/blob/4836f5c70e3c7120bfe794df47b89a86c2084321/docs/source/developer_guide/xing4_zero_mismatch.md) |
| Qwen3.5 | FP32 GDN `A_log` and norm export, Ascend GDN with a 64-row zero guard for triangular solve, and short cached FA queries left-padded to 16. Aligned reductions, normalization, MoE routing/expert arithmetic, and FP32 log probabilities. | `full-online-002` measured 11.72–13.82 s for rollout diagnostics, 11.37–18.37 s for native training-side diagnostics across all versions, and 11.84–12.02 s for the two IPC updates. No matched BI-off baseline or per-change timing is published. [Change notes](https://github.com/wucong25/verl/blob/6b4e86ccc4d30996620bd694daa7c2cbbd7135bb/.zero_diff/review/full-v1.md) and [timing receipts](https://github.com/wucong25/verl/blob/6b4e86ccc4d30996620bd694daa7c2cbbd7135bb/.zero_diff/delivery/verification-summary.json) |
| DeepSeek V4 | Matched mHC reduction order, attention/Compressor/RoPE, grouped projections, and MoE rounding. Deterministic KV page order and token-ordered C4/C128 compression. Mixed BF16/FP32 FSDPTurbo units, layer-specific expert counts, and HCCL weight restoration with FP32 router refresh. | The experiment reports overhead qualitatively. No matched numeric baseline or per-change latency is published. [Training and rollout changes](https://github.com/verl-project/verl-ascend-recipe/blob/17e744464dee57f191decbe0613148bad66711ce/examples/ascend_extras/deepseek_v4_diff0/README.md) |

### Xing4 historical timings

Times are seconds. Positive overhead means slower than the ordinary baseline.
These workloads were measured in separate historical runs. The training bridge
was unchanged between the previous aligned and fused-Sinkhorn variants, so the
training and total timing differences do not isolate an effect of the kernel.

| Workload | Ordinary baseline | Previous aligned | Fused Sinkhorn | Overhead vs ordinary |
| --- | ---: | ---: | ---: | ---: |
| Rollout, batch 4, 16 output tokens | 6.014 | 9.465 | 7.197 | +19.67% |
| Rollout, batch 4, 64 output tokens | 22.300 | 33.038 | 25.507 | +14.38% |
| Native inference | 1.310 | 1.431 | 1.366 | +4.25% |
| Native training update | 5.660 | 6.717 | 5.580 | −1.41% |
| Native total | 6.970 | 8.210 | 6.884 | −1.23% |

The rollout benchmark used warmup and three measured repetitions, and the
16-token record includes a 13.36 s outlier. The source also reports the original
strict implementation. [Raw CSV](https://github.com/verl-project/verl-ascend-recipe/blob/17e744464dee57f191decbe0613148bad66711ce/examples/zero_mismatch/xing4/evidence/full-opt20-30steps-001/performance.csv) · [Benchmark report](https://github.com/verl-project/verl-ascend-recipe/blob/17e744464dee57f191decbe0613148bad66711ce/examples/zero_mismatch/xing4/evidence/full-opt20-30steps-001/performance-report.json)
