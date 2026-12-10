# Validation evidence and limits

Probability MAE compares `exp(logprob)`; raw logprob MAE is a separate metric. Real response masks exclude padding. Local tensor errors, Graph/Eager errors, and Actor/Rollout errors have different meanings and are not pooled.

## Run09: CountBenchQA, V2 Eager

Historical run ID: `profiler-newfour-b64n8-r1024-eager-20261203-09`, completed three steps with exit code 0. BS64 means 64 training prompts, `n=8` gives 512 responses per step. Prompt and response caps were 1024, and normal EOS was respected. This was not a Geo3K run or a train-batch-size-16 result.

| Step | Probability MAE | Raw logprob MAE | Reward mean |
| --- | --- | --- | --- |
| 1 | 0.008900381624698639 | 0.023714857175946236 | 0.931640625 |
| 2 | 0.008663908578455448 | 0.022399835288524628 | 0.880859375 |
| 3 | 0.009430442936718464 | 0.025271035730838776 | 0.91015625 |

Run09 collected nine profiler timelines and twelve memory snapshots. Its profiler windows were representative, not continuous full-job traces. The ordinary performance reference was the separate unprofiled Run08, whose post-initialization steps 2/3 reported 118.241372 response tokens/s rollout and 56.622725 response tokens/s end-to-end. Its text-model Actor MFU estimate was 0.442580%, excluding vision and recomputation FLOPs. Do not attribute these Run08 timings to Run09 or to this candidate.

The revised launcher removes historical experiment/profiler management, uses placeholder paths and a configurable log directory, and selects V1 Eager or Graph. Run09 used V2 Eager, so this is not an executed Run09 snapshot. It has not been rerun with the assembled patch set.

## Run111/120: Geo3K, V1 Graph, native Actor Attention

- Run111 compared Graph/Eager in one process on identical weights and 16 saved requests. The 12,767 independent valid positions had probability/raw MAE 0 and identical FP32 logits. Exact16, 15-to-16, 5/6/7-to-8, and uneven DP loads were covered. Here 16 is inference request count.
- Run120 completed four real RL steps: one cold step and three stable steps, four Actor updates, and five synchronizations. Probability MAEs were approximately `0.00674015 / 0.00661736 / 0.00680133 / 0.00701066`; median stable-step time was 863.402616 seconds. Post-update Graph was observed for generations 2/3/4. No fifth rollout followed the fourth update.

These runs did not use TND. They do not validate TND merely because their fixes are retained in a later cumulative patch.

### Run120 evidence files

Run ID: `geo3k-four-v1-graph-sender-boundary-1k-20261209-120`, 2026-12-09. Full 43-layer / 256-expert BF16 model, four nodes / 64 logical NPUs; Actor TP1/PP4/DP16/EP16, rollout TP8/DP8/EP64. Each step sampled 512 responses from 64 prompts, with 1024-token prompt/response caps and normal EOS. V1 used `FULL_DECODE_ONLY` with capture sizes `[2,4,8,16]`; TND was disabled.

| Step | Valid response tokens | Probability MAE | Raw logprob MAE | Nonfinite | Reward mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 266814 | 0.006740153569 | 0.018319147181 | 0 | 0.534375012 |
| 2 | 234826 | 0.006617364621 | 0.018229892282 | 0 | 0.580078065 |
| 3 | 233990 | 0.006801326187 | 0.019118449815 | 0 | 0.555468738 |
| 4 | 231189 | 0.007010658122 | 0.019744906096 | 0 | 0.534374952 |

The [unaltered final receipt](evidence/run120/FINAL_BASELINE_RECEIPT.json) has SHA256 `81b1b6c72edaa7c9977e18a94d71f10c1aa16c004ff5d48a42a6fba95f95e3ca`. It records four completed steps, three stable steps, four Actor updates, five synchronizations, and head exit code 0. The three post-update generations 2/3/4 executed 132,792 / 132,312 / 130,776 real decode replays, counted as rank calls.

The [metric/log excerpt](evidence/run120/METRICS_EXCERPT.json) preserves the four step records and the original completion lines 30071 / 30221 / 30353 / 30620 from `launcher.log`. Its provenance records the source snapshot, log bundle, full log member, and per-line SHA256 hashes. The snapshot and log were checked against the receipt before extracting these records. The table uses the response-mask consistency guard's metrics; console FP32 reductions differ slightly in the final digits. Original absolute evidence paths remain in the receipt for audit.

The aggregate Probability MAE gate passed. The separate first-response-token Probability MAEs were `0.106088877527 / 0.108152834907 / 0.110157314856 / 0.095893988402`; that subset is not accepted by the aggregate gate. The receipt also makes no protocol-root-cause fix claim. These scope limits do not change the recorded four-step completion or actual Graph replay evidence.

## Run143/144: experimental TND

Run143 used the full 43-layer/256-expert model and saved 16-request input. Native/TND Actor fixed-forward comparison reported probability MAE `0.006491501419`, raw MAE `0.019784526578`, and nonfinite 0. The first-response-token MAE `0.088106070805` remained unresolved.

Run144 completed one cold real RL step: probability MAE `0.006607952475`, raw MAE `0.018037454220`, reward `0.544921875`, and step time 1455.866402 seconds. All 64 ranks executed TND backward and optimizer work, then synchronized weights and woke rollout. Reported successful TND calls were 66,048 forward and 22,016 backward. Across ranks there were 256 capture objects and 144,768 FULL replay executions. These counts are not requests or tokens. Updated weights were not subsequently decoded: the next-decode count was 0.

Recorded generation/logprob/Actor/synchronization times were 451.939669 / 129.419282 / 740.738822 / 108.322979 seconds. Stages overlap and include lifecycle work, so these cannot be added to reconstruct the wall time. One cold step does not demonstrate TND speedup.

## Current-verl token processing: CPU only

The eight-file adaptation passed 215 tests, zero failures, zero skips in Linux, Python 3.12.16, Torch 2.10.0+cpu, Transformers 5.10.0, TensorDict 0.10.0, and pytest 8.4.2:

```bash
VERL_USE_EXTERNAL_PLUGINS=none python -m pytest -q \
  tests/utils/test_deepseek_v4_vision_on_cpu.py \
  tests/utils/test_continuous_token_on_cpu.py \
  tests/utils/test_tokenizer_normalize_on_cpu.py \
  tests/utils/test_continuous_token_check_on_cpu.py
```

Ruff 0.12.2 and the recorded focused checks passed. Full pre-commit was not green: Windows initially lacked Bash/sh on PATH; the test-layout validator also failed on three existing root tests in the clean base. Follow-up Bash naming, Linux config generation, and warnings-as-errors compileall checks passed. The CPU environment differed from the upstream lock, and no new NPU acceptance was claimed.

## Outstanding checks

1. Reproduce a complete environment and run fixed-input numerical gates for the exact assembled source/configuration.
2. Resolve the TND first-response-token discrepancy, and test the next Graph rollout after a real TND Actor update.
3. Complete TND full-vocabulary logits checks and at least three stable full RL steps before drawing performance conclusions.
4. Verify new-machine builds and processor/tokenizer/data prerequisites. CP greater than 1, dynamic batching, asynchronous training, and checkpoint save/resume are not accepted by these results.

No 24-hour training acceptance or launch is claimed. Historical numerical assertions, nonfinite checks, and failure evidence are retained.

## Recipe packaging checks

On 2026-12-10, all 13 exported patches passed isolated apply, postimage-hash, reverse-apply, and preimage checks against archived files or the recorded current-verl base. These cover 104 historical runtime files, three processor files, eight current-verl files, and a required two-file runtime-compatibility follow-up. The follow-up overlaps two historical files: there are 115 distinct source paths and 117 checked patch postimages. This verifies exported file content, not the completeness of a runnable environment.

The launcher passed Bash syntax and five mocked cases: default Eager, Graph selected by environment, CLI mode/training overrides, propagation of trainer exit code 7, and rejection of an invalid mode. The four valid launch cases also verified nested log-directory creation and Ray forwarding with spaces in the path. These mocks capture arguments without importing verl, Ray, or NPU packages. Ten focused reward assertions also passed.

Nine CPU stub tests passed for the required runtime-compatibility follow-up: both modes retain all three numerical controls; Eager does not require capture; Graph still requires all capture sizes and checks parameter layout after synchronization; live mode changes and native failures still raise; worker timers create nested directories. Replay is a stub in these tests, not hardware replay evidence.

```bash
python DeepSeek-V4-Flash-Vision/tests/test_runtime_compat.py
```

The following six CPU data/reward tests passed with Python 3.12, PyArrow 21.0.0, and Pillow 11.3.0. They cover exact decoded-pixel label recovery across different PNG encodings, mismatched images, conflicting references, preserved existing labels, reward parsing, and absent-label errors:

```bash
uv run --no-project --python 3.12 --with pyarrow==21.0.0 --with Pillow==11.3.0 \
    python DeepSeek-V4-Flash-Vision/tests/test_countbenchqa.py
```

Ruff 0.14.10 lint and format checks passed for the recipe's four Python files. Historical source inside patch files is preserved byte-for-byte and was not reformatted. The new recipe tests are not yet wired into the repository CI workflow; that integration is deferred. The full repository CI was not run.
