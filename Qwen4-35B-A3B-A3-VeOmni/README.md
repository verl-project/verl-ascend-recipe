# Qwen4-35B-A3B GRPO on Ascend A3 with VeOmni

Run one GRPO job on a single Ascend A3 node with 16 logical devices.
The actor uses native VeOmni FSDP2 with expert and per-layer embedding
(PLE) parallelism. vLLM Ascend generates the rollouts. The recipe uses
full weight updates, R3 router replay and FP32 logits.

## Required `verl` version

[REQUIRED_VERL.txt](REQUIRED_VERL.txt) pins the four component commits,
their base revisions on the respective upstream main branches and the
expected Git trees. Each component branch carries its own project history.
Use the commit links for reproduction and the branch links to inspect code.

| Component branch | Upstream base | Tested revision | Delta from base |
| --- | --- | --- | --- |
| [VeOmni](https://github.com/JeffDamon/verl-ascend-recipe/tree/qwen4-ascend-a3-veomni/veomni) | [`1f557cba23`](https://github.com/ByteDance-Seed/VeOmni/commit/1f557cba23191bba15b28728f3e201e96083b3fa) | [`d04bbaa0e8`](https://github.com/JeffDamon/verl-ascend-recipe/commit/d04bbaa0e856d39fa95ea5cd0e7908971c0e5874) | [Changes](https://github.com/JeffDamon/verl-ascend-recipe/compare/1f557cba23191bba15b28728f3e201e96083b3fa...d04bbaa0e856d39fa95ea5cd0e7908971c0e5874) |
| [verl](https://github.com/JeffDamon/verl-ascend-recipe/tree/qwen4-ascend-a3-veomni/verl) | [`a36088ec1c`](https://github.com/verl-project/verl/commit/a36088ec1cc5d5d7c5752876ce67df1a54da1adb) | [`d5185ecc9d`](https://github.com/JeffDamon/verl-ascend-recipe/commit/d5185ecc9dd7c2c14ed3abcedacefd947dc69a0a) | [Changes](https://github.com/JeffDamon/verl-ascend-recipe/compare/a36088ec1cc5d5d7c5752876ce67df1a54da1adb...d5185ecc9dd7c2c14ed3abcedacefd947dc69a0a) |
| [vllm](https://github.com/JeffDamon/verl-ascend-recipe/tree/qwen4-ascend-a3-veomni/vllm) | [`65ada0c40e`](https://github.com/vllm-project/vllm/commit/65ada0c40e18d1100deee9c3deb351326a309e82) | [`65ada0c40e`](https://github.com/JeffDamon/verl-ascend-recipe/commit/65ada0c40e18d1100deee9c3deb351326a309e82) | Unmodified main revision |
| [vllm-ascend](https://github.com/JeffDamon/verl-ascend-recipe/tree/qwen4-ascend-a3-veomni/vllm-ascend) | [`62dd0873ce`](https://github.com/vllm-project/vllm-ascend/commit/62dd0873ce1920746012acff12dbf57ef7f0fdc2) | [`215e90939d`](https://github.com/JeffDamon/verl-ascend-recipe/commit/215e90939d499cf0c34771e189396d7faaa57059) | [Changes](https://github.com/JeffDamon/verl-ascend-recipe/compare/62dd0873ce1920746012acff12dbf57ef7f0fdc2...215e90939d499cf0c34771e189396d7faaa57059) |

The pinned revisions include the Qwen4 contributions from
[xssty123/verl](https://github.com/xssty123/verl/commit/f0d06d2d118699c15337fbc416df33d10877fe06)
and [wangx700/vllm-ascend PR 4](https://github.com/wangx700/vllm-ascend/pull/4).
The A3 changes extend the compiled TextGR decode path to 16 eligible
rows and handle full refresh in the hybrid rollout service. All changes
are already in the source trees. Do not apply extra patches.

The repository's `install_verl.sh` resolves only the verl dependency.
Use the steps below for the full A3 environment.

## Prerequisites

- A dedicated Linux aarch64 node with 16 free Ascend 910 logical devices
  (64 GiB each), working drivers, HCCL, Docker, Git and Bash.
- The Qwen4 A3 openEuler image with Python 3.12, CANN 9.3.0.P253,
  torch 2.10.0, torch-npu 2.10.0.post7 and triton-ascend 3.6.0.post2.
  Provision it before starting. The tested local image tag was
  `quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3-openeuler`.
  Registry access and image distribution are separate from this recipe.
- The original Qwen4-35B-A3B checkpoint, including PLE weights,
  tokenizer and configuration. Use a trusted checkpoint because the
  launcher enables `trust_remote_code`.
- DAPO Math 17k training and AIME 2025 validation Parquet files in
  verl RL format with prompts and reward metadata.

The image must supply the vLLM Rust binary, generated version modules,
Ascend native extensions and CANN custom operators under
`/vllm-workspace/{vllm,vllm-ascend}`. The preparation step copies these
build artifacts into the new checkouts and verifies the Git trees again.
An untagged development build of vLLM was used for the A3 run. A different
vLLM version can change hybrid sleep and weight refresh behavior.

## 1. Fetch and prepare

Run the following commands from the recipe repository root. Select a
new local working directory with enough space for the dependencies,
model caches, compiled kernels and logs.

```bash
set -euo pipefail
export RECIPE="$PWD/Qwen4-35B-A3B-A3-VeOmni"
export WORK=/data/qwen4-a3-run
export IMAGE=quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3-openeuler
mkdir -p "$WORK"
bash "$RECIPE/fetch_sources.sh" "$WORK/src"

docker run --rm --entrypoint bash \
    -v "$RECIPE:/recipe:ro" -v "$WORK:/job" \
    "$IMAGE" /recipe/docker/prepare.sh
```

For an offline training node, run `fetch_sources.sh` on a connected
Linux machine and copy the entire `src` directory, including all four
`.git` directories and symlinks. Put the distributions listed in
[docker/requirements-a3.txt](docker/requirements-a3.txt) in
`$WORK/wheels` before running the preparation container. The installer
uses only this directory when it exists. The hashes cover the tested
ANTLR wheel and the upstream source archive for the same release.
On a connected Linux aarch64 host with Python 3.12, setuptools and wheel,
prepare the offline directory with the following command.

```bash
python3 -m pip download --no-deps --no-build-isolation --require-hashes \
    -r "$RECIPE/docker/requirements-a3.txt" -d "$WORK/wheels"
```

## 2. Check and launch

Replace the three input paths below with absolute paths on the host.
The example uses a privileged container with host networking and IPC.
Run it only on a dedicated, trusted A3 host. The four checkouts, model
and both datasets are mounted read-only. Use a unique container name.

```bash
export MODEL_PATH=/data/Qwen4-35B-A3B
export TRAIN_FILE=/data/dapo-math-17k/dapo-math-17k.parquet
export TEST_FILE=/data/aime2025/test.parquet
export CONTAINER=qwen4-grpo-a3

npu-smi info
devices=()
for device in /dev/davinci{0..15} /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
    devices+=("--device=$device")
done
docker run -d --name "$CONTAINER" --privileged --network host --ipc host \
    "${devices[@]}" --ulimit memlock=-1:-1 --ulimit core=0:0 \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/Ascend/add-ons:/usr/local/Ascend/add-ons:ro \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -v "$MODEL_PATH:/inputs/model:ro" \
    -v "$TRAIN_FILE:/inputs/train.parquet:ro" \
    -v "$TEST_FILE:/inputs/test.parquet:ro" \
    -v "$WORK/src/VeOmni:/repos/VeOmni:ro" \
    -v "$WORK/src/verl:/repos/verl:ro" \
    -v "$WORK/src/vllm:/vllm-workspace/vllm:ro" \
    -v "$WORK/src/vllm-ascend:/vllm-workspace/vllm-ascend:ro" \
    -v "$WORK/runtime:/rl-state" -v "$WORK/logs:/work/logs" \
    -v "$RECIPE:/recipe:ro" \
    -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
    -w /rl-state "$IMAGE" sleep infinity

docker exec "$CONTAINER" npu-smi info
docker exec -e VEOMNI_CHECK_ONLY=1 "$CONTAINER" bash /recipe/examples/run_grpo.sh check01
```

Confirm that both backend checks report `VeOmniEngineWithLMHead` and that
the model, rollout and TextGR source checks pass. Use a fresh name for
each run. The check does not initialize all workers or update weights.

```bash
docker exec -d "$CONTAINER" bash /recipe/examples/run_grpo.sh grpo01
tail -n 50 -F "$WORK/logs/veomni-grpo01/console.log"
```

Ctrl+C closes the log viewer. First startup includes checkpoint loading,
kernel compilation, graph capture, weight transfer and initial validation.
Look for `VeOmni model ready`, `replay=R3` and `training/global_step:1`
to distinguish a completed training step from a successful preflight.

## 3. Inspect the run

| Setting | Value |
| --- | --- |
| Training | FSDP2 16, EP 16, PLE 16, Ulysses 1 |
| Rollout | Four replicas, each TP 2, DP 2, EP 4, PP 1, FULL_DECODE_ONLY |
| Input | First 10,000 training rows before filtering, no shuffle |
| Sampling | 16 prompts per batch and five responses per prompt, EOS enabled |
| Token limits | 1,024 input, 2,048 output, 3,072 total |
| Optimizer | AdamW, constant 1e-6 learning rate, CPU optimizer state, KL loss disabled |
| Evaluation | AIME 2025 before training and every 25 steps |
| Duration | 500 requested steps, periodic checkpointing and resume disabled |

Validation responses are written to `$WORK/logs/veomni-grpo01/aime2025/`.
Inspect the resolved configuration in `$WORK/runtime/run/grpo01/hydra/.hydra/config.yaml`
and the launcher's exit status in `$WORK/logs/veomni-grpo01/exit_code`.
After the run, audit the backend, step sequence, response masks and
per-step `training/rollout_logprobs_diff_mean` with the pinned verifier.

```bash
python3 "$WORK/src/VeOmni/experiments/qwen4_veomni_rl/verify_veomni.py" \
    "$WORK/logs/veomni-grpo01/console.log" --min-steps 500 \
    > "$WORK/logs/veomni-grpo01/audit.json"
```

The audit fails for a partial run or any step with a difference at or
above 0.01. Review reward and validation accuracy separately.
