# Environment and preparation

## Recorded runtime

The archived Run144 environment was Linux ARM64, four nodes with 16 logical NPUs per node and 64 GiB HBM per logical NPU. Version metadata alone does not reproduce patched source or compiled extensions.

| Component | Recorded version |
| --- | --- |
| Python | 3.12.16 |
| CANN / ATB | 9.2.1 / 9.2.1 |
| Driver | 26.2.rc1 |
| Torch / torch_npu | 2.10.0+cpu / 2.10.0.post7; torch_npu provided the NPU backend |
| vLLM / vLLM-Ascend metadata | 0.30.0+empty / 0.30.0; use the source pins in PATCH_MANIFEST.json |
| MindSpeed / MindSpeed-Bridge | 0.18.0 / 0.5.0 |
| Megatron Core / Bridge | 0.18.0+ba7b5ebce / 0.5.0+fcbb60311 |
| TransformerEngine | 2.17.1 metadata; NPU source pin is recorded separately |
| Transformers / Ray / TensorDict | 5.10.0 / 2.48.0 / 0.10.0 |
| Triton Ascend / Triton | 3.6.0.post2 / 3.6.0 |
| flash-linear-attention | 0.5.2 |

Run09's import preflight recorded the same Python, Torch, torch_npu, Transformers, Ray, and TensorDict versions. Its deployed source hashes differ from the later Run144 cumulative patch set. The Run09 source tree is not reconstructed by applying Run144 patches.

## Source and CANN setup

Use isolated checkouts at the bases in [PATCH_MANIFEST.json](../PATCH_MANIFEST.json). Follow [PATCHES.md](PATCHES.md) to apply each patch to its owning component. Install each component with its compatible build dependencies; this recipe does not supply a rebuilt container image or binary wheels.

On every node, source the installed CANN version before starting Python or Ray. For the recorded installation:

```bash
source /usr/local/Ascend/cann-9.2.1/set_env.sh
```

Select Python 3.12.16 in your environment, make the matching ATB and driver libraries discoverable, and install the patched sources consistently on all four nodes. Check imports in the actual worker environment. Avoid inheriting a PYTHONPATH pointing at an older experiment.

The optional TND path also needs a separately built `ops-transformer` vendor matched to ARM64/A3/CANN 9.2.1. Its baseline mirror is `https://github.com/hicann/ops-transformer` at the commit recorded in the manifest. The source tar SHA256 was `7ffc8c7ae69b75f27718d0ee270e9aa31860ed7bc01d6035f8f7a13cd6b84df5`. Apply `ops-transformer.patch` in that source tree, never in the CANN installation. The binary vendor is not bundled. Build portability and post-update TND Graph acceptance remain incomplete.

## Model and processor

Prepare BF16 DeepSeek V4 Flash Vision weights with 43 layers and 256 routed experts. The archived model config SHA256 was `9a98385328af57c01f35056d59745e3b37f68b6c939dcf8fc8ec28e409e1ddcd`; this identifies the config, not the complete checkpoint. Weights and a public checkpoint download location are not supplied here.

`patch/processor.patch` restores `encoding_dsv4.py`, `image_processor.py`, and `processing_deepseek_v4.py` into an empty staging directory. Combine these with the checkpoint's compatible tokenizer and processor configuration. Processor source alone is not a complete `AutoProcessor` directory. The current-verl adaptation uses standard `AutoProcessor` loading and requires a compatible `collapse_media_blocks` hook.

## CountBenchQA data and reward

The data script expects an existing parquet file in verl format: `prompt`, `images`, `reward_model`, and `extra_info`. The JSON-string columns are decoded when needed. Missing counts can only be restored using reference rows with `question`, `number`, and `image.bytes`, matched by exact question and decoded RGB pixels. An unmatched or conflicting label is an error.

```bash
python ../verl-ascend-recipe/DeepSeek-V4-Flash-Vision/data/prepare_countbenchqa.py \
    /datasets/countbenchqa/source-train.parquet \
    /datasets/countbenchqa/reference.parquet \
    /datasets/countbenchqa/train.parquet
python ../verl-ascend-recipe/DeepSeek-V4-Flash-Vision/data/prepare_countbenchqa.py \
    /datasets/countbenchqa/source-val.parquet \
    /datasets/countbenchqa/reference.parquet \
    /datasets/countbenchqa/val.parquet
cp ../verl-ascend-recipe/DeepSeek-V4-Flash-Vision/data/countbenchqa_reward.py /datasets/countbenchqa/reward.py
```

These tools were recovered from the shared project source. Their exact identity with the reward and preprocessing files used by Run09 has not been established. Newly prepared data must not be described as the exact Run09 dataset. The recipe does not redistribute data or manufacture absent ground-truth labels.

## Launch prerequisites

Start Ray yourself on an allocated, dedicated four-node cluster after preparing the environment. The example connects with `ray_init.address=auto`; it does not start, stop, or clean up a cluster. Configure HCCL/Gloo interfaces for your network before launch. The example reuses Run09 batch settings but selects V1 for both Eager and Graph to match the bundled consistency hooks. Select `ROLLOUT_ENFORCE_EAGER=True` or `False` before creating the engine.

Set `DSV4_PERF_DIR` to a fresh writable absolute directory, for example `/logs/deepseek-v4-vision/my-run`. `/logs` is a placeholder mount to replace for your deployment. The launcher defaults to a timestamp/PID subdirectory there, creates the directory, and explicitly forwards its resolved path in the Ray runtime environment. The timer creates missing parent directories on workers. This matters when worker filesystems are separate: the same path must be writable on every node, or use a shared writable mount to collect logs together.

Apply the required runtime-compatibility follow-up after the historical verl patch. Eager keeps the numerical controls and warmup/weight-sync evidence; Graph additionally requires capture objects and unchanged captured parameter layouts. These modes are selected at startup, not switched within a live engine.

The native V1 Graph path's four-node / four-step RL evidence is recorded in [VALIDATION.md](VALIDATION.md#run120-evidence-files). Match its source, dependency, and workload scope when using that evidence. TND acceptance remains separate.
