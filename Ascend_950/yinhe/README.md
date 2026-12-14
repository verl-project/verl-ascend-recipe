# Qwen3-30B-A3B GRPO on Ascend 950

Run GSM8K training on one node with eight free NPUs. The launcher uses Megatron with TP 2, PP 2 and EP 4 for training, and vLLM with TP 2 for rollout.

## Requirements

Use an environment with CANN, torch-npu, Megatron, MindSpeed and verl installed. Initialize CANN and ATB in your shell or provide their setup scripts through `CANN_ENV` and `ATB_ENV`. Set `VERL_REPO` to select a source checkout and `PYTHON_BIN` to select a Python interpreter.

The launcher exports `VLLM_ASCEND_QWEN3_DEVICE_TILING=true` and selects `FULL_DECODE_ONLY` graph capture. This requires a vLLM 0.30.x stack with the Qwen3 MoE device tiling patch in verl or vLLM-Ascend, and the CANN operators `cann_ops_transformer.ops.flash_attn` and `flash_attn_metadata`. The flag alone cannot enable device tiling on an unpatched stack.

## Run

From this directory, set `MODEL_PATH` to a local Hugging Face checkpoint and `DATA_DIR` to a directory containing verl-formatted `train.parquet` and `test.parquet`. You can also set `TRAIN_FILE` and `TEST_FILE` separately.

```bash
export MODEL_PATH=/path/to/model
export DATA_DIR=/path/to/gsm8k
bash run-qwen3-30b-a3b-gsm8k.sh --dry-run
bash run-qwen3-30b-a3b-gsm8k.sh
```

The dry run resolves the Hydra configuration without starting training. The default run uses 200 steps, 32 prompts per batch and 8 responses per prompt. Logs, checkpoints and rollouts go under a timestamped directory in `./runs` unless you set `RUN_DIR`.

For a single training step with shorter responses and no checkpoint or evaluation, run:

```bash
TOTAL_TRAINING_STEPS=1 MAX_RESPONSE_LENGTH=256 SAVE_FREQ=-1 TEST_FREQ=-1 bash run-qwen3-30b-a3b-gsm8k.sh
```
