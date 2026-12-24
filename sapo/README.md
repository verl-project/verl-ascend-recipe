# Recipe: Smooth Advantage PO (SAPO) on Ascend NPU

## Required `verl` version

See [`REQUIRED_VERL.txt`](../verl_ascend_practice/reports/sapo/REQUIRED_VERL.txt) for the upstream repository and install mode. The SAPO recipes track verl `main` (`pip install -e .` from a verl checkout). The Megatron-LM / MindSpeed extra dependencies listed there apply only to the Megatron script in the practice report; the scripts in this directory use FSDP2 and vLLM-Ascend, so only verl's Ascend FSDP2 + vLLM-Ascend stack is needed.

These scripts require a `verl` revision that provides the SAPO policy loss (`actor_rollout_ref.actor.policy_loss.loss_mode=sapo` with `tau_pos` / `tau_neg`).

📝 **Paper@arXiv**: [SAPO: Smooth Advantage PO](https://arxiv.org/abs/2511.20347)  
📖 **Practice report**: [`verl_ascend_practice/reports/sapo/README.md`](../verl_ascend_practice/reports/sapo/README.md)

> SAPO replaces ratio clipping with a smooth tau-parameterized surrogate. Through asymmetric gating (`tau_pos` / `tau_neg`), it applies different degrees of regularization to positive and negative advantages, mitigating entropy collapse and improving training stability in long-CoT RL scenarios.

## Overview

This directory contains FSDP2 + vLLM-Ascend training scripts for RLVR (reinforcement learning with verifiable rewards) on GSM8K + MATH using SAPO. All scripts default to a single Ascend 910C node with 16 NPUs:

- Rollout: vLLM-Ascend (`VLLM_USE_V1=1`) with `rollout.n` samples per prompt.
- Advantage estimation: GRPO (`algorithm.adv_estimator=grpo`), no critic.
- Policy loss: SAPO (`actor_rollout_ref.actor.policy_loss.loss_mode=sapo`), `tau_pos=1.0`, `tau_neg=1.05`.
- KL control: fixed KL penalty in reward (`algorithm.use_kl_in_reward=True`, `kl_ctrl.type=fixed`, `kl_coef=0.001`), with `actor.use_kl_loss=False`.
- Actor / reference: FSDP2 full shard (`FSDP_SIZE=16`, DP=16, Ulysses SP=1).
- Reward: rule-based RLVR reward via `compute_score` in `${REWARD_FILE}` (defaults to `${SCRIPT_DIR}/rlvr_reward.py`).
- Logging: console logger only, with a `nohup` background launch writing to `${TRAIN_DIR}/logs/train.log`.

## Scripts

| Script | Model | Architecture | FSDP2 / rollout topology | Offload | Batch / rollout defaults |
| --- | --- | --- | --- | --- | --- |
| [`run_sapo_qwen3_4b_fsdp2_npu.sh`](run_sapo_qwen3_4b_fsdp2_npu.sh) | `Qwen/Qwen3-4B-Instruct-2507` | Dense GQA, 36 layers, 262K context, non-thinking | `FSDP_SIZE=16`, `GEN_TP=2` (8 rollout replicas) | `ALL_OFFLOAD=False` | `train_batch_size=128`, `ppo_mini_batch_size=32`, `rollout.n=8`, token budget 16384 |
| [`run_sapo_qwen3_5_27b_fsdp2_npu.sh`](run_sapo_qwen3_5_27b_fsdp2_npu.sh) | `Qwen/Qwen3.5-27B` | Dense 27B hybrid attention: 16 × (3 GDN + 1 Gated Attention), 262K context | `FSDP_SIZE=16`, `GEN_TP=4` (4 rollout replicas) | `ALL_OFFLOAD=True` | `train_batch_size=64`, `ppo_mini_batch_size=16`, `rollout.n=5`, token budget 8192 |
| [`run_sapo_qwen3_8_27b_fsdp2_npu.sh`](run_sapo_qwen3_8_27b_fsdp2_npu.sh) | `Qwen/Qwen3.8-27B` | Dense 27B hybrid attention: 16 × (3 GDN + 1 Gated Attention), thinking-capable with `reasoning_effort` control | `FSDP_SIZE=16`, `GEN_TP=4` (4 rollout replicas) | `ALL_OFFLOAD=True` | `train_batch_size=64`, `ppo_mini_batch_size=16`, `rollout.n=5`, token budget 8192 |
| [`run_sapo_qwen4_35b_a3b_fsdp2_npu.sh`](run_sapo_qwen4_35b_a3b_fsdp2_npu.sh) | `Qwen/Qwen4-35B-A3B` | MoE (~35B total / ~3B active, 256 routed experts with 8 routed + 1 shared, 40 layers = 30 GDN + 10 sparse attention, ~20.5B PLE params, 1M context) | `FSDP_SIZE=16`, `GEN_TP=8` (2 rollout replicas) | `ALL_OFFLOAD=True` | `train_batch_size=64`, `ppo_mini_batch_size=16`, `rollout.n=5`, token budget 8192 |

All four scripts use `NNODES=1` and `NGPUS_PER_NODE=16` by default, `MAX_PROMPT_LENGTH=1024`, `MAX_RESPONSE_LENGTH=2048`, `VLLM_MAX_MODEL_LEN=4096`, `ROLLOUT_MAX_NUM_BATCHED_TOKENS=8192`, `TOTAL_EPOCHS=20`, `SAVE_FREQ=5`, and `TEST_FREQ=5`.

## Quickstart

### 1. Environment

These scripts run on Ascend NPU only. Each script checks `import torch_npu` at startup and exits if it is unavailable.

Set up the Ascend environment following the [verl Ascend installation guide](https://github.com/verl-project/verl/blob/main/docs/ascend_tutorial/zh/get_start/install_guidance.rst), including CANN, PyTorch / torch-npu, vLLM, and vLLM-Ascend. Load the CANN environment before launching, for example:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

Install the required `verl` revision from the [`REQUIRED_VERL.txt`](../verl_ascend_practice/reports/sapo/REQUIRED_VERL.txt) (`main`, editable install) and make sure it is importable in the Python environment used to launch training. The scripts invoke `python3 -m verl.trainer.main_ppo`.

> [!NOTE]
> The Qwen4 script requires installed `transformers`, `vLLM`, and `vllm-ascend` versions that support the Qwen4 architecture (`qwen4_moe`).

The scripts export the needed NPU/vLLM runtime variables themselves, including `HCCL_EXEC_TIMEOUT=3600`, `HCCL_CONNECT_TIMEOUT=5400`, `TASK_QUEUE_ENABLE=1`, `VLLM_USE_V1=1`, `VLLM_ASCEND_ENABLE_NZ=0`, `PYTORCH_NPU_ALLOC_CONF=garbage_collection_threshold:0.8`, and `TOKENIZERS_PARALLELISM=false`.

### 2. Prepare model weights

Download the checkpoint matching the script to a local directory and pass it via `MODEL_PATH`:

```bash
hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir /path/to/Qwen3-4B-Instruct-2507
hf download Qwen/Qwen3.5-27B           --local-dir /path/to/Qwen3.5-27B
hf download Qwen/Qwen3.8-27B           --local-dir /path/to/Qwen3.8-27B
hf download Qwen/Qwen4-35B-A3B         --local-dir /path/to/Qwen4-35B-A3B
```

### 3. Prepare datasets

The scripts read GSM8K + MATH parquet files from these default paths (all overridable via environment variables):

```text
$HOME/data/gsm8k/train.parquet
$HOME/data/gsm8k/test.parquet
$HOME/data/math/train.parquet
$HOME/data/math/test.parquet
```

Prepare them with verl's preprocessing scripts (from a verl checkout):

```bash
python examples/data_preprocess/gsm8k.py --local_save_dir "$HOME/data/gsm8k"
python examples/data_preprocess/math_dataset.py --local_save_dir "$HOME/data/math"
```

Override `GSM8K_TRAIN_FILE`, `GSM8K_TEST_FILE`, `MATH_TRAIN_FILE`, and `MATH_TEST_FILE` if your files live elsewhere.

### 4. Provide the reward function

The scripts register a custom rule-based reward function named `compute_score`, with path defaulting to `${SCRIPT_DIR}/rlvr_reward.py` and overridable through `REWARD_FILE`:

```bash
# Both the reward.* and legacy custom_reward_function.* keys are configured
REWARD_FILE=/path/to/rlvr_reward.py
```

The function signature expected by verl is:

```python
def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    ...
```

> [!WARNING]
> `rlvr_reward.py` is **not included** in this `sapo/` directory at present, so the scripts will fail to find the reward function unless you provide it or point `REWARD_FILE` to an existing implementation covering GSM8K and MATH.

### 5. Launch training

Run from a directory where the required `verl` is importable (for example the `verl` source root). Any extra arguments are forwarded to Hydra:

```bash
MODEL_PATH=/path/to/Qwen3-4B-Instruct-2507 \
TRAIN_DIR=/workspace/train/qwen3_4b_sapo \
REWARD_FILE=/path/to/rlvr_reward.py \
bash /path/to/verl-ascend-recipe/sapo/run_sapo_qwen3_4b_fsdp2_npu.sh
```

The script launches `python3 -m verl.trainer.main_ppo` with `nohup` in the background and writes logs to `${TRAIN_DIR}/logs/train.log`. Checkpoints and rollout data are saved under `${TRAIN_DIR}/ckpts` and `${TRAIN_DIR}/rollouts` by default. For the larger models:

```bash
MODEL_PATH=/path/to/Qwen3.5-27B \
TRAIN_DIR=/workspace/train/qwen3_5_27b_sapo \
REWARD_FILE=/path/to/rlvr_reward.py \
bash /path/to/verl-ascend-recipe/sapo/run_sapo_qwen3_5_27b_fsdp2_npu.sh
```

Use `run_sapo_qwen3_8_27b_fsdp2_npu.sh` and `run_sapo_qwen4_35b_a3b_fsdp2_npu.sh` the same way.

## Configuration

### SAPO policy loss

The scripts emit the following settings:

```yaml
algorithm:
  adv_estimator: grpo
  use_kl_in_reward: true
  kl_ctrl:
    type: fixed
    kl_coef: 0.001

actor_rollout_ref:
  actor:
    policy_loss:
      loss_mode: sapo
    tau_pos: 1.0                 # TAU_POS
    tau_neg: 1.05                # TAU_NEG
    use_kl_loss: false
    optim:
      lr: 1.0e-6                 # ACTOR_LR
    entropy_coeff: 0             # ENTROPY_COEFF
```

- `tau_pos` / `tau_neg` control asymmetric gating for positive and negative advantages; defaults are `1.0` and `1.05` in all scripts.
- `algorithm.adv_estimator=grpo` computes group-normalized advantages without a critic.
- The scripts use a fixed KL penalty in the reward against the reference policy (`KL_COEF=0.001`), while `actor.use_kl_loss=False`. The `KL_COEF` environment variable overrides the coefficient.

### Data and rollout

Common settings across all scripts:

```yaml
data:
  train_files: [gsm8k_train, math_train]
  val_files: [gsm8k_test, math_test]
  max_prompt_length: 1024
  max_response_length: 2048
  filter_overlong_prompts: true
  truncation: error

actor_rollout_ref:
  model:
    trust_remote_code: true
    enable_gradient_checkpointing: true
    use_remove_padding: true        # USE_REMOVE_PADDING; see GDN note below
  rollout:
    name: vllm
    enable_chunked_prefill: true
    max_num_batched_tokens: 8192
    enable_prefix_caching: false
    enforce_eager: false
    free_cache_engine: true
    max_model_len: 4096             # VLLM_MAX_MODEL_LEN
    gpu_memory_utilization: 0.6     # 0.55 for Qwen4-35B-A3B
```

- `train_batch_size` is 128 for Qwen3-4B and 64 for the 27B / 35B scripts; `ppo_mini_batch_size` is 32 for 4B and 16 for the others.
- `rollout.n` (GRPO group size) is 8 for Qwen3-4B and 5 for the 27B / 35B scripts.
- `use_dynamic_bsz` defaults to `USE_DYNAMIC_BSZ=True`; token budgets are `PPO_MAX_TOKEN_LEN_PER_GPU=16384` (4B) or `8192` (27B / 35B).
- Actor / reference use `use_torch_compile=False`, `entropy_from_logits_with_chunking=True`, `fsdp_config.reshard_after_forward=True`, `entropy_checkpointing=True`, and `checkpoint.strict=False`.
- The 4B script leaves `trust_remote_code=True` and uses packed sequences (`use_remove_padding=True`) with dynamic batching.
- The 27B / 35B scripts disable MTP (`model.mtp.enable=False`), set explicit per-NPU micro-batch sizes (`PPO_MICRO_BATCH_SIZE_PER_GPU=1`, `REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=1`, `ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=1`), and default thinking off (`ENABLE_THINKING=False` for Qwen3.5/Qwen3.8, `REASONING_EFFORT=off` for Qwen4).

### Parallelism and offload

All scripts use FSDP2 full shard across all 16 NPUs (`FSDP_SIZE=16`, DP=16) and Ulysses sequence parallelism `SP=1`. vLLM rollout tensor parallelism is `GEN_TP`, giving `16 / GEN_TP` rollout replicas: 8 for `GEN_TP=2`, 4 for `GEN_TP=4`, and 2 for `GEN_TP=8`. Weight updates use `UPDATE_WEIGHTS_BUCKET_MEGABYTES=4096` (4B) or `6144` (27B / 35B).

| Model | `GEN_TP` | `ALL_OFFLOAD` | Weight bucket (MiB) | Rollout mem util |
| --- | ---: | --- | ---: | ---: |
| Qwen3-4B-Instruct-2507 | 2 | `False` | 4096 | 0.6 |
| Qwen3.5-27B | 4 | `True` | 6144 | 0.6 |
| Qwen3.8-27B | 4 | `True` | 6144 | 0.6 |
| Qwen4-35B-A3B | 8 | `True` | 6144 | 0.55 |

`ALL_OFFLOAD=True` enables FSDP2 `param_offload`, `optimizer_offload`, and `offload_policy` for actor and reference. The 4B script keeps everything on NPU because the model fits in HBM.

### Hybrid-attention (GDN) models on Ascend NPU

Qwen3.5-27B, Qwen3.8-27B, and Qwen4-35B-A3B use Gated Delta Net (GDN) linear attention. Per the script headers, the packed-sequence (THD) path is not available on NPU for these models, so the intended configuration is:

- `actor_rollout_ref.model.use_remove_padding=False` (forces `bshd` compute format),
- `actor_rollout_ref.actor.use_dynamic_bsz=False` (required for `bshd` mode),
- explicit per-NPU micro-batch sizes,
- Ulysses SP remains 1 (FSDP2 requires `use_remove_padding=True` for SP > 1),
- MTP head/drafter disabled for training.

> [!WARNING]
> The three GDN scripts currently default `USE_REMOVE_PADDING=True` and `USE_DYNAMIC_BSZ=True` (the same defaults as the dense Qwen3-4B script), which conflicts with the `False` values documented in their own headers. If your Ascend environment does not support packed-sequence/THD execution for GDN models, launch them with `USE_REMOVE_PADDING=False USE_DYNAMIC_BSZ=False` exported.

Thinking / reasoning mode defaults to off so the model produces final answers within the 2048-token response budget. To run long-CoT RL on Qwen3.5/Qwen3.8, set `ENABLE_THINKING=True` and increase `MAX_RESPONSE_LENGTH` (and `VLLM_MAX_MODEL_LEN`); for Qwen4, set `REASONING_EFFORT=low/high/xhigh` and increase the lengths accordingly.

### Checkpointing, logging, and training control

```yaml
trainer:
  logger: ["console"]
  project_name: verl_rlvr_gsm8k_math
  experiment_name: qwen3_4b_vllm_sapo_fsdp2_<timestamp>
  n_gpus_per_node: 16
  nnodes: 1
  val_before_train: false
  save_freq: 5
  test_freq: 5
  total_epochs: 20
  default_local_dir: ${CKPTS_DIR}
  rollout_data_dir: ${ROLLOUTS_DIR}
  device: npu
```

`TRAIN_DIR` defaults to `/workspace/train/<model_tag>_sapo_fsdp2_rlvr_gsm8k_<timestamp>`; override it if `/workspace/train` is not writable. `LOG_DIR`, `CKPTS_DIR`, and `ROLLOUTS_DIR` can also be set independently. `trainer.balance_batch=True` and `actor_rollout_ref.nccl_timeout=10800` are set in all scripts.

### Environment variables reference

All defaults are defined in the `# ---- user-adjustable ----` block of each script:

| Variable | Purpose | Default |
| --- | --- | --- |
| `MODEL_PATH` | Local model checkpoint path | `Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen3.5-27B`, `Qwen/Qwen3.8-27B`, or `Qwen/Qwen4-35B-A3B` |
| `TRAIN_DIR` | Root for logs / checkpoints / rollouts | `/workspace/train/<model_tag>_..._<timestamp>` |
| `LOG_DIR`, `CKPTS_DIR`, `ROLLOUTS_DIR` | Log / checkpoint / rollout output dirs | subdirs of `TRAIN_DIR` |
| `GSM8K_TRAIN_FILE`, `GSM8K_TEST_FILE`, `MATH_TRAIN_FILE`, `MATH_TEST_FILE` | Dataset parquet paths | `$HOME/data/{gsm8k,math}/{train,test}.parquet` |
| `REWARD_FILE` | Custom reward Python file | `${SCRIPT_DIR}/rlvr_reward.py` |
| `NNODES`, `NGPUS_PER_NODE` | Ascend node topology | `1`, `16` |
| `FSDP_SIZE`, `GEN_TP`, `SP` | FSDP2 size, vLLM TP size, Ulysses SP | `16`, `2/4/4/8`, `1` |
| `ALL_OFFLOAD` | Offload actor/ref params, optimizer, policy | `False` for 4B, `True` for 27B / 35B |
| `UPDATE_WEIGHTS_BUCKET_MEGABYTES` | Rollout weight update bucket size | `4096` for 4B, `6144` for 27B / 35B |
| `TAU_POS`, `TAU_NEG` | SAPO asymmetric gating parameters | `1.0`, `1.05` |
| `ACTOR_LR`, `ENTROPY_COEFF` | Actor learning rate and entropy coefficient | `1e-6`, `0` |
| `KL_COEF` | Fixed KL coefficient in reward | `0.001` |
| `TRAIN_BATCH_SIZE`, `PPO_MINI_BATCH_SIZE` | Batch / mini-batch prompt count | `128 / 32` for 4B, `64 / 16` for 27B / 35B |
| `PPO_MICRO_BATCH_SIZE_PER_GPU`, `REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU`, `ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU` | Per-NPU micro-batch sizes (set explicitly for GDN scripts) | `1` |
| `MAX_PROMPT_LENGTH`, `MAX_RESPONSE_LENGTH` | Prompt / response length limits | `1024`, `2048` |
| `PPO_MAX_TOKEN_LEN_PER_GPU` | Dynamic-batch token budget per NPU | `16384` for 4B, `8192` for 27B / 35B |
| `ROLLOUT_N` | Responses per prompt (GRPO group size) | `8` for 4B, `5` for 27B / 35B |
| `ROLLOUT_GPU_MEM_UTIL` | vLLM memory utilization | `0.6`, or `0.55` for Qwen4 |
| `VLLM_MAX_MODEL_LEN`, `ROLLOUT_MAX_NUM_BATCHED_TOKENS` | vLLM max model length / batched tokens | `4096`, `8192` |
| `ENABLE_THINKING` | Qwen3.5 / Qwen3.8 thinking mode | `False` |
| `REASONING_EFFORT` | Qwen4 reasoning effort (`off/low/high/xhigh`) | `off` |
| `TOTAL_EPOCHS`, `SAVE_FREQ`, `TEST_FREQ` | Training epochs / checkpoint / validation frequency | `20`, `5`, `5` |
| `PROJECT_NAME`, `EXPERIMENT_NAME` | Logger metadata | `verl_rlvr_gsm8k_math`, model-specific timestamped name |
| `USE_DYNAMIC_BSZ`, `USE_REMOVE_PADDING` | Dynamic batching / packed sequences | `True` in all scripts (see GDN warning) |

## FAQ

### Why does the script fail to find the reward function?

The scripts default to `${SCRIPT_DIR}/rlvr_reward.py` implementing `compute_score`, but that file is not currently shipped in this directory. Provide a GSM8K/MATH rule reward file and set `REWARD_FILE` (or place it next to the script).

### Why does the script exit immediately with "torch_npu not available"?

The launcher requires Ascend NPU software (`torch_npu`). Run it inside a properly configured Ascend environment with CANN, torch-npu, vLLM, and vLLM-Ascend installed.

### Why do the Qwen3.5 / Qwen3.8 / Qwen4 scripts mention `use_remove_padding=False`?

These models use GDN linear attention, whose packed-sequence (THD) path is unavailable on Ascend NPU in the tested setup. The headers require `use_remove_padding=False` and `use_dynamic_bsz=False` to force `bshd` compute format, plus explicit micro-batch sizes and `SP=1`. Note that the current script env defaults are still `True`; override them on the command line if needed.

### Do these scripts need Megatron-LM or MindSpeed?

No. The scripts in `sapo/` use FSDP2 (`actor.strategy=fsdp2`, `ref.strategy=fsdp2`) and vLLM-Ascend rollout. Megatron-LM / MindSpeed / Megatron-Bridge are only needed for the separate Megatron practice script in [`verl_ascend_practice/reports/sapo/`](../verl_ascend_practice/reports/sapo/).

### How do I use longer responses or thinking mode?

Increase `MAX_RESPONSE_LENGTH` and `VLLM_MAX_MODEL_LEN`, adjust `PPO_MAX_TOKEN_LEN_PER_GPU` / `ROLLOUT_MAX_NUM_BATCHED_TOKENS` to fit batch sizes, and enable thinking (`ENABLE_THINKING=True` for Qwen3.5/Qwen3.8 or `REASONING_EFFORT=low/high/xhigh` for Qwen4). The default 2048-token response budget assumes thinking is disabled.
