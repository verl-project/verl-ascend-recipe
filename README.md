# verl-ascend-recipe

`verl--ascend-recipe` hosts ascend specified recipes based on [verl](https://github.com/verl-project/verl) contributed by the community.

## Project navigation

Browse the top-level directories by task, or jump to [Usage](#usage) for the setup commands.

### Platform and training guides

| Directory | What you can find here |
| --- | --- |
| [`verl_ascend_practice/`](./verl_ascend_practice/) | Start here for Qwen3 SFT and RL on A2/A3. Includes GSM8K examples, training scripts, and experiment reports. |
| [`Ascend_950/`](./Ascend_950/) | Set up Ascend 950, run Qwen performance examples, or train MiniMax H3 Image with DiffusionNFT and LoRA. |

### Model recipes

| Directory | What you can find here |
| --- | --- |
| [`DeepSeek-V4-Flash/`](./DeepSeek-V4-Flash/) | Installation guides, patches, and examples for DeepSeek-V4-Flash RL training. |
| [`GLM5/`](./GLM5/) | Multi-node GLM5 GRPO with Megatron and vLLM. The vLLM 0.18.0 and 0.23.0 setups have separate guides. |
| [`Kimi-K3/`](./Kimi-K3/) | Multimodal GRPO for Kimi K3 on A3 with FSDPTurbo and vLLM-Ascend. |
| [`Qwen3.8-Flash-Next/`](./Qwen3.8-Flash-Next/) | GRPO for Qwen3.8 Flash Next with VeOmni for training and vLLM for rollout. |
| [`r1_ascend/`](./r1_ascend/) | R1-Zero-style training of DeepSeek-V3-Base with GRPO and rule-based rewards on DeepScaleR. |

### Training algorithms and distillation

| Directory | What you can find here |
| --- | --- |
| [`dapo/`](./dapo/) | DAPO trainer, dataset preparation, and launch scripts for dense, MoE, and vision-language models. |
| [`dppo/`](./dppo/) | DPPO training for Qwen3-30B-A3B with Megatron. |
| [`grpo/`](./grpo/) | GRPO examples including LoRA, adapter merging, router replay, and model-specific launch scripts. |
| [`grpo_mindspeed_mm/`](./grpo_mindspeed_mm/) | Multimodal GRPO examples for Qwen3.5 with the MindSpeed-MM backend. |
| [`mopd/`](./mopd/) | Multi-teacher on-policy distillation for Qwen3-0.6B with FSDP. |
| [`opd/`](./opd/) | On-policy distillation for Qwen text and vision-language models with Megatron and vLLM-Ascend. |
| [`reinforce_plus_plus/`](./reinforce_plus_plus/) | REINFORCE++ launch script for Qwen3-8B with FSDP2 and an accompanying tuning report. |
| [`sft/`](./sft/) | Supervised fine-tuning of DeepSeek-Coder-6.7B-Instruct with FSDP. |
| [`true_on_policy/`](./true_on_policy/) | Patches and scripts for aligning training and rollout behavior in GRPO, GSPO, and DAPO. |

### Performance and reliability

| Directory | What you can find here |
| --- | --- |
| [`adaptive_spec/`](./adaptive_spec/) | Adjusts speculative decoding depth during rollout using batch size, context length, and token acceptance. |
| [`dapo_predictor/`](./dapo_predictor/) | Predicts response lengths and schedules longer DAPO rollout requests first. |
| [`fault_recover/`](./fault_recover/) | Resumes interrupted rollout requests using tokens saved before the failure. |
| [`flash_rl_ascend/`](./flash_rl_ascend/) | Flash-RL online quantization for INT8 rollout, with a Qwen3-30B example. |
| [`low_precision/`](./low_precision/) | MXFP8 GRPO training recipes for the FSDP Turbo and Megatron backends. |
| [`pd_disaggregation/`](./pd_disaggregation/) | Installation and patches for running prefill and decode separately with vLLM-Ascend. |
| [`rollout_elastic/`](./rollout_elastic/) | Retries failed rollout requests and weight transfers, and replaces failed rollout replicas. |
| [`small_for_large/`](./small_for_large/) | Tools and examples for pruning MoE models to test large-model training workflows at smaller scale. |

### Tool use and kernel generation

| Directory | What you can find here |
| --- | --- |
| [`drkernel/`](./drkernel/) | Trains models to generate Triton kernels with RL, using an NPU adaptation of KernelGYM for rewards. |
| [`retool/`](./retool/) | Trains models to use code execution tools through SFT and RL, with sandbox configurations. |
| [`triton_kernel_generation/`](./triton_kernel_generation/) | Data preparation and SFT scripts for training models to generate Triton kernels for Ascend NPUs. |
| [`uniagent/`](./uniagent/) | Agent training guides and sandbox setup, including a Claude Code example on SWE-Rebench. |

### Tests and repository tooling

| Directory | What you can find here |
| --- | --- |
| [`baseline/`](./baseline/) | A2/A3 nightly reference logs and a script for comparing NPU training metrics against them. |
| [`tests/`](./tests/) | Repository-level tests for the Ascend CI coverage scanner and the FSDP Turbo recipe. |
| [`.github/`](./.github/) | GitHub Actions workflows for pre-commit checks and unit tests. |
| [`.agent/`](./.agent/) | Shared skill and scripts for comparing Ascend NPU test coverage with CPU/GPU CI workflows. |
| [`.claude/`](./.claude/) | Claude Code entry point for the shared Ascend CI coverage scanner. |
| [`.codex/`](./.codex/) | Codex entry point for the shared Ascend CI coverage scanner. |

## Usage

`verl-recipe` can be used as a submodule of `verl`:

```bash
git clone https://github.com/verl-project/verl.git
git clone https://github.com/verl-project/verl-ascend-recipe.git
mkdir -p verl/verl_ascend_recipe && cp -r verl-ascend-recipe/* verl/verl_ascend_recipe
cd verl
```

## Required `verl` version per recipe

Every recipe directory ships a small **`REQUIRED_VERL.txt`** next to its `README.md` (same filename everywhere). That file is the canonical place for:

- upstream git URL (today [`verl-project/verl`](https://github.com/verl-project/verl), historically `volcengine/verl`),
- whether the recipe **tracks `main`** (`pip install -e .` from the same tree) or **pins** a git commit / release tag,
- a copy-pastable `pip install …` line when a pin exists.

Each recipe `README.md` links to its `REQUIRED_VERL.txt` in a short **Required `verl` version** section. The repository root [`README.md`](../README.md) also points here for discoverability.

### One-shot installer: [`install_verl.sh`](install_verl.sh)

`install_verl.sh` reads a recipe's `REQUIRED_VERL.txt` and installs the pinned core `verl` for you. It understands every `MODE=` value listed above and prints the command it will run before executing it (use `--show` for a dry-run).

```bash
# From the root of this repo (the directory containing install_verl.sh):

# List every recipe + its pinned `pip install` line
./install_verl.sh --list

# Dry-run: see exactly which pip command a recipe would execute
./install_verl.sh --recipe dapo --show

# Install the pinned verl core for a recipe via pip (default)
./install_verl.sh --recipe retool

# Recipes that expose multiple variants: pick one with --option
./install_verl.sh --recipe dapo   --option reproduction   # DAPO paper SHA
./install_verl.sh --recipe flowrl --option A              # FlowRL v0.4.0 tag
./install_verl.sh --recipe spin   --option baseline       # SPIN v0.3.0.post1
```

Flags: `--recipe NAME` (e.g. `gkd/megatron`, `specRL/histoSpec`) or `--file PATH/TO/REQUIRED_VERL.txt`, `--method pip|git` (default `pip`), `--dest DIR` (default `./verl`, only used with `--method git`), `--show` (dry-run), `--yes` (skip confirmation), `--list`, `--help`.

The script requires only `bash`, `git`, `awk`, and `pip`/`pip3` on `PATH`. It does **not** `source` or `eval` the `REQUIRED_VERL.txt` file — values are extracted with `awk` and the exact command to be executed is echoed before it runs.

| Recipe | `REQUIRED_VERL.txt` |
| --- | --- |
| [AdaptiveSpec usage and features](adaptive_spec/README.md) | [Required verl revision](adaptive_spec/REQUIRED_VERL.txt) |
| [Qwen3.8 Flash Next](Qwen3.8-Flash-Next/readme.md) | [`Qwen3.8-Flash-Next/REQUIRED_VERL.txt`](Qwen3.8-Flash-Next/REQUIRED_VERL.txt) |
| opd | [`opd/REQUIRED_VERL.txt`](opd/REQUIRED_VERL.txt) |
| dapo | [`recipe/dapo/REQUIRED_VERL.txt`](dapo/REQUIRED_VERL.txt) |
| [DAPO predictor + EWS](dapo_predictor/README.md) | [`recipe/dapo_predictor/REQUIRED_VERL.txt`](dapo_predictor/REQUIRED_VERL.txt) |
| dppo | [`recipe/dppo/REQUIRED_VERL.txt`](dppo/REQUIRED_VERL.txt) |
| [Qwen3-8B LoRA merge](verl_ascend_practice/reports/lora_rl_merge/README.md) | [grpo/lora_rl_merge/REQUIRED_VERL.txt](grpo/lora_rl_merge/REQUIRED_VERL.txt) |
| deepeyes | [`recipe/deepeyes/REQUIRED_VERL.txt`](deepeyes/REQUIRED_VERL.txt) |
| flash_rl_ascend | [`recipe/flash_rl_ascend/REQUIRED_VERL.txt`](flash_rl_ascend/REQUIRED_VERL.txt) |
| grpo/lora | [`grpo/lora/REQUIRED_VERL.txt`](grpo/lora/REQUIRED_VERL.txt) |
| r1_ascend | [`recipe/r1_ascend/REQUIRED_VERL.txt`](r1_ascend/REQUIRED_VERL.txt) |
| grpo/router_replay | [`grpo/router_replay/REQUIRED_VERL.txt`](grpo/router_replay/REQUIRED_VERL.txt) |
| mopd | [`mopd/REQUIRED_VERL.txt`](mopd/REQUIRED_VERL.txt) — [Qwen3 multi-teacher FSDP recipe](verl_ascend_practice/reports/mopd/README.md) |
| retool | [`recipe/retool/REQUIRED_VERL.txt`](retool/REQUIRED_VERL.txt) |
| [MiniMax H3 Image DiffusionNFT LoRA on Ascend 950](Ascend_950/minimax_h3_image/README.md) | [`Ascend_950/minimax_h3_image/REQUIRED_VERL.txt`](Ascend_950/minimax_h3_image/REQUIRED_VERL.txt) |

## Contribution

### Version Specification

Add or update **`REQUIRED_VERL.txt`** whenever a recipe gains a new tested pin or intentionally moves forward on `main`. Examples of valid `pip` forms:

```
# release version
verl==0.6.0

# dev version
verl@git+https://github.com/verl-project/verl.git@313dfdb2199124a37189e32e6d4a6c654379f2d4
```

### Code Linting and Formatting

To maximize flexiblility but minimize meaningless changes, we apply `pre-commit` but only force code linting and formatting with `ruff`. Use it as follows:

```bash
pip install pre-commit
pre-commit install
# for staged changes
pre-commit run
# for all files in the repo
pre-commit run --all-files
```
