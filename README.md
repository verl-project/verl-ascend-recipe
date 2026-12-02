# verl-ascend-recipe

`verl-ascend-recipe` hosts Ascend-specific recipes based on [verl](https://github.com/verl-project/verl) contributed by the community.

## Usage

To use these recipes with `verl`, clone both repositories and copy the Ascend recipes into the `verl` checkout:

```bash
git clone https://github.com/verl-project/verl.git
git clone https://github.com/verl-project/verl-ascend-recipe.git
mkdir -p verl/verl_ascend_recipe && cp -r verl-ascend-recipe/* verl/verl_ascend_recipe
cd verl
```

## Required `verl` version per recipe

The recipes listed below provide a **`REQUIRED_VERL.txt`** file describing:

- upstream git URL (today [`verl-project/verl`](https://github.com/verl-project/verl), historically `volcengine/verl`),
- whether the recipe tracks `main` or pins a Git commit or release tag,
- a copy-pastable `pip install …` line when a pin exists.

### One-shot installer: [`install_verl.sh`](install_verl.sh)

`install_verl.sh` reads a recipe's `REQUIRED_VERL.txt` to select an installation command. Use `--show` to print the command without installing anything.

```bash
# From the root of this repo (the directory containing install_verl.sh):

# List recipes that have a REQUIRED_VERL.txt file
bash ./install_verl.sh --list

# Dry-run: see exactly which pip command a recipe would execute
bash ./install_verl.sh --recipe dapo --show

# Install the pinned verl core for a recipe via pip (default)
bash ./install_verl.sh --recipe retool

# Preview the DAPO paper reproduction version
bash ./install_verl.sh --recipe dapo --option reproduction --show

# Preview installation for a nested recipe
bash ./install_verl.sh --recipe grpo/lora --show
```

Flags: `--recipe NAME` (e.g. `dapo`, `grpo/lora`) or `--file PATH/TO/REQUIRED_VERL.txt`, `--method pip|git` (default `pip`), `--dest DIR` (default `./verl`, only used with `--method git`), `--show` (dry-run), `--yes` (skip confirmation), `--list`, `--help`.

With `--method git`, the installer checks out the recorded revision in a `verl` clone and attempts to initialize that checkout's `recipe` submodule.

The script uses `bash`, `git`, `awk`, and `pip`/`pip3` on `PATH`. It does **not** `source` or `eval` the `REQUIRED_VERL.txt` file — values are extracted with `awk` and the exact command to be executed is echoed before it runs.

| Recipe | `REQUIRED_VERL.txt` |
| --- | --- |
| [AdaptiveSpec usage and features](adaptive_spec/README.md) | [`adaptive_spec/REQUIRED_VERL.txt`](adaptive_spec/REQUIRED_VERL.txt) |
| [Qwen3.8 Flash Next](Qwen3.8-Flash-Next/readme.md) | [`Qwen3.8-Flash-Next/REQUIRED_VERL.txt`](Qwen3.8-Flash-Next/REQUIRED_VERL.txt) |
| opd | [`opd/REQUIRED_VERL.txt`](opd/REQUIRED_VERL.txt) |
| dapo | [`dapo/REQUIRED_VERL.txt`](dapo/REQUIRED_VERL.txt) |
| [DAPO predictor + EWS](dapo_predictor/README.md) | [`dapo_predictor/REQUIRED_VERL.txt`](dapo_predictor/REQUIRED_VERL.txt) |
| dppo | [`dppo/REQUIRED_VERL.txt`](dppo/REQUIRED_VERL.txt) |
| [Qwen3-8B LoRA merge](verl_ascend_practice/reports/lora_rl_merge/README.md) | [`grpo/lora_rl_merge/REQUIRED_VERL.txt`](grpo/lora_rl_merge/REQUIRED_VERL.txt) |
| flash_rl_ascend | [`flash_rl_ascend/REQUIRED_VERL.txt`](flash_rl_ascend/REQUIRED_VERL.txt) |
| grpo/lora | [`grpo/lora/REQUIRED_VERL.txt`](grpo/lora/REQUIRED_VERL.txt) |
| r1_ascend | [`r1_ascend/REQUIRED_VERL.txt`](r1_ascend/REQUIRED_VERL.txt) |
| grpo/router_replay | [`grpo/router_replay/REQUIRED_VERL.txt`](grpo/router_replay/REQUIRED_VERL.txt) |
| mopd | [`mopd/REQUIRED_VERL.txt`](mopd/REQUIRED_VERL.txt) — [Qwen3 multi-teacher FSDP recipe](verl_ascend_practice/reports/mopd/README.md) |
| retool | [`retool/REQUIRED_VERL.txt`](retool/REQUIRED_VERL.txt) |
| [MiniMax H3 Image DiffusionNFT LoRA on Ascend 950](Ascend_950/minimax_h3_image/README.md) | [`Ascend_950/minimax_h3_image/REQUIRED_VERL.txt`](Ascend_950/minimax_h3_image/REQUIRED_VERL.txt) |
| drkernel | [`drkernel/REQUIRED_VERL.txt`](drkernel/REQUIRED_VERL.txt) |
| rollout_elastic | [`rollout_elastic/REQUIRED_VERL.txt`](rollout_elastic/REQUIRED_VERL.txt) |
| true_on_policy | [`true_on_policy/REQUIRED_VERL.txt`](true_on_policy/REQUIRED_VERL.txt) |
| verl_ascend_practice/reports/sapo | [`verl_ascend_practice/reports/sapo/REQUIRED_VERL.txt`](verl_ascend_practice/reports/sapo/REQUIRED_VERL.txt) |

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

We use `pre-commit` to run Ruff linting and formatting checks:

```bash
pip install pre-commit
pre-commit install
# for staged changes
pre-commit run
# for all files in the repo
pre-commit run --all-files
```
