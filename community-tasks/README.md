# Community tasks

These tasks explore how to train and fine-tune language models with verl on Ascend NPUs.
Browse by topic, or look for the issue number at the start of a task folder.
Each task links to its guide, launcher, original discussion, and merged PR.
To add a merged recipe to this index, follow the [archiving guide](ARCHIVING.md).

- [Policy updates and rewards](#policy-updates-and-rewards)
- [Distillation and supervised fine-tuning](#distillation-and-supervised-fine-tuning)
- [Model architecture and rollout](#model-architecture-and-rollout)
- [Optimizers and LoRA adapters](#optimizers-and-lora-adapters)

## Policy updates and rewards

In reinforcement learning (RL), the model samples an answer and receives a reward.
A math problem often has an easy-to-check final answer, yet the model makes many token choices to reach it.
The tasks below explore how to interpret that reward and how far it should move the policy.

### DPPO on Qwen3-30B-A3B

Imagine a token whose probability rises from 0.1% to 0.2% during training.
Its probability has doubled, even though the two policies still agree that the token is rare.
Divergence Proximal Policy Optimization (DPPO) asks how much the distribution of possible next tokens has actually changed.
The Binary-TV variant groups the choices into the sampled token and everything else, making that comparison practical across a large vocabulary.

- [Task guide](15-dppo/README.md) · [Script](15-dppo/run_qwen3_30b_a3b_dppo_megatron_npu.sh)
- [Issue #15](https://github.com/verl-project/verl-ascend-recipe/issues/15) · [PR #97](https://github.com/verl-project/verl-ascend-recipe/pull/97)

### CISPO on Qwen2.5-0.5B-Instruct

The policy that generated a batch of answers and the policy learning from it can assign different probabilities to the same token.
Importance sampling accounts for that difference by weighting the token's contribution to the update.
A very large weight can let a single choice dominate the gradient.
CISPO bounds that weight while keeping a learning signal for the sampled token.

- [Task guide](17-cispo/README.md) · [Script](17-cispo/run_qwen2_5_0_5b_cispo_megatron_npu.sh)
- [Issue #17](https://github.com/verl-project/verl-ascend-recipe/issues/17) · [PR #85](https://github.com/verl-project/verl-ascend-recipe/pull/85)

### GDPO on Qwen2.5-1.5B-Instruct

An RLLA-4K answer can follow the requested format and still give the wrong result.
Two answers can even earn the same total reward for different reasons.
GDPO considers correctness and formatting separately when comparing responses to the same prompt.
If every answer has the right format but only one is correct, the useful difference on that prompt comes from correctness.

- [Task guide](18-gdpo/README.md) · [Script](18-gdpo/run_qwen2_5_1_5b_gdpo_megatron_npu.sh)
- [Issue #18](https://github.com/verl-project/verl-ascend-recipe/issues/18) · [PR #86](https://github.com/verl-project/verl-ascend-recipe/pull/86)

### GMPO on Qwen2.5-7B

A short arithmetic answer and a long competition-math solution each receive one outcome score.
Within either answer, the change in probability from the old policy to the new one can vary widely across tokens.
GMPO summarizes those token ratios with a geometric mean across the response.
That makes the size of a typical change across a solution more informative than a single unusually large ratio.

- [Task guide](19-gmpo/README.md) · [Script](19-gmpo/run_qwen2_5_7b_gmpo_megatron_npu.sh)
- [Issue #19](https://github.com/verl-project/verl-ascend-recipe/issues/19) · [PR #81](https://github.com/verl-project/verl-ascend-recipe/pull/81)

### ReMax on Qwen3-8B

A correct sampled answer tells us the model found a solution. It leaves open how surprising that success was for this model.
ReMax uses the model's greedy answer, obtained by choosing the most likely next token at each step, as a baseline for the same prompt.
If the greedy answer is wrong and the sampled answer is correct, the reward difference favors the sampled attempt.
If both earn the same score, the baseline gives that attempt zero advantage.

- [Task guide](23-remax/README.md) · [Script](23-remax/run_qwen3_8b_remax_fsdp_npu.sh)
- [Issue #23](https://github.com/verl-project/verl-ascend-recipe/issues/23) · [PR #100](https://github.com/verl-project/verl-ascend-recipe/pull/100)

### REINFORCE++ on Qwen3-8B

For an 8B model on a single Ascend NPU, generating long math answers and updating model weights already compete for memory.
A learned critic would need additional resources to estimate the expected return during training.
REINFORCE++ learns from returns on sampled answers and can train without that extra model.
This makes it a useful case for studying how much of the device budget can go to the policy and its generated tokens.

- [Task guide](26-reinforce-plus-plus/README.md) · [Script](26-reinforce-plus-plus/run_qwen3_8b_rfpp_fsdp2_npu.sh) · [Tuning report](26-reinforce-plus-plus/ALGORITHM_TUNING_REPORT.pdf)
- [Issue #26](https://github.com/verl-project/verl-ascend-recipe/issues/26) · [PR #66](https://github.com/verl-project/verl-ascend-recipe/pull/66)

### GPG on Qwen3-4B

Suppose Qwen3-4B tries the same word problem several times and only some answers are correct.
Those attempts share the prompt and its difficulty, giving the model a basis for comparing their rewards.
Group Policy Gradient (GPG) uses the relative signal within the group to weight the policy update.
If all attempts receive the same reward, their scores give no reason to favor one attempt over another.

- [Task guide](71-qwen3-gpg/README.md) · [Script](71-qwen3-gpg/run_qwen3_4b_gpg_fsdp_npu.sh)
- [Issue #71](https://github.com/verl-project/verl-ascend-recipe/issues/71) · [PR #144](https://github.com/verl-project/verl-ascend-recipe/pull/144)

## Distillation and supervised fine-tuning

A worked example specifies an answer the model can learn to produce.
A teacher model can also give feedback partway through an answer that the student wrote.
These tasks cover both sources of supervision, including the case where different datasets have different teachers.

### On-policy distillation for Qwen text and vision models

A student that makes an early mistake faces a different next-token decision from a student following a worked solution.
In on-policy distillation the teacher sees the sequence the student actually generated, so its guidance also covers those unfamiliar prefixes.
For a GSM8K word problem, the question and the answer so far provide the context.
For a Geo3K geometry problem, both models also need the diagram to interpret what a side length or angle refers to.

- [Task guide](21-opd/README.md) · [Text script](21-opd/run_qwen2_5_0_5b_megatron_npu.sh) · [Vision script](21-opd/run_qwen3_vl_2b_megatron_npu.sh)
- [Issue #21](https://github.com/verl-project/verl-ascend-recipe/issues/21) · [PR #89](https://github.com/verl-project/verl-ascend-recipe/pull/89)

### Multi-teacher distillation for Qwen3-0.6B

Grade-school word problems and competition math can be part of the same student's training data.
With more than one teacher, the dataset determines whose guidance the student should receive on a given problem.
The teacher scores the tokens that the student generated, so the token IDs need to mean the same thing to both models.
For Qwen3-0.6B, this matters each time training switches between examples assigned to the Qwen3-4B and Qwen3-8B teachers.

- [Task guide](73-multi-teacher-opd/README.md) · [Script](73-multi-teacher-opd/run_qwen3_06b_mopd_fsdp_npu.sh) · [Report](73-multi-teacher-opd/report/README.md)
- [Issue #73](https://github.com/verl-project/verl-ascend-recipe/issues/73) · [PR #117](https://github.com/verl-project/verl-ascend-recipe/pull/117)

### SFT on DeepSeek-Coder-6.7B-Instruct

DeepSeek-Coder is an instruction-tuned code model. A GSM8K example pairs a word problem with a worked solution.
In supervised fine-tuning (SFT), each token in that solution becomes a target given the question and the preceding text.
Even a model that cannot yet sample a correct answer can learn from the intermediate steps.
A held-out solution gives the same kind of token-level feedback when evaluating how well the model generalizes.

- [Task guide](77-deepseek-coder-sft/README.md) · [Script](77-deepseek-coder-sft/run_deepseek_coder_6_7b_sft_fsdp_npu.sh)
- [Issue #77](https://github.com/verl-project/verl-ascend-recipe/issues/77) · [PR #150](https://github.com/verl-project/verl-ascend-recipe/pull/150)

## Model architecture and rollout

During a rollout, a model generates a response one token at a time.
The trainer can later process that response as a complete sequence.
The model architecture determines what information the two stages need to share.

### MTP training on MiMo-7B-RL

MiMo-7B-RL has a multi-token prediction (MTP) head that looks beyond the immediate next token.
For a math problem, the reward arrives when the model finishes its answer, while the generated sequence also gives targets for predicting upcoming tokens.
Those signals answer different questions. One judges the solution, and the other concerns what follows at a particular position.
The motivation for this task is to keep the look-ahead head learning alongside the policy during RL.

- [Task guide](20-mimo-mtp/README.md) · [Script](20-mimo-mtp/run_mimo_7b_mtp_megatron_npu.sh)
- [Issue #20](https://github.com/verl-project/verl-ascend-recipe/issues/20) · [PR #87](https://github.com/verl-project/verl-ascend-recipe/pull/87)

### Rollout router replay on Qwen3-30B-A3B

In a mixture-of-experts model, a router chooses which experts process each token.
When two experts have nearly equal routing scores, small numerical differences can change which expert the trainer selects for a token seen during rollout.
The token and its context can then be identical while its computed probability differs.
Router replay lets the trainer revisit the expert choices that produced the sampled response.

- [Task guide](25-router-replay/README.md) · [Script](25-router-replay/run_qwen3_30b_a3b_megatron_npu.sh)
- [Issue #25](https://github.com/verl-project/verl-ascend-recipe/issues/25) · [PR #92](https://github.com/verl-project/verl-ascend-recipe/pull/92)

### GRPO on Nemotron Nano 9B v2

Nemotron Nano 9B v2 includes Mamba2 layers whose state carries information forward across tokens.
A training batch contains complete sequences. During generation, each new token advances the state left by the preceding tokens.
Group Relative Policy Optimization (GRPO) uses both modes as it alternates between sampling responses and learning from them.
The Ascend question is how the model can handle both sequence processing and single-token state updates within the same training loop.

- [Task guide](70-nemotron-grpo/README.md) · [Script](70-nemotron-grpo/run_nemotron_nano_9b_v2_grpo_megatron_npu.sh)
- [Issue #70](https://github.com/verl-project/verl-ascend-recipe/issues/70) · [PR #110](https://github.com/verl-project/verl-ascend-recipe/pull/110)

## Optimizers and LoRA adapters

The optimizer determines how a gradient changes a parameter.
With low-rank adaptation (LoRA), the base model can stay fixed while a smaller set of adapter weights learns.
For RL, the model generating the next batch of answers must also see the effects of those updates.

### Muon optimization for Qwen3-4B

Qwen3 has large two-dimensional projection matrices alongside parameters such as normalization weights.
Muon uses the matrix structure when computing an update, so the optimizer choice depends on which parameter is being trained.
A comparison with AdamW also raises a practical question for distributed training.
How much device memory do the optimizer state and the update itself need for the same model?

- [Task guide](72-qwen3-muon/README.md) · [Script](72-qwen3-muon/run_qwen3_4b_muon_megatron_npu.sh)
- [Issue #72](https://github.com/verl-project/verl-ascend-recipe/issues/72) · [PR #145](https://github.com/verl-project/verl-ascend-recipe/pull/145)

### Continue GRPO from a Qwen3-8B LoRA adapter

A team may already have an adapter that teaches Qwen3-8B how to respond to its prompts.
When training continues with GRPO, that saved adapter defines the starting policy together with its base model.
If the first answers come from the base model alone, their rewards describe a different starting point.
A reward measured on that first batch would then say little about how well the saved adapter answers those prompts.

- [Task guide](75-lora-from-adapter/README.md) · [Script](75-lora-from-adapter/run_qwen3_8b_from_adapter_fsdp.sh)
- [Issue #75](https://github.com/verl-project/verl-ascend-recipe/issues/75) · [PR #98](https://github.com/verl-project/verl-ascend-recipe/pull/98)

### LoRA merge for Qwen3-8B GRPO

A LoRA update changes the effect of a weight matrix while the stored base weights stay fixed.
The trainer has the base and adapter available separately, but a rollout engine may consume a single set of full model weights.
After each update, the next answers should reflect the new adapter.
Otherwise the trainer will evaluate samples from an older policy, even if it loaded the right base model.

- [Task guide](78-lora-merge/README.md) · [Script](78-lora-merge/run_qwen3_8b_lora_merge_fsdp2_npu.sh) · [Report](78-lora-merge/report/README.md)
- [Issue #78](https://github.com/verl-project/verl-ascend-recipe/issues/78) · [PR #116](https://github.com/verl-project/verl-ascend-recipe/pull/116)
