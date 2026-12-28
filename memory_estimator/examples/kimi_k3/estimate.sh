#!/usr/bin/env bash
# Run from the repository root. Compare the same overrides with the trainer's
# config-only path. Neither invocation prepares data, weights or a cluster.
set -euo pipefail

case "${1:-}" in
    four)
        nodes=4 ep=16 efsdp=4 dp=1 batch=16 response=2048 seqs=64 step=8192
        attention=flash_attention_2
        ;;
    full)
        nodes=56 ep=896 efsdp=1 dp=28 batch=896 response=512 seqs=32 step=4096
        attention=eager
        ;;
    *) echo "Usage: bash $0 four|full [overrides...]" >&2; exit 2 ;;
esac
shift
length=$((1024 + response))
overrides=(
    model_engine=dp algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False
    algorithm.rollout_correction.bypass_mode=False
    trainer.nnodes="$nodes" trainer.n_gpus_per_node=16
    data.train_batch_size="$batch" data.max_prompt_length=1024 data.max_response_length="$response"
    actor_rollout_ref.model.path="${MODEL_PATH:-memory_estimator/examples/kimi_k3}"
    actor_rollout_ref.model.enable_gradient_checkpointing=False
    actor_rollout_ref.model.use_remove_padding=False
    actor_rollout_ref.actor.ppo_mini_batch_size="$batch"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.optim.optimizer=AdamW
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$((length / 2))"
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="$((length / 2))"
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.tensor_model_parallel_size=16
    actor_rollout_ref.rollout.data_parallel_size="$dp"
    actor_rollout_ref.rollout.expert_parallel_size="$((16 * dp))"
    actor_rollout_ref.rollout.n=4
    actor_rollout_ref.rollout.max_model_len="$((length + 16384))"
    actor_rollout_ref.rollout.max_num_seqs="$seqs"
    actor_rollout_ref.rollout.max_num_batched_tokens="$step"
    actor_rollout_ref.rollout.enable_rollout_routing_replay=True
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.enable_prefix_caching=False
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.enforce_eager=False
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=256
    '++ray_kwargs.ray_init.runtime_env.env_vars.VERL_KIMI_MLP_CHUNK_TOKENS="128"'
)
fsdp_modules='{vision_tower.encoder.blocks.\{*\}:{},mm_projector:{},language_model.model.embed_tokens:{},language_model.model.layers.\{*\}.self_attn:{},language_model.model.layers.\{*\}.mlp:{},language_model.model.layers.\{*\}.block_sparse_moe:{},language_model.lm_head:{}}'
for role in actor ref; do
    prefix=actor_rollout_ref.$role
    turbo=$prefix.fsdp_config.turbo_config
    dist=$turbo.distributed
    overrides+=(
        "$prefix.strategy=fsdp_turbo" "$prefix.fsdp_config.model_dtype=bfloat16"
        "$dist.fully_shard_parallel_size=$((nodes * 16))"
        "$dist.expert_parallel_size=$ep" "$dist.expert_fully_shard_parallel_size=$efsdp"
        "$dist.fsdp_plan.reduce_dtype=bf16"
        "++$dist.fsdp_plan.apply_modules=$fsdp_modules"
        "+$dist.ep_plan.apply_modules=['language_model.model.layers.{*}.block_sparse_moe.experts']"
        "++$dist.ep_plan.dispatcher=custom_ep_forward_fused"
        "+$dist.ep_plan.apply_efsdp_modules=['language_model.model.layers.{*}.block_sparse_moe.experts']"
        "++$dist.ep_plan.efsdp_shard_placements=[[gate_up_proj,2],[down_proj,1]]"
        "+$turbo.model.attn_implementation=eager"
        "++$turbo.model.attn_implementation=$attention"
    )
done
overrides+=(
    +actor_rollout_ref.actor.fsdp_config.turbo_config.memory.recompute=True
    '+actor_rollout_ref.actor.fsdp_config.turbo_config.memory.recompute_plan=["language_model.model.layers.{*}","vision_tower.encoder.blocks.{*}"]'
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$length"
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="$length"
)
if [[ $nodes == 4 ]]; then
    overrides+=(+actor_rollout_ref.rollout.engine_kwargs.vllm.mm_encoder_tp_mode=data)
fi
if [[ ${SHOW_JOB:-0} == 1 ]]; then
    exec python3 -m verl.trainer.main_ppo --cfg job --resolve "${overrides[@]}" "$@"
fi
exec python3 -m memory_estimator "${overrides[@]}" +estimator.hbm_gib=64 +estimator.reserve_gib=4 "$@"
