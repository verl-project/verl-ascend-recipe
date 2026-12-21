#!/usr/bin/env bash
set -euo pipefail
out=${HY4_TOP64_OUT:?}
model=${MODEL_PATH:?}
train_parquet=${TRAIN_FILE:?}
val_parquet=${VAL_FILE:?}
checkpoint=${LOCAL_CKPT_ROOT:?}/${out##*/}/checkpoints
reward=${HY4_TOP64_RUN:?}/runtime/hy4_top64_long_reward.py
exec python -m verl.trainer.main_ppo --config-path=config --config-name=ppo_megatron_trainer.yaml \
    ++ray_kwargs.ray_init.address="$HY4_TOP64_HEAD:55051" \
    model_engine=megatron actor_rollout_ref.hybrid_engine=True \
    algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False algorithm.rollout_correction.bypass_mode=False \
    data.train_files="$train_parquet" data.val_files="$val_parquet" \
    data.train_batch_size=32 data.max_prompt_length=1024 data.max_response_length=512 \
    data.shuffle=True data.seed=42 data.validation_shuffle=False data.filter_overlong_prompts=True data.truncation=error \
    +data.apply_chat_template_kwargs.reasoning_effort=no_think \
    actor_rollout_ref.model.path="$model" actor_rollout_ref.model.trust_remote_code=False \
    actor_rollout_ref.model.external_lib=verl.models.mcore.bridge \
    actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.enable_gradient_checkpointing=False \
    actor_rollout_ref.actor.optim.lr=1e-5 actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192 actor_rollout_ref.actor.use_dynamic_bsz=False \
    actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.megatron.use_mbridge=True actor_rollout_ref.actor.megatron.vanilla_mbridge=False \
    actor_rollout_ref.actor.megatron.use_remove_padding=True actor_rollout_ref.actor.megatron.sequence_parallel=True \
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=4 actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=4 \
    actor_rollout_ref.actor.megatron.context_parallel_size=1 actor_rollout_ref.actor.megatron.expert_model_parallel_size=8 \
    actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=1 actor_rollout_ref.actor.megatron.param_offload=True \
    actor_rollout_ref.actor.megatron.optimizer_offload=False \
    actor_rollout_ref.actor.optim.use_precision_aware_optimizer=True \
    actor_rollout_ref.actor.optim.main_grads_dtype=fp16 actor_rollout_ref.actor.optim.exp_avg_dtype=fp32 \
    actor_rollout_ref.actor.optim.exp_avg_sq_dtype=fp32 \
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_cpu_offload=True \
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_offload_fraction=1.0 \
    +actor_rollout_ref.actor.optim.override_optimizer_config.overlap_cpu_optimizer_d2h_h2d=True \
    +actor_rollout_ref.actor.optim.override_optimizer_config.store_param_remainders=False \
    +actor_rollout_ref.actor.optim.override_optimizer_config.use_torch_optimizer_for_cpu_offload=True \
    +actor_rollout_ref.actor.optim.override_optimizer_config.pin_cpu_params=False \
    +actor_rollout_ref.actor.optim.override_optimizer_config.pin_cpu_grads=False \
    actor_rollout_ref.actor.megatron.forward_only=False actor_rollout_ref.actor.megatron.dtype=bfloat16 \
    actor_rollout_ref.actor.megatron.use_dist_checkpointing=True \
    'actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra]' \
    'actor_rollout_ref.actor.checkpoint.load_contents=[model,optimizer,extra]' \
    actor_rollout_ref.actor.checkpoint.async_save=False \
    "+actor_rollout_ref.actor.megatron.override_transformer_config.pipeline_model_parallel_layout=Et*21|t*20|t*20|t*17L" \
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_gated_mla=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.fused_lightning_indexer=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.fused_sparse_flash_attention_kv_merge=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_ihc=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_vit_attention=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_swiglu=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_grouped_gemm=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_fusion=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_dsa_absorb=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.fused_sparse_flash_attention=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.freeze_vision_model=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.freeze_vision_projection=True \
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.load_format=auto \
    actor_rollout_ref.rollout.tensor_model_parallel_size=4 actor_rollout_ref.rollout.data_parallel_size=8 \
    actor_rollout_ref.rollout.expert_parallel_size=32 actor_rollout_ref.rollout.dtype=bfloat16 \
    actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.agent.num_workers=4 actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.prompt_length=1024 actor_rollout_ref.rollout.response_length=512 \
    actor_rollout_ref.rollout.max_model_len=2048 actor_rollout_ref.rollout.max_num_batched_tokens=4096 \
    actor_rollout_ref.rollout.max_num_seqs=40 actor_rollout_ref.rollout.gpu_memory_utilization=0.40 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=8192 actor_rollout_ref.rollout.calculate_log_probs=True actor_rollout_ref.rollout.logprobs_mode=raw_logprobs \
    actor_rollout_ref.rollout.enforce_eager=False actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=True actor_rollout_ref.rollout.enable_prefix_caching=False \
    +actor_rollout_ref.rollout.checkpoint_manager_class=hy4_rack11_checkpoint.CheckpointEngineManager \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=512 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.block_size=128 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=False \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY \
    actor_rollout_ref.rollout.cudagraph_capture_sizes='[1,2,4,8,16,24,32,40]' \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt.image=1 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt.video=0 \
    reward.num_workers=2 reward.custom_reward_function.path="$reward" \
    reward.custom_reward_function.name=compute_score \
    trainer.use_v1=False trainer.critic_warmup=0 trainer.device=npu trainer.logger='["console"]' \
    trainer.project_name=hy4_new_weight trainer.experiment_name=top64_reward \
    trainer.n_gpus_per_node=8 trainer.nnodes=4 trainer.balance_batch=False trainer.val_before_train=False \
    trainer.save_freq=10 trainer.test_freq=-1 trainer.total_epochs=120 trainer.total_training_steps=120 \
    trainer.default_local_dir="$checkpoint" trainer.max_actor_ckpt_to_keep=1 \
    trainer.rollout_data_dir="$out/rollout" actor_rollout_ref.nccl_timeout=1800 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory_bytes=10737418240 \
    trainer.resume_mode=disable global_profiler.tool=null 'global_profiler.steps=[]' \
    actor_rollout_ref.rollout.profiler.enable=False actor_rollout_ref.actor.profiler.enable=False \
    '++actor_rollout_ref.actor.megatron.override_transformer_config.recompute_modules=[]' \
    actor_rollout_ref.actor.megatron.router_replay.mode=R3 actor_rollout_ref.rollout.enable_rollout_routing_replay=True \
    '++ray_kwargs.ray_init.runtime_env.env_vars.HY4_TOP64_EXPECT_PROMPTS="32"' \
    '++ray_kwargs.ray_init.runtime_env.env_vars.HY4_TOP64_EXPECT_N="8"' "$@"
