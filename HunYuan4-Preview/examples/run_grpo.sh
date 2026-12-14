#!/usr/bin/env bash
set -euo pipefail

# Run on the head of a dedicated, already initialized two-node Ray cluster.
: "${RAY_ADDRESS:?set the address of the existing Ray head}"
: "${MODEL_PATH:?set the shared HY4 Preview Top32 model directory}"
: "${TRAIN_FILE:?set the GSM8K training parquet path}"
: "${VAL_FILE:?set the GSM8K validation parquet path}"
recipe_examples=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$recipe_examples/runtime_env.sh"
REWARD_FILE=${REWARD_FILE:-$recipe_examples/gsm8k_reward.py}
: "${OUTPUT_DIR:?set a fresh shared output directory}"
[[ -r "$MODEL_PATH/config.json" && -r "$TRAIN_FILE" && -r "$VAL_FILE" && -r "$REWARD_FILE" ]] || {
    echo 'Model config, data or reward file is unreadable' >&2
    exit 1
}
args=(
    "+ray_kwargs.ray_init.address=${RAY_ADDRESS}"
    'model_engine=megatron'
    'actor_rollout_ref.hybrid_engine=True'
    "actor_rollout_ref.model.path=${MODEL_PATH}"
    'actor_rollout_ref.model.trust_remote_code=True'
    'actor_rollout_ref.model.use_remove_padding=False'
    "data.train_files=${TRAIN_FILE}"
    "data.val_files=${VAL_FILE}"
    'data.prompt_key=prompt'
    'data.return_raw_chat=True'
    'data.train_batch_size=48'
    'data.train_max_samples=-1'
    'data.val_max_samples=64'
    'data.max_prompt_length=7168'
    'data.max_response_length=1024'
    'data.filter_overlong_prompts=False'
    'data.truncation=left'
    'data.seed=42'
    'data.shuffle=True'
    'algorithm.adv_estimator=grpo'
    'algorithm.use_kl_in_reward=False'
    'algorithm.norm_adv_by_std_in_grpo=False'
    'actor_rollout_ref.actor.use_kl_loss=False'
    'actor_rollout_ref.actor.ppo_epochs=1'
    'actor_rollout_ref.actor.ppo_mini_batch_size=48'
    'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1'
    'actor_rollout_ref.actor.use_dynamic_bsz=False'
    'actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192'
    'actor_rollout_ref.actor.optim.lr=1.4e-06'
    'actor_rollout_ref.actor.optim.use_precision_aware_optimizer=True'
    'actor_rollout_ref.actor.optim.main_grads_dtype=fp32'
    'actor_rollout_ref.actor.optim.exp_avg_dtype=fp32'
    'actor_rollout_ref.actor.optim.exp_avg_sq_dtype=fp32'
    '+actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_offload_fraction=1.0'
    '+actor_rollout_ref.actor.optim.override_optimizer_config.overlap_cpu_optimizer_d2h_h2d=False'
    '+actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_cpu_offload=True'
    '+actor_rollout_ref.actor.optim.override_optimizer_config.store_param_remainders=False'
    '+actor_rollout_ref.actor.megatron.override_ddp_config.grad_reduce_in_fp32=True'
    'actor_rollout_ref.actor.megatron.tensor_model_parallel_size=8'
    'actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=4'
    'actor_rollout_ref.actor.megatron.expert_model_parallel_size=4'
    'actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=1'
    'actor_rollout_ref.actor.megatron.context_parallel_size=1'
    'actor_rollout_ref.actor.megatron.param_offload=True'
    'actor_rollout_ref.actor.megatron.optimizer_offload=True'
    'actor_rollout_ref.actor.megatron.use_mbridge=True'
    'actor_rollout_ref.actor.megatron.vanilla_mbridge=False'
    '+actor_rollout_ref.actor.megatron.override_transformer_config.pipeline_model_parallel_layout=Et*17|t*20|t*20|t*21L'
    '+actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full'
    '+actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform'
    '+actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=21'
    '+actor_rollout_ref.actor.megatron.override_transformer_config.fused_sparse_flash_attention=True'
    '+actor_rollout_ref.actor.megatron.override_transformer_config.dsa_indexer_loss_coeff=0.0'
    'actor_rollout_ref.actor.megatron.router_replay.mode=disabled'
    'actor_rollout_ref.rollout.enable_rollout_routing_replay=False'
    'actor_rollout_ref.rollout.name=vllm'
    'actor_rollout_ref.rollout.full_determinism=False'
    'actor_rollout_ref.rollout.tensor_model_parallel_size=8'
    'actor_rollout_ref.rollout.data_parallel_size=4'
    'actor_rollout_ref.rollout.expert_parallel_size=32'
    'actor_rollout_ref.rollout.calculate_log_probs=True'
    'actor_rollout_ref.rollout.n=8'
    'actor_rollout_ref.rollout.temperature=1.0'
    'actor_rollout_ref.rollout.top_p=1.0'
    'actor_rollout_ref.rollout.top_k=-1'
    'actor_rollout_ref.rollout.prompt_length=7168'
    'actor_rollout_ref.rollout.response_length=1024'
    'actor_rollout_ref.rollout.max_model_len=8192'
    'actor_rollout_ref.rollout.max_num_batched_tokens=8192'
    'actor_rollout_ref.rollout.max_num_seqs=96'
    'actor_rollout_ref.rollout.gpu_memory_utilization=0.60'
    'actor_rollout_ref.rollout.enforce_eager=False'
    'actor_rollout_ref.rollout.enable_prefix_caching=False'
    'actor_rollout_ref.rollout.free_cache_engine=True'
    'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1'
    'actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=8192'
    'actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=256'
    'reward.reward_manager.name=naive'
    "reward.custom_reward_function.path=${REWARD_FILE}"
    'reward.custom_reward_function.name=compute_score'
    '+reward.custom_reward_function.reward_kwargs.require_thought_end=True'
    'trainer.critic_warmup=0'
    'trainer.device=npu'
    'trainer.nnodes=2'
    'trainer.n_gpus_per_node=16'
    'trainer.total_training_steps=100'
    'trainer.total_epochs=10'
    'trainer.save_freq=50'
    'trainer.test_freq=-1'
    'trainer.val_before_train=False'
    'trainer.logger=[console]'
    'trainer.project_name=hy4-grpo-rl'
    "trainer.experiment_name=hunyuan4-preview-grpo"
    "trainer.rollout_data_dir=${OUTPUT_DIR}/rollout"
    "trainer.default_local_dir=${OUTPUT_DIR}/checkpoints"
    'trainer.max_actor_ckpt_to_keep=2'
    'trainer.resume_mode=disable'
    'actor_rollout_ref.nccl_timeout=7200'
    '++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=PIECEWISE'
    '++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[32,48,64,96]'
    '++actor_rollout_ref.actor.megatron.override_transformer_config.deallocate_pipeline_outputs=False'
    'global_profiler.tool=null'
    'global_profiler.steps=null'
    'actor_rollout_ref.rollout.profiler.tool=null'
    'actor_rollout_ref.actor.megatron.pad_to_length=False'
)
# Ray workers inherit node-local networking from their raylet.
for key in ACL_OP_INIT_MODE ARROW_USER_SIMD_LEVEL ASCEND_A3_ENABLE ASCEND_CUSTOM_OPP_PATH \
    CPU_AFFINITY_CONF GLOO_CONNECT_TIMEOUT HCCL_ASYNC_ERROR_HANDLING HCCL_BUFFSIZE \
    HCCL_CONNECT_TIMEOUT HCCL_EXEC_TIMEOUT HCCL_HOST_SOCKET_PORT_RANGE HCCL_IF_BASE_PORT \
    HCCL_NPU_SOCKET_PORT_RANGE HCCL_OP_EXPANSION_MODE OMP_NUM_THREADS OMP_PROC_BIND \
    PYTHONDONTWRITEBYTECODE PYTHONNOUSERSITE PYTHONUNBUFFERED PYTORCH_NPU_ALLOC_CONF \
    RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES TASK_QUEUE_ENABLE TORCH_DEVICE_BACKEND_AUTOLOAD USE_MULTI_BLOCK_POOL \
    VERL_TRAIN_ONLY_EXPERTS VLLM_ASCEND_TASK_QUEUE_ENABLE HY4_IHC_FP32_RESIDUAL HY4_RL_DENSE_GATE_CPU_STAGING \
    HY4_RL_FUSED_KV_NORM_FIX HY4_RL_IHC_PP_PRESERVE HY4_RL_REGISTER HY4_RL_SINK_RELOAD_FIX \
    HY4_ROLLOUT_ALL_MLA_OUTPUT_FP32 HY4_SHARED_NO_CLAMP HY4_SHARED_NO_CLAMP_CONSTRUCTION HY4_DP_DRAIN_BARRIER \
    HY4_DP_DRAIN_EXPECTED_ENGINES \
    HY4_SPARSE_SINK_BACKWARD HY4_MOE_PRESERVE_GRAPH_STORAGE HY4_PIECEWISE_COMPILE HY4_EXPERT_ONLY_RL PYTHONPATH LD_LIBRARY_PATH; do
    args+=("+ray_kwargs.ray_init.runtime_env.env_vars.${key}=\"${!key}\"")
done
exec "${HY4_PYTHON:-python}" -B -m verl.trainer.main_ppo "${args[@]}" "$@"
