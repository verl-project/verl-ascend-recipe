########################### user-adjustable ###########################

INFER_BACKEND=${INFER_BACKEND:-vllm}
PROJECT_NAME=${PROJECT_NAME:-GRPO-DeepSeekV4}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-GRPO-DeepSeekV4-Full43-2Node-6K}
NNODES=${NNODES:-2}

GEN_TP=${GEN_TP:-8}
GEN_DP=${GEN_DP:-2}
GEN_EP=${GEN_EP:-16}
SP_SIZE=${SP_SIZE:-1}
EP_SIZE=${EP_SIZE:-8}
EXPERT_FSDP_SIZE=${EXPERT_FSDP_SIZE:-2}
TP_SIZE=${TP_SIZE:-1}
FSDP_SIZE=16

# Full model by default. These knobs permit smaller capacity probes without
# changing the script.
NUM_HIDDEN_LAYERS=${NUM_HIDDEN_LAYERS:-43}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
MAX_RESPONSE_LENGTH=6144
MAX_MODEL_LEN=${MAX_MODEL_LEN:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))}
TRAIN_BATCH_SIZE=64
PPO_MINI_BATCH_SIZE=64
ROLLOUT_N=8

ROLLOUT_MAX_NUM_SEQS=128
ROLLOUT_MAX_BATCHED_TOKENS=4096
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.95}
ROLLOUT_KV_CACHE_BYTES=34359738368
TOTAL_TRAINING_STEPS=-1
TRAINING_STEPS_OVERRIDE=${TOTAL_TRAINING_STEPS}
if [[ "$TOTAL_TRAINING_STEPS" == "-1" ]]; then TRAINING_STEPS_OVERRIDE=null; fi


MODEL_PATH=${MODEL_PATH:-/DeepSeek-V4-Flash-BF16-bf16}
TRAIN_FILE=${TRAIN_FILE:-/dapo-math-17k.parquet}
TEST_FILE=${TEST_FILE:-$TRAIN_FILE}

n_devices_per_node=${NDEVICES_PER_NODE:-8}
fsdp_size=${FSDP_SIZE}
ep_dispatcher=all2all
SP_SIZE=${SP_SIZE:-1}
KV_CP_SIZE=1

case "${DEVICE}" in
    gpu)
        ;;
    npu)
        n_devices_per_node=8
        fsdp_size=${FSDP_SIZE}
        ep_dispatcher=all2all
        ;;
    *)
        echo "Unsupported DEVICE=${DEVICE}. Expected 'gpu' or 'npu'." >&2
        exit 1
        ;;
esac



########################### shared turbo config values ###########################
ACTOR_TURBO="actor_rollout_ref.actor.fsdp_config.turbo_config"
REF_TURBO="actor_rollout_ref.ref.fsdp_config.turbo_config"

# DeepSeekV4 is a pure-text model: no model.visual.* blocks.
FSDP_APPLY_MODULES='{model.embed_tokens:{},'\
'model.layers.\{*\}:{},'\
'lm_head:{}}'

HOOK_MODULES="['model.layers.{*}']"
EXPERT_APPLY_MODULES="['model.layers.{*}.mlp.experts']"
RECOMPUTE_PLAN="{apply_modules:['model.layers.{*}'],swap_inputs:true}"

# Native CP constructs Turbo components without patches.
MODULE_PATCHES="[]"
ULYSSES_FUNCTION_PATCHES="[]"

########################### parameter arrays ###########################

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="${TRAIN_FILE}"
    data.val_files="${TEST_FILE}"
    data.train_batch_size=${TRAIN_BATCH_SIZE}
    data.max_prompt_length=${MAX_PROMPT_LENGTH}
    data.max_response_length=${MAX_RESPONSE_LENGTH}
    data.filter_overlong_prompts=False
    data.filter_overlong_prompts_workers=256
    data.truncation='left'
    data.shuffle=True
)

MODEL=(
    actor_rollout_ref.model.path=${MODEL_PATH}
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=False
    # Load the real DeepSeek-V4-Flash weights but keep only the first
    # NUM_HIDDEN_LAYERS transformer blocks (smoke-run down-size).
    # +actor_rollout_ref.model.ignore_mismatched_sizes=True
    +actor_rollout_ref.model.override_config.attn_implementation=eager
    +actor_rollout_ref.model.override_config.use_sparse_flash_attn=True
    +actor_rollout_ref.model.override_config._experts_implementation=eager
    +actor_rollout_ref.model.override_config.num_hidden_layers=${NUM_HIDDEN_LAYERS}
    "actor_rollout_ref.model.external_lib=[register_deepseek_v4]"
    +actor_rollout_ref.model.override_config.use_fused_lightning_indexer=True
    +actor_rollout_ref.model.override_config.num_nextn_predict_layers=0
    +actor_rollout_ref.model.override_config.indexer_loss_coeff=0.0
    +actor_rollout_ref.model.override_config.use_fused_rmsnorm=True
    actor_rollout_ref.model.use_fused_kernels=False
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.optim.optimizer=AdamW
    actor_rollout_ref.actor.optim.optimizer_impl=torch.optim
    actor_rollout_ref.actor.optim.override_optimizer_config=null
    actor_rollout_ref.actor.fsdp_config.model_dtype=bf16
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    # Full reference policy would add about 272 GiB host memory per node.
    # GRPO remains valid without reference KL and this is required for safe
    # two-node host-memory headroom.
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.kl_loss_coef=0.01
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192
    actor_rollout_ref.actor.strategy=fsdp_turbo
    "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_forward_prefetch=1"
    "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_backward_prefetch=1"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.prefetch_wait_a2a=True"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.backward_prefetch_on_moe_input=True"
    "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=bf16"
    "${ACTOR_TURBO}.distributed.fully_shard_parallel_size=${fsdp_size}"
    "${ACTOR_TURBO}.distributed.expert_parallel_size=${EP_SIZE}"
    "${ACTOR_TURBO}.distributed.expert_fully_shard_parallel_size=${EXPERT_FSDP_SIZE}"
    "${ACTOR_TURBO}.distributed.tensor_parallel_size=${TP_SIZE}"
    "+${ACTOR_TURBO}.model.model_name_or_path=deepseek_v4"
    "+${ACTOR_TURBO}.model.use_sparse_flash_attn=True"
    "++${ACTOR_TURBO}.ops.sparse_flash_mla=ascendc"
    "++${ACTOR_TURBO}.ops.rms_norm=ascendc"
    "++${ACTOR_TURBO}.ops.rope=ascendc"
    "++${ACTOR_TURBO}.ops.clipped_swiglu=ascendc"
    "++${ACTOR_TURBO}.ops.mhc_pre_sinkhorn=ascendc"
    "++${ACTOR_TURBO}.ops.mhc_post=ascendc"
    "++${ACTOR_TURBO}.ops.lightning_indexer_v2=ascendc"
    "++${ACTOR_TURBO}.ops.sparse_lightning_indexer_kl_loss_grad=ascendc"
    "++${ACTOR_TURBO}.ops.compressor=ascendc"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.apply_modules=${FSDP_APPLY_MODULES}"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.hook_modules=${HOOK_MODULES}"
    "+${ACTOR_TURBO}.distributed.ep_plan.apply_modules=${EXPERT_APPLY_MODULES}"
    "+${ACTOR_TURBO}.distributed.ep_plan.dispatcher=${ep_dispatcher}"
    "+${ACTOR_TURBO}.distributed.ep_plan.apply_efsdp_modules=${EXPERT_APPLY_MODULES}"
    "+${ACTOR_TURBO}.distributed.ep_plan.enable_efsdp_prefetch=True"
    "+${ACTOR_TURBO}.distributed.ep_plan.use_fused_ops=True"
    "+${ACTOR_TURBO}.distributed.ep_plan.use_swiglu=True"
    "+${ACTOR_TURBO}.memory.recompute=True"
    "+${ACTOR_TURBO}.memory.recompute_plan=${RECOMPUTE_PLAN}"
    # "+${ACTOR_TURBO}.memory.swap_plan.capacity_mb=32"
    #"+${ACTOR_TURBO}.memory.swap_plan.pin_memory=False"
    # FSDPTurbo CP
    "${ACTOR_TURBO}.distributed.ulysses_parallel_size=${SP_SIZE}"
    "++${ACTOR_TURBO}.distributed.kv_allgather_parallel_size=${KV_CP_SIZE}"
    "+${ACTOR_TURBO}.distributed.cp_plan.ulysses_function_patches=${ULYSSES_FUNCTION_PATCHES}"
    "+${ACTOR_TURBO}.distributed.cp_plan.kv_allgather_native=True"
    "+${ACTOR_TURBO}.distributed.cp_plan.kv_allgather_function_patches=[]"
    # "+${ACTOR_TURBO}.memory.recompute_plan=${RECOMPUTE_PLAN}"

    "+${ACTOR_TURBO}.module_patches=${MODULE_PATCHES}"
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True
    "+${ACTOR_TURBO}.distributed.fsdp_plan.pin_memory=False"
    actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=False
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False
    # Only offload_policy differs between the A/B variants.
    # With policy=False, param_offload=True stages the Actor at phase boundaries.
    # With policy=True, FSDP owns placement and disables generic parameter moves.
    # Standard AdamW states are offloaded at training phase boundaries.
    actor_rollout_ref.actor.fsdp_config.offload_policy=True
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    # Enable generic whole-state optimizer offload.
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
)

REF=(
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.strategy=fsdp_turbo
    actor_rollout_ref.ref.fsdp_config.model_dtype=bf16
    "actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_forward_prefetch=1"
    "+${REF_TURBO}.distributed.fsdp_plan.prefetch_wait_a2a=True"
    "actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_backward_prefetch=0"
    "actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=bf16"
    # The four-layer reference model has multi-GiB FSDP shards. Pinning every
    # rank's CPU-offloaded shards concurrently exhausts the Ascend host-memory
    # registration pool even though pageable system RAM is still available.
    "+${REF_TURBO}.distributed.fsdp_plan.pin_memory=False"
    "${REF_TURBO}.distributed.fully_shard_parallel_size=${fsdp_size}"
    "${REF_TURBO}.distributed.expert_parallel_size=${EP_SIZE}"
    "${REF_TURBO}.distributed.expert_fully_shard_parallel_size=${EXPERT_FSDP_SIZE}"
    "${REF_TURBO}.distributed.tensor_parallel_size=${TP_SIZE}"
    "+${REF_TURBO}.model.model_name_or_path=deepseek_v4"
    "+${REF_TURBO}.model.use_sparse_flash_attn=True"
    "++${REF_TURBO}.ops.sparse_flash_mla=ascendc"
    "++${REF_TURBO}.ops.rms_norm=ascendc"
    "++${REF_TURBO}.ops.rope=ascendc"
    "++${REF_TURBO}.ops.clipped_swiglu=ascendc"
    "++${REF_TURBO}.ops.mhc_pre_sinkhorn=ascendc"
    "++${REF_TURBO}.ops.mhc_post=ascendc"
    "++${REF_TURBO}.ops.lightning_indexer_v2=ascendc"
    "++${REF_TURBO}.ops.sparse_lightning_indexer_kl_loss_grad=ascendc"
    "++${REF_TURBO}.ops.compressor=ascendc"
    "+${REF_TURBO}.distributed.fsdp_plan.apply_modules=${FSDP_APPLY_MODULES}"
    "+${REF_TURBO}.distributed.fsdp_plan.hook_modules=${HOOK_MODULES}"
    "+${REF_TURBO}.distributed.ep_plan.apply_modules=${EXPERT_APPLY_MODULES}"
    "+${REF_TURBO}.distributed.ep_plan.dispatcher=${ep_dispatcher}"
    "+${REF_TURBO}.distributed.ep_plan.apply_efsdp_modules=${EXPERT_APPLY_MODULES}"
    "+${REF_TURBO}.distributed.ep_plan.enable_efsdp_prefetch=True"
    "+${REF_TURBO}.distributed.ep_plan.use_fused_ops=True"
    "+${REF_TURBO}.distributed.ep_plan.use_swiglu=True"
    "+${REF_TURBO}.memory.recompute=False"
    # FSDPTurbo CP
    "${REF_TURBO}.distributed.ulysses_parallel_size=${SP_SIZE}"
    "++${REF_TURBO}.distributed.kv_allgather_parallel_size=${KV_CP_SIZE}"
    "+${REF_TURBO}.distributed.cp_plan.ulysses_function_patches=${ULYSSES_FUNCTION_PATCHES}"
    "+${REF_TURBO}.distributed.cp_plan.kv_allgather_native=True"
    "+${REF_TURBO}.distributed.cp_plan.kv_allgather_function_patches=[]"
    # "+${REF_TURBO}.memory.recompute_plan=${RECOMPUTE_PLAN}"

    "+${REF_TURBO}.module_patches=${MODULE_PATCHES}"
    actor_rollout_ref.ref.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.ref.entropy_from_logits_with_chunking=True
    actor_rollout_ref.ref.use_torch_compile=False
    actor_rollout_ref.ref.fsdp_config.use_torch_compile=False
    actor_rollout_ref.ref.fsdp_config.offload_policy=True
    actor_rollout_ref.ref.fsdp_config.param_offload=False
)

ROLLOUT=(
    actor_rollout_ref.rollout.disable_log_stats=False
    actor_rollout_ref.rollout.name=${INFER_BACKEND}
    actor_rollout_ref.rollout.ignore_eos=False
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=8192
    actor_rollout_ref.rollout.tensor_model_parallel_size=${GEN_TP}
    actor_rollout_ref.rollout.data_parallel_size=${GEN_DP}
    actor_rollout_ref.rollout.expert_parallel_size=${GEN_EP}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION}
    actor_rollout_ref.rollout.n=${ROLLOUT_N}
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.max_num_batched_tokens=${ROLLOUT_MAX_BATCHED_TOKENS}
    # Bound KV cache planning to the configured prompt + response budget.
    actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN}
    actor_rollout_ref.rollout.free_cache_engine=True
    +actor_rollout_ref.rollout.engine_kwargs.vllm.enable_sleep_mode=True
    actor_rollout_ref.rollout.enforce_eager=False
    actor_rollout_ref.rollout.enable_prefix_caching=True
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=256
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode="FULL_DECODE_ONLY"
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes="[1,2,4,8,16,24,32,48,64,96,128,160,192]"

    # +actor_rollout_ref.rollout.engine_kwargs.vllm.max_model_len=128
    # Match the actor layer count and keep the checkpoint's MTP block disabled.
    +actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.num_hidden_layers=${NUM_HIDDEN_LAYERS}
    +actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.quantization_config=null
    +actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.expert_dtype=bf16
    +actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.num_nextn_predict_layers=0
    +actor_rollout_ref.rollout.engine_kwargs.vllm.max_num_seqs=${ROLLOUT_MAX_NUM_SEQS}
    # Keep synchronous scheduling for this throughput comparison; async correctness
    # must be revalidated separately before enabling it.
    +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=True
    +actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory_bytes=${ROLLOUT_KV_CACHE_BYTES}
    +actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype=bfloat16
    actor_rollout_ref.rollout.load_format="safetensors"
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0
)

TRAINER=(
    "++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=${PYTHONPATH}"
    trainer.critic_warmup=0
    trainer.logger=['console']
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${EXPERIMENT_NAME}"
    trainer.n_gpus_per_node=${n_devices_per_node}
    trainer.nnodes=${NNODES}
    trainer.balance_batch=False
    trainer.resume_mode=disable
    trainer.val_before_train=False
    trainer.save_freq=-1
    trainer.test_freq=-1
    trainer.total_epochs=100
    trainer.total_training_steps=${TRAINING_STEPS_OVERRIDE}
    trainer.use_v1=True
    trainer.v1.trainer_mode=sync
)

case "${DEVICE}" in
    gpu)
        ;;
    npu)
        ROLLOUT+=(
            +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0
        )
        ;;
    *)
        echo "Unsupported DEVICE=${DEVICE}. Expected 'gpu' or 'npu'." >&2
        exit 1
        ;;
esac

PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${REF[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
     "$@"
