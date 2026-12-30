#!/usr/bin/env bash
# Four-node A5 GRPO. Only --launch starts training.
set -euo pipefail

if [[ $# != 1 || ! $1 =~ ^--(example|dry-run|check-config|launch)$ ]]; then
    echo "Usage: $0 --example | --dry-run | --check-config | --launch" >&2
    exit 2
fi
mode=$1
inputs=(MODEL_PATH TRAIN_FILE VAL_FILE OUTPUT_ROOT EXTENSIONS_DIR HC_POST_LIBRARY
        LEGACY_PYTHONPATH RAY_ADDRESS COMM_IFACE VERL_DIR)
if [[ $mode == --example ]]; then
    for name in "${inputs[@]}"; do export "$name=/legacy/${name,,}"; done
    RAY_ADDRESS=192.0.2.10:26950
    COMM_IFACE=eth0
    TRAINING_STEPS=100
    RUN_TOKEN=example-run
else
    for name in "${inputs[@]}"; do
        [[ -n ${!name:-} ]] || { echo "Missing $name" >&2; exit 2; }
    done
    TRAINING_STEPS=${TRAINING_STEPS-100}
    [[ $TRAINING_STEPS =~ ^[1-9][0-9]*$ ]] || { echo "Invalid TRAINING_STEPS" >&2; exit 2; }
    OUTPUT_ROOT=$(realpath -m -- "$OUTPUT_ROOT")
    RUN_TOKEN=$(python -c 'import uuid; print(uuid.uuid4())')
fi
if [[ $mode == --check-config ]]; then
    scratch=$(mktemp -d /tmp/dsv4-config.XXXXXXXX)
    trap 'rm -rf -- "$scratch"' EXIT
    OUTPUT_ROOT=$scratch
fi

unset DSV4_XFER_SENDER_EXPERT_FILTER DSV4_FIXED_TILE_GEMM DSV4_MHC_PRE_BLOCK \
    DSV4_ALIGN_COMPRESSOR DSV4_COMPRESSOR_PER_REQUEST DSV4_COMPRESSOR_CHUNK \
    DSV4_COMPRESSOR_CHUNK_CSA DSV4_ALLOW_CLAMPED_GMM DSV4_VERIFY_GMM_FORWARD_ONCE \
    DSV4_SORT_EXPERT_COMBINE DSV4_ALIGN_MC2_COMBINE DSV4_FAST_GRAD_GEMM
BRIDGE_MODULES=${VERL_USE_EXTERNAL_MODULES:-}
if [[ ,$BRIDGE_MODULES, != *,mindspeed_bridge.runtime.autoload,* ]]; then
    BRIDGE_MODULES="${BRIDGE_MODULES:+$BRIDGE_MODULES,}mindspeed_bridge.runtime.autoload"
fi
export DSV4_VISION_RL=1 XDG_CACHE_HOME="$OUTPUT_ROOT/cache" RAY_DATA_HOME="$OUTPUT_ROOT/ray-data"
export ASCEND_PROCESS_LOG_PATH="$OUTPUT_ROOT/ascend-logs"

# Keep the driver and Ray workers on identical string values.
args=(-m verl.trainer.main_ppo --config-path=config --config-name=ppo_megatron_trainer.yaml)
string_arg() {
    local value=$2
    [[ $value != *\\* ]] || { echo "Use Linux paths without backslashes for $1" >&2; exit 2; }
    args+=("$1=\"${value//\"/\\\"}\"")
}
worker() {
    export "$1=$2"
    string_arg "++ray_kwargs.ray_init.runtime_env.env_vars.$1" "$2"
}

args+=(
    model_engine=megatron
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
)
string_arg data.train_files "${TRAIN_FILE}"
string_arg data.val_files "${VAL_FILE}"
args+=(
    data.image_key=images
    data.train_batch_size=32
    data.max_prompt_length=1024
    data.max_response_length=512
    data.filter_overlong_prompts=False
    data.filter_overlong_prompts_workers=null
    data.truncation=error
    data.shuffle=False
    data.validation_shuffle=False
    data.trust_remote_code=True
)
string_arg actor_rollout_ref.model.path "${MODEL_PATH}"
args+=(
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.use_fused_kernels=False
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.optim.lr_decay_style=constant
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0
    actor_rollout_ref.actor.optim.weight_decay=0.01
    actor_rollout_ref.actor.optim.clip_grad=1.0
    actor_rollout_ref.actor.optim.use_precision_aware_optimizer=True
    actor_rollout_ref.actor.optim.main_grads_dtype=bf16
    actor_rollout_ref.actor.optim.exp_avg_dtype=bf16
    actor_rollout_ref.actor.optim.exp_avg_sq_dtype=bf16
    +actor_rollout_ref.actor.megatron.override_transformer_config.apply_rope_fusion=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_csa_smla=False
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_rmsnorm=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_rope=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_swiglu=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_gmm=False
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_csa_indexer=False
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_dsa_indexer_loss=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_moe_permute=False
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_fb_overlap=False
    +actor_rollout_ref.actor.megatron.override_transformer_config.apply_dsa_kernel_fusion=False
    +actor_rollout_ref.actor.megatron.override_transformer_config.dsa_indexer_loss_coeff=0.0
    +actor_rollout_ref.actor.megatron.override_transformer_config.dsa_indexer_use_sparse_loss=False
    +actor_rollout_ref.actor.megatron.override_transformer_config.csa_dense_mode=True
    actor_rollout_ref.actor.megatron.use_remove_padding=True
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_cpu_offload=True
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_offload_fraction=1.0
    +actor_rollout_ref.actor.optim.override_optimizer_config.store_param_remainders=True
    +actor_rollout_ref.actor.optim.override_optimizer_config.overlap_cpu_optimizer_d2h_h2d=True
    +actor_rollout_ref.actor.optim.override_optimizer_config.overlap_param_gather=True
    actor_rollout_ref.actor.ppo_mini_batch_size=32
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=1536
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=0.01
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.calculate_entropy=False
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
    actor_rollout_ref.actor.megatron.use_mbridge=True
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=1
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=2
    actor_rollout_ref.actor.megatron.context_parallel_size=1
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=16
    actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=1
    actor_rollout_ref.actor.megatron.sequence_parallel=False
    actor_rollout_ref.actor.megatron.param_offload=True
    actor_rollout_ref.actor.megatron.optimizer_offload=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.seq_length=4096
    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full
    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform
    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=3072
    actor_rollout_ref.ref.use_torch_compile=False
    actor_rollout_ref.ref.megatron.use_mbridge=True
    actor_rollout_ref.ref.megatron.use_remove_padding=True
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=1
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=2
    actor_rollout_ref.ref.megatron.context_parallel_size=1
    actor_rollout_ref.ref.megatron.expert_model_parallel_size=16
    actor_rollout_ref.ref.megatron.expert_tensor_parallel_size=1
    actor_rollout_ref.ref.megatron.sequence_parallel=False
    actor_rollout_ref.ref.megatron.param_offload=True
    ++actor_rollout_ref.ref.megatron.override_transformer_config.seq_length=4096
    +actor_rollout_ref.ref.megatron.override_transformer_config.apply_rope_fusion=True
    +actor_rollout_ref.ref.megatron.override_transformer_config.use_fused_csa_smla=False
    +actor_rollout_ref.ref.megatron.override_transformer_config.use_fused_rmsnorm=True
    +actor_rollout_ref.ref.megatron.override_transformer_config.use_fused_rope=True
    +actor_rollout_ref.ref.megatron.override_transformer_config.use_fused_swiglu=True
    +actor_rollout_ref.ref.megatron.override_transformer_config.use_fused_gmm=False
    +actor_rollout_ref.ref.megatron.override_transformer_config.use_fused_csa_indexer=False
    +actor_rollout_ref.ref.megatron.override_transformer_config.use_fused_dsa_indexer_loss=True
    +actor_rollout_ref.ref.megatron.override_transformer_config.use_fused_moe_permute=False
    +actor_rollout_ref.ref.megatron.override_transformer_config.moe_fb_overlap=False
    +actor_rollout_ref.ref.megatron.override_transformer_config.apply_dsa_kernel_fusion=False
    +actor_rollout_ref.ref.megatron.override_transformer_config.dsa_indexer_loss_coeff=0.0
    +actor_rollout_ref.ref.megatron.override_transformer_config.dsa_indexer_use_sparse_loss=False
    +actor_rollout_ref.ref.megatron.override_transformer_config.csa_dense_mode=True
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.data_parallel_size=32
    actor_rollout_ref.rollout.expert_parallel_size=32
    actor_rollout_ref.rollout.n=8
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.top_p=1.0
    actor_rollout_ref.rollout.top_k=-1
    actor_rollout_ref.rollout.gpu_memory_utilization=0.50
    +actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype=bfloat16
    actor_rollout_ref.rollout.max_model_len=4096
    actor_rollout_ref.rollout.max_num_seqs=8
    actor_rollout_ref.rollout.max_num_batched_tokens=4096
    actor_rollout_ref.rollout.enable_chunked_prefill=False
    actor_rollout_ref.rollout.enable_prefix_caching=True
    actor_rollout_ref.rollout.enforce_eager=False
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.load_format=safetensors
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=1536
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_encoder_tp_mode=data
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[1,2,4,8]'
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.max_cudagraph_capture_size=8
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.enabled=True
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0
    +actor_rollout_ref.rollout.engine_kwargs.vllm.tokenizer_mode=deepseek_v4
    +actor_rollout_ref.rollout.engine_kwargs.vllm.block_size=128
    'trainer.logger=["console"]'
    trainer.project_name=verl_deepseek_v4_ie2
    trainer.experiment_name=geo3k-full-bs32n8-p1024r512-thd-r3-100step
    trainer.nnodes=4
    trainer.n_gpus_per_node=8
    trainer.balance_batch=False
    trainer.val_before_train=False
)
string_arg trainer.rollout_data_dir "${OUTPUT_ROOT}/rollout-text"
args+=(
    trainer.resume_mode=disable
    trainer.save_freq=-1
    trainer.max_actor_ckpt_to_keep=1
    trainer.max_critic_ckpt_to_keep=1
    trainer.test_freq=10
    trainer.total_epochs=4
    "trainer.total_training_steps=${TRAINING_STEPS}"
)
string_arg trainer.default_local_dir "${OUTPUT_ROOT}/checkpoints"
args+=(
    trainer.device=npu
    trainer.v1.sampler.sync_refill_failed_groups=True
    transfer_queue.backend.SimpleStorage.num_data_storage_units=8
)
worker ASCEND_RT_VISIBLE_DEVICES "0,1,2,3,4,5,6,7"
worker PYTHONPATH "${LEGACY_PYTHONPATH}"
worker OMP_NUM_THREADS "2"
worker PYTHONHASHSEED "0"
worker TOKENIZERS_PARALLELISM "true"
worker TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT "600"
worker TQ_NUM_THREADS "8"
worker VERL_USE_MEGATRON_ADAPTOR "enabled"
worker VLLM_DISABLE_COMPILE_CACHE "1"
worker CUDA_DEVICE_MAX_CONNECTIONS "1"
worker KIMI_TRAIN_USE_PARTITION_INVARIANT_KDA_FORWARD "0"
worker KIMI_FUSED_KDA_BACKEND "ascend_triton"
worker KIMI_VLLM_USE_PARTITION_INVARIANT_KDA "0"
worker KIMI_VLLM_USE_TRAINING_CAUSAL_CONV1D "0"
worker KIMI_KDA_OPROJ_FP32_REDUCE "0"
worker VERL_FAIL_ON_NONFINITE_GRAD "1"
worker KIMI_RUN_TOKEN "${RUN_TOKEN}"
worker DSV4_FORCE_MOE_ALLTOALL "0"
worker SMLA_VALIDATE "0"
worker SMLA_DISABLE_ORI_SPARSE "0"
worker SMLA_DENSE_CMP_IDX "1"
worker DSV4_IE2_VISION_OVERLAY "0"
worker DSV4_IE2_DSPARK_OVERLAY "0"
worker ASCEND_LAUNCH_BLOCKING "0"
worker PYTORCH_NPU_ALLOC_CONF "expandable_segments:True"
worker DSV4_A2A_PAD "0"
worker DSV4_A2A_LIST "0"
worker ASCEND_GLOBAL_LOG_LEVEL "3"
worker VLLM_RANDOMIZE_DP_DUMMY_INPUTS "0"
worker HCCL_SOCKET_IFNAME "${COMM_IFACE}"
worker GLOO_SOCKET_IFNAME "${COMM_IFACE}"
worker HCCL_HOST_SOCKET_PORT_RANGE "auto"
worker HCCL_NPU_SOCKET_PORT_RANGE "auto"
worker HCCL_CONNECT_TIMEOUT "7200"
worker HCCL_EXEC_TIMEOUT "17340"
worker HCCL_BUFFSIZE "1024"
worker VERL_USE_EXTERNAL_MODULES "${BRIDGE_MODULES}"
worker MINDSPEED_BRIDGE_AUTOREG_MODE "strict"
worker DSV4_VISION_RL "1"
worker DSV4_TID2EID_CKPT "${MODEL_PATH}"
string_arg ++ray_kwargs.ray_init.address "${RAY_ADDRESS}"
args+=(
    ++actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_gmm=True
    ++actor_rollout_ref.ref.megatron.override_transformer_config.use_fused_gmm=True
    ++actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_moe_permute=True
    ++actor_rollout_ref.ref.megatron.override_transformer_config.use_fused_moe_permute=True
    ++actor_rollout_ref.actor.megatron.forward_only=False
    ++actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_csa_smla=True
    ++actor_rollout_ref.ref.megatron.override_transformer_config.use_fused_csa_smla=True
)
worker DSV4_ALIGN_SMLA_FORWARD "1"
worker DSV4_ALIGN_MHC_FP32 "1"
worker DSV4_ALIGN_HC_POST "1"
worker DSV4_ALIGN_ROPE_FP32 "0"
worker DSV4_ALIGN_SWA_YARN "1"
worker DSV4_ALIGN_MOE_COMBINE "0"
worker DSV4_ALIGN_SHARED_SWIGLU "0"
worker DSV4_HC_POST_LIBRARY "${HC_POST_LIBRARY}"
worker MEGATRON_CONFIG_LOCK_DIR "${OUTPUT_ROOT}/runtime/config-locks"
worker HF_HOME "${OUTPUT_ROOT}/runtime/hf"
worker TMPDIR "/tmp"
worker VLLM_RPC_BASE_PATH "/tmp"
args+=(++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.mode=0)
worker DSV4_ALIGN_ROUTER_MATH "1"
worker DSV4_ALIGN_HC_HEAD "1"
worker DSV4_ALIGN_LOGSOFTMAX "1"
worker DSV4_SELECTED_ONLY "1"
args+=(
    'global_profiler.steps=[]'
    actor_rollout_ref.actor.profiler.enable=False
    actor_rollout_ref.rollout.profiler.enable=False
)
worker PYTHONDONTWRITEBYTECODE "1"
worker TORCH_EXTENSIONS_DIR "${EXTENSIONS_DIR}"
worker DSV4_GLOO_SERIALIZE "1"
worker DSV4_DISABLE_GLOO_PG "0"
args+=(
    actor_rollout_ref.rollout.checkpoint_engine.backend=nccl
    actor_rollout_ref.actor.megatron.use_dist_checkpointing=False
)
worker TRITON_CACHE_DIR "${OUTPUT_ROOT}/triton"
string_arg ++actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.ascend_log_path "${OUTPUT_ROOT}/ascend-logs"
worker DSV4_ASCEND_LOG_DIR "${OUTPUT_ROOT}/ascend-logs"
args+=(
    actor_rollout_ref.actor.megatron.router_replay.mode=R3
    actor_rollout_ref.rollout.enable_rollout_routing_replay=True
    ++actor_rollout_ref.actor.megatron.override_transformer_config.mtp_num_layers=0
    ++actor_rollout_ref.ref.megatron.override_transformer_config.mtp_num_layers=0
)
worker VLLM_USE_V2_MODEL_RUNNER "1"
string_arg hydra.run.dir "${OUTPUT_ROOT}/hydra"

if [[ $mode == --example || $mode == --dry-run ]]; then
    python -c 'import json, sys; print(json.dumps([sys.executable, *sys.argv[1:]], indent=2))' "${args[@]}"
    exit 0
fi

python - "$mode" <<'PY'
import ipaddress
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

def check_files(values):
    model = Path(values["MODEL_PATH"])
    cfg = json.loads((model / "config.json").read_text())
    if (cfg.get("num_hidden_layers"), cfg.get("n_routed_experts")) != (43, 256):
        raise ValueError("Expected the complete 43-layer, 256-expert BF16 checkpoint")
    index = json.loads((model / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if len(shards) != 48 or not all((model / shard).is_file() for shard in shards):
        raise ValueError("Expected all 48 checkpoint shards")
    for path in [Path(values[key]) for key in ("TRAIN_FILE", "VAL_FILE", "HC_POST_LIBRARY")] + [
        model / "processor_config.json",
        Path(values["VERL_DIR"]) / "verl/trainer/main_ppo.py",
    ]:
        if not path.is_file():
            raise ValueError(f"Missing file: {path}")
    if not Path(values["EXTENSIONS_DIR"]).is_dir():
        raise ValueError("EXTENSIONS_DIR must be a dedicated copy of the legacy extension cache")


def check_cluster(address):
    import ray

    head, port = address.rsplit(":", 1)
    head = str(ipaddress.IPv4Address(head))
    if not 1 <= int(port) <= 65535:
        raise ValueError("Invalid Ray head port")
    nodes = [str(ipaddress.IPv4Address(ip.strip())) for ip in os.environ["RAY_NODE_IPS"].split(",")]
    if len(nodes) != 4 or len(set(nodes)) != 4 or head not in nodes:
        raise ValueError("RAY_NODE_IPS must contain the four distinct Ray addresses, including the head")
    try:
        ray.init(address=address, log_to_driver=False)
        resources = {
            node["NodeManagerAddress"]: node["Resources"].get("NPU", 0) for node in ray.nodes() if node["Alive"]
        }
        if resources != dict.fromkeys(nodes, 8):
            raise ValueError(f"Expected exactly four Ray nodes with eight NPUs each, found {resources}")
    finally:
        ray.shutdown()


check_files(os.environ)
if version("torch-npu") != "2.10.0.post7":
    sys.exit("Expected torch-npu 2.10.0.post7")
if sys.argv[1] == "--launch":
    check_cluster(os.environ["RAY_ADDRESS"])
PY

if [[ $mode == --launch ]]; then
    mkdir -p -- "$(dirname -- "$OUTPUT_ROOT")"
    mkdir -- "$OUTPUT_ROOT"
fi
mkdir -p -- "$OUTPUT_ROOT"/{rollout-text,checkpoints,runtime/config-locks,runtime/hf,cache,ray-data,triton,ascend-logs}
cd -- "$VERL_DIR"
if [[ $mode == --check-config ]]; then
    python "${args[@]}" --cfg job
else
    exec python "${args[@]}" >"$OUTPUT_ROOT/console.log" 2>&1
fi
