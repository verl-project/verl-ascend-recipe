"""Launch the validated full-BF16 THD/R3 four-node A5 profile."""

import argparse
import ipaddress
import json
import os
import re
import subprocess
import sys
import tempfile
import uuid
from importlib.metadata import version
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parent
WORKER_ENV = "ray_kwargs.ray_init.runtime_env.env_vars."
TORCH_NPU_VERSIONS = {"post7": "2.10.0.post7", "post4": "2.10.0.post4"}
POST4_ONLY_WORKER_ENV = {
    "DSV4_XFER_SENDER_EXPERT_FILTER",
    "DSV4_FIXED_TILE_GEMM",
    "DSV4_MHC_PRE_BLOCK",
    "DSV4_ALIGN_COMPRESSOR",
    "DSV4_COMPRESSOR_PER_REQUEST",
    "DSV4_COMPRESSOR_CHUNK",
    "DSV4_COMPRESSOR_CHUNK_CSA",
    "DSV4_ALLOW_CLAMPED_GMM",
    "DSV4_VERIFY_GMM_FORWARD_ONCE",
    "DSV4_SORT_EXPERT_COMBINE",
    "DSV4_ALIGN_MC2_COMBINE",
    "DSV4_FAST_GRAD_GEMM",
}
BASELINE_50_OVERRIDES = {
    "trainer.experiment_name": "geo3k-full-bs32n8-p1024r512-thd-r3-100step",
    "trainer.save_freq": "-1",
    "trainer.test_freq": "10",
}
INPUTS = (
    "MODEL_PATH",
    "PROCESSOR_DIR",
    "TRAIN_FILE",
    "VAL_FILE",
    "OUTPUT_ROOT",
    "EXTENSIONS_DIR",
    "HC_POST_LIBRARY",
    "LEGACY_PYTHONPATH",
    "RAY_ADDRESS",
    "COMM_IFACE",
    "VERL_DIR",
)


def plan(example=False, output_override=None, *, profile="baseline50", runtime="post7"):
    values = {key: os.environ.get(key, "") for key in INPUTS}
    if example:
        values = {key: "/legacy/" + key.lower() for key in INPUTS}
        values.update(RAY_ADDRESS="192.0.2.10:26950", COMM_IFACE="eth0")
    if output_override is not None:
        values["OUTPUT_ROOT"] = output_override
    missing = [key for key, value in values.items() if not value]
    if missing:
        raise ValueError("Missing environment variables: " + ", ".join(missing))
    for key, value in values.items():
        if not re.fullmatch(r"[A-Za-z0-9_./:-]+", value):
            raise ValueError(f"Unsupported characters in {key}")
    values["OUTPUT_ROOT"] = str(Path(values["OUTPUT_ROOT"]).resolve()) if not example else values["OUTPUT_ROOT"]
    steps = int("100" if example else os.environ.get("TRAINING_STEPS", "100"))
    if steps < 1:
        raise ValueError("TRAINING_STEPS must be positive")
    values.update(TRAINING_STEPS=str(steps), RUN_TOKEN="example-run" if example else str(uuid.uuid4()))
    lines = GRPO_OVERRIDES.strip().splitlines()
    if runtime == "post7":
        lines = [
            line for line in lines
            if line.partition("=")[0].removeprefix(f"++{WORKER_ENV}") not in POST4_ONLY_WORKER_ENV
        ]
    if profile == "baseline50":
        keys = {line.partition("=")[0] for line in lines}
        if BASELINE_50_OVERRIDES.keys() - keys:
            raise ValueError("The baseline50 profile no longer matches the embedded GRPO overrides")
        for index, line in enumerate(lines):
            key = line.partition("=")[0]
            if key in BASELINE_50_OVERRIDES:
                lines[index] = f"{key}={BASELINE_50_OVERRIDES[key]}"
    overrides = [Template(line).substitute(values) for line in lines]
    env = dict(os.environ)
    if runtime == "post7":
        for key in POST4_ONLY_WORKER_ENV:
            env.pop(key, None)
    for override in overrides:
        key, value = override.lstrip("+").split("=", 1)
        if key.startswith(WORKER_ENV):
            env[key.removeprefix(WORKER_ENV)] = json.loads(value)
    output = Path(values["OUTPUT_ROOT"])
    env.update(
        XDG_CACHE_HOME=str(output / "cache"),
        RAY_DATA_HOME=str(output / "ray-data"),
        ASCEND_PROCESS_LOG_PATH=str(output / "ascend-logs"),
    )
    args = [
        sys.executable,
        "-m",
        "verl.trainer.main_ppo",
        "--config-path=config",
        "--config-name=ppo_megatron_trainer.yaml",
        *overrides,
    ]
    return values, env, args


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
        Path(values["PROCESSOR_DIR"]) / "processor_config.json",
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


def make_run_dirs(output):
    for directory in (
        "rollout-text",
        "checkpoints",
        "runtime/config-locks",
        "runtime/hf",
        "cache",
        "ray-data",
        "triton",
        "ascend-logs",
    ):
        (output / directory).mkdir(parents=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--example", action="store_true")
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--check-config", action="store_true")
    modes.add_argument("--launch", action="store_true")
    parser.add_argument(
        "--profile",
        choices=("checkpoint", "baseline50"),
        default="baseline50",
        help="Use baseline50 for the 100-step no-checkpoint profile (historical name).",
    )
    parser.add_argument("--runtime", choices=TORCH_NPU_VERSIONS, default="post7")
    mode = parser.parse_args()
    values, env, args = plan(mode.example, profile=mode.profile, runtime=mode.runtime)
    if mode.example or mode.dry_run:
        print(json.dumps(args, indent=2))
        return 0
    check_files(values)
    expected_torch_npu = TORCH_NPU_VERSIONS[mode.runtime]
    if version("torch-npu") != expected_torch_npu:
        raise ValueError(f"The {mode.runtime} runtime requires torch-npu {expected_torch_npu}")
    if mode.check_config:
        with tempfile.TemporaryDirectory(prefix="c05-compose-") as scratch:
            values, env, args = plan(output_override=scratch, profile=mode.profile, runtime=mode.runtime)
            make_run_dirs(Path(scratch))
            return subprocess.run([*args, "--cfg", "job"], env=env, cwd=values["VERL_DIR"]).returncode
    output = Path(values["OUTPUT_ROOT"])
    if output.exists():
        raise ValueError(f"Choose a fresh output directory: {output}")
    cluster_probe = "import sys; from launch_dsv4_vision_a5_grpo import check_cluster; check_cluster(sys.argv[1])"
    subprocess.run([sys.executable, "-c", cluster_probe, values["RAY_ADDRESS"]], env=env, cwd=ROOT, check=True)
    output.mkdir(parents=True)
    make_run_dirs(output)
    with (output / "console.log").open("x", encoding="utf-8") as log:
        return subprocess.run(args, env=env, cwd=values["VERL_DIR"], stdout=log, stderr=subprocess.STDOUT).returncode


# Keep the baseline order for Hydra override application.
GRPO_OVERRIDES = """
model_engine=megatron
algorithm.adv_estimator=grpo
algorithm.use_kl_in_reward=False
data.train_files=${TRAIN_FILE}
data.val_files=${VAL_FILE}
data.image_key=images
+data.processor=${PROCESSOR_DIR}
data.train_batch_size=32
data.max_prompt_length=1024
data.max_response_length=512
data.filter_overlong_prompts=False
data.filter_overlong_prompts_workers=null
data.truncation=error
data.shuffle=False
data.validation_shuffle=False
data.trust_remote_code=True
actor_rollout_ref.model.path=${MODEL_PATH}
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
+actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_mla_rope=True
+actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_experts_glu=False
+actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_mhc_add3=True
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
actor_rollout_ref.actor.use_dynamic_bsz=False
actor_rollout_ref.actor.use_torch_compile=False
actor_rollout_ref.actor.use_kl_loss=True
actor_rollout_ref.actor.kl_loss_coef=0.01
actor_rollout_ref.actor.kl_loss_type=low_var_kl
actor_rollout_ref.actor.entropy_coeff=0
actor_rollout_ref.actor.calculate_entropy=False
actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
actor_rollout_ref.actor.megatron.use_mbridge=True
actor_rollout_ref.actor.megatron.tensor_model_parallel_size=1
actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=4
actor_rollout_ref.actor.megatron.context_parallel_size=1
actor_rollout_ref.actor.megatron.expert_model_parallel_size=8
actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=1
actor_rollout_ref.actor.megatron.sequence_parallel=False
actor_rollout_ref.actor.megatron.param_offload=True
actor_rollout_ref.actor.megatron.optimizer_offload=True
+actor_rollout_ref.actor.megatron.override_transformer_config.seq_length=4096
actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full
actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform
actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1
actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False
actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=1536
actor_rollout_ref.ref.use_torch_compile=False
actor_rollout_ref.ref.megatron.use_mbridge=True
actor_rollout_ref.ref.megatron.use_remove_padding=True
actor_rollout_ref.ref.megatron.tensor_model_parallel_size=1
actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=4
actor_rollout_ref.ref.megatron.context_parallel_size=1
actor_rollout_ref.ref.megatron.expert_model_parallel_size=8
actor_rollout_ref.ref.megatron.expert_tensor_parallel_size=1
actor_rollout_ref.ref.megatron.sequence_parallel=False
actor_rollout_ref.ref.megatron.param_offload=True
++actor_rollout_ref.ref.megatron.override_transformer_config.seq_length=4096
+actor_rollout_ref.ref.megatron.override_transformer_config.apply_rope_fusion=True
+actor_rollout_ref.ref.megatron.override_transformer_config.use_fused_csa_smla=False
+actor_rollout_ref.ref.megatron.override_transformer_config.use_fused_mla_rope=True
+actor_rollout_ref.ref.megatron.override_transformer_config.use_fused_experts_glu=False
+actor_rollout_ref.ref.megatron.override_transformer_config.use_fused_mhc_add3=True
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
actor_rollout_ref.rollout.gpu_memory_utilization=0.65
+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype=bfloat16
actor_rollout_ref.rollout.max_model_len=4096
actor_rollout_ref.rollout.max_num_seqs=8
actor_rollout_ref.rollout.max_num_batched_tokens=4096
actor_rollout_ref.rollout.enable_chunked_prefill=False
actor_rollout_ref.rollout.enable_prefix_caching=False
actor_rollout_ref.rollout.enforce_eager=False
actor_rollout_ref.rollout.free_cache_engine=True
actor_rollout_ref.rollout.load_format=safetensors
actor_rollout_ref.rollout.calculate_log_probs=True
actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False
actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=1536
+actor_rollout_ref.rollout.engine_kwargs.vllm.mm_encoder_tp_mode=data
+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY
+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[1,2,4,8]
+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.max_cudagraph_capture_size=8
+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.enabled=True
+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0
+actor_rollout_ref.rollout.engine_kwargs.vllm.tokenizer_mode=deepseek_v4
+actor_rollout_ref.rollout.engine_kwargs.vllm.block_size=128
trainer.logger=["console"]
trainer.project_name=verl_deepseek_v4_ie2
trainer.experiment_name=geo3k-full-bs64n8-p1024r512-100step-c05
trainer.nnodes=4
trainer.n_gpus_per_node=8
trainer.balance_batch=False
trainer.val_before_train=False
trainer.rollout_data_dir=${OUTPUT_ROOT}/rollout-text
trainer.resume_mode=disable
trainer.save_freq=20
trainer.max_actor_ckpt_to_keep=1
trainer.max_critic_ckpt_to_keep=1
trainer.test_freq=5
trainer.total_epochs=4
trainer.total_training_steps=${TRAINING_STEPS}
trainer.default_local_dir=${OUTPUT_ROOT}/checkpoints
trainer.device=npu
trainer.v1.sampler.sync_refill_failed_groups=True
transfer_queue.backend.SimpleStorage.num_data_storage_units=8
++ray_kwargs.ray_init.runtime_env.env_vars.ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH="${LEGACY_PYTHONPATH}"
++ray_kwargs.ray_init.runtime_env.env_vars.OMP_NUM_THREADS="2"
++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONHASHSEED="0"
++ray_kwargs.ray_init.runtime_env.env_vars.TOKENIZERS_PARALLELISM="true"
++ray_kwargs.ray_init.runtime_env.env_vars.TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT="600"
++ray_kwargs.ray_init.runtime_env.env_vars.TQ_NUM_THREADS="8"
++ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_MEGATRON_ADAPTOR="enabled"
++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_DISABLE_COMPILE_CACHE="1"
++ray_kwargs.ray_init.runtime_env.env_vars.CUDA_DEVICE_MAX_CONNECTIONS="1"
++ray_kwargs.ray_init.runtime_env.env_vars.KIMI_TRAIN_USE_PARTITION_INVARIANT_KDA_FORWARD="0"
++ray_kwargs.ray_init.runtime_env.env_vars.KIMI_FUSED_KDA_BACKEND="ascend_triton"
++ray_kwargs.ray_init.runtime_env.env_vars.KIMI_VLLM_USE_PARTITION_INVARIANT_KDA="0"
++ray_kwargs.ray_init.runtime_env.env_vars.KIMI_VLLM_USE_TRAINING_CAUSAL_CONV1D="0"
++ray_kwargs.ray_init.runtime_env.env_vars.KIMI_KDA_OPROJ_FP32_REDUCE="0"
++ray_kwargs.ray_init.runtime_env.env_vars.VERL_FAIL_ON_NONFINITE_GRAD="1"
++ray_kwargs.ray_init.runtime_env.env_vars.KIMI_RUN_TOKEN="${RUN_TOKEN}"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_FORCE_MOE_ALLTOALL="0"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_VLLM_SLEEP_LEVEL="2"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_XFER_SENDER_EXPERT_FILTER="0"
++ray_kwargs.ray_init.runtime_env.env_vars.SMLA_VALIDATE="0"
++ray_kwargs.ray_init.runtime_env.env_vars.SMLA_DISABLE_ORI_SPARSE="0"
++ray_kwargs.ray_init.runtime_env.env_vars.SMLA_DENSE_CMP_IDX="1"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_IE2_VISION_OVERLAY="0"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_IE2_DSPARK_OVERLAY="0"
++ray_kwargs.ray_init.runtime_env.env_vars.ASCEND_LAUNCH_BLOCKING="0"
++ray_kwargs.ray_init.runtime_env.env_vars.PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_A2A_PAD="0"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_A2A_LIST="0"
++ray_kwargs.ray_init.runtime_env.env_vars.ASCEND_GLOBAL_LOG_LEVEL="3"
++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_RANDOMIZE_DP_DUMMY_INPUTS="0"
++ray_kwargs.ray_init.runtime_env.env_vars.HCCL_SOCKET_IFNAME="${COMM_IFACE}"
++ray_kwargs.ray_init.runtime_env.env_vars.GLOO_SOCKET_IFNAME="${COMM_IFACE}"
++ray_kwargs.ray_init.runtime_env.env_vars.HCCL_HOST_SOCKET_PORT_RANGE="auto"
++ray_kwargs.ray_init.runtime_env.env_vars.HCCL_NPU_SOCKET_PORT_RANGE="auto"
++ray_kwargs.ray_init.runtime_env.env_vars.HCCL_CONNECT_TIMEOUT="7200"
++ray_kwargs.ray_init.runtime_env.env_vars.HCCL_EXEC_TIMEOUT="17340"
++ray_kwargs.ray_init.runtime_env.env_vars.HCCL_BUFFSIZE="1024"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_VISION_BRIDGE="1"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_TID2EID_CKPT="${MODEL_PATH}"
++ray_kwargs.ray_init.address=${RAY_ADDRESS}
++actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_gmm=True
++actor_rollout_ref.ref.megatron.override_transformer_config.use_fused_gmm=True
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_FP32_LOGPROBS="1"
++actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_moe_permute=True
++actor_rollout_ref.ref.megatron.override_transformer_config.use_fused_moe_permute=True
++actor_rollout_ref.actor.megatron.forward_only=False
++actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_csa_smla=True
++actor_rollout_ref.ref.megatron.override_transformer_config.use_fused_csa_smla=True
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_ALIGN_SMLA_FORWARD="1"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_ALIGN_MHC_FP32="1"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_ALIGN_HC_POST="1"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_ALIGN_ROPE_FP32="0"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_ALIGN_SWA_YARN="1"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_ALIGN_MOE_COMBINE="0"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_ALIGN_SHARED_SWIGLU="0"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_HC_POST_LIBRARY="${HC_POST_LIBRARY}"
++ray_kwargs.ray_init.runtime_env.env_vars.MEGATRON_CONFIG_LOCK_DIR="${OUTPUT_ROOT}/runtime/config-locks"
++ray_kwargs.ray_init.runtime_env.env_vars.HF_HOME="${OUTPUT_ROOT}/runtime/hf"
++ray_kwargs.ray_init.runtime_env.env_vars.TMPDIR="/tmp"
++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_RPC_BASE_PATH="/tmp"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_FIXED_TILE_GEMM="1"
++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.mode=0
++actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_experts_glu=True
++actor_rollout_ref.ref.megatron.override_transformer_config.use_fused_experts_glu=True
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_MHC_PRE_BLOCK="128"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_ALIGN_COMPRESSOR="1"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_COMPRESSOR_PER_REQUEST="1"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_SORT_EXPERT_COMBINE="1"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_ALIGN_ROUTER_MATH="1"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_ALIGN_MC2_COMBINE="1"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_ALIGN_HC_HEAD="1"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_ALIGN_LOGSOFTMAX="1"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_SELECTED_ONLY="1"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_COMPRESSOR_CHUNK="256"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_COMPRESSOR_CHUNK_CSA="64"
global_profiler.steps=[]
actor_rollout_ref.actor.profiler.enable=False
actor_rollout_ref.rollout.profiler.enable=False
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_ALLOW_CLAMPED_GMM="1"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_FAST_GRAD_GEMM="1"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_VERIFY_GMM_FORWARD_ONCE="1"
++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONDONTWRITEBYTECODE="1"
++ray_kwargs.ray_init.runtime_env.env_vars.TORCH_EXTENSIONS_DIR="${EXTENSIONS_DIR}"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_GLOO_SERIALIZE="1"
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_DISABLE_GLOO_PG="0"
actor_rollout_ref.rollout.checkpoint_engine.backend=nccl
actor_rollout_ref.actor.megatron.use_dist_checkpointing=True
++ray_kwargs.ray_init.runtime_env.env_vars.TRITON_CACHE_DIR="${OUTPUT_ROOT}/triton"
++actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.ascend_log_path=${OUTPUT_ROOT}/ascend-logs
++ray_kwargs.ray_init.runtime_env.env_vars.DSV4_ASCEND_LOG_DIR="${OUTPUT_ROOT}/ascend-logs"
actor_rollout_ref.actor.megatron.router_replay.mode=R3
actor_rollout_ref.rollout.enable_rollout_routing_replay=True
++actor_rollout_ref.actor.megatron.override_transformer_config.mtp_num_layers=0
++actor_rollout_ref.ref.megatron.override_transformer_config.mtp_num_layers=0
++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_V2_MODEL_RUNNER="1"
hydra.run.dir=${OUTPUT_ROOT}/hydra
"""


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
