"""Validate the rollout options assumed by the K3 recipe."""

import json
import os

from ..core.validation import positive, require


def vision_bytes(hf, r, full_vision_parameter):
    """Resolve the vision tower before applying the ViT TP fallback."""
    engine = r.get("engine_kwargs", {}).get("vllm") or {}
    limits = engine.get("limit_mm_per_prompt") or {}
    if isinstance(limits, str):
        limits = json.loads(limits)
    require(isinstance(limits, dict), "expected a mapping for limit_mm_per_prompt")
    image = limits.get("image")
    if isinstance(image, dict):
        image = image.get("count")
    if not full_vision_parameter or engine.get("language_model_only") or image == 0:
        return 0
    # vLLM's is_vit_use_data_parallel needs a live TP group. K3 passes the
    # vision head count, which forces replication when it cannot be split.
    vision = hf["vision_config"]
    heads = vision.get("vt_num_attention_heads", vision.get("num_attention_heads", 12))
    mode = engine.get("mm_encoder_tp_mode", "weights")
    require(mode in ("data", "weights"), "invalid mm_encoder_tp_mode")
    if mode == "data" or heads % r["tensor_model_parallel_size"]:
        return full_vision_parameter
    raise ValueError("provide rollout_vision_gib for a TP-sharded vision encoder")


def validate_rollout(job, hf, world):
    root = job["actor_rollout_ref"]
    a, r = root["actor"], root["rollout"]
    h = hf["text_config"]
    tp, dp, target = r["tensor_model_parallel_size"], r["data_parallel_size"], r["expert_parallel_size"]
    positive(tp=tp, dp=dp, rollout_ep=target)
    require(
        not r.get("mtp", {}).get("enable") and not r.get("multi_turn", {}).get("enable"),
        "MTP and multi-turn are unsupported",
    )
    quantization = r.get("quantization") or {}
    require(
        not hf.get("quantization_config")
        and not h.get("quantization_config")
        and isinstance(quantization, dict)
        and not any(quantization.get(k) for k in ("linear", "moe", "config_file")),
        "quantization is unsupported",
    )
    require(r["dtype"] in ("bf16", "bfloat16"), "requires BF16 rollout")
    require(
        r["name"] == "vllm"
        and tp == 16
        and r["pipeline_model_parallel_size"] == 1
        and target == tp * dp
        and world % target == 0
        and h["num_experts"] % target == 0,
        "requires vLLM TP16, PP1 and EP=TP*DP dividing world and experts",
    )
    require(
        r["free_cache_engine"] and not r["enable_prefix_caching"] and not r.get("disaggregation", {}).get("enabled"),
        "requires cache release, no prefix caching or disaggregation",
    )
    require(
        not r.get("over_sample_rate") and r["log_prob_use_dynamic_bsz"] == a["use_dynamic_bsz"],
        "requires equal actor/rollout batching without oversampling",
    )
    engine = r.get("engine_kwargs", {}).get("vllm") or {}
    require(r.get("enable_sleep_mode", True), "requires enable_sleep_mode to release weights and KV")
    # The colocated V1 trainer forces the checkpoint manager to use naive.
    if not job["trainer"].get("use_v1", True):
        require(r["checkpoint_engine"].get("backend", "naive") == "naive", "requires naive IPC weight sync")
    require(engine.get("pipeline_parallel_size", 1) == 1, "requires rollout PP1")
    env = job.get("ray_kwargs", {}).get("ray_init", {}).get("runtime_env", {}).get("env_vars", {})
    runner = env.get("VLLM_USE_V2_MODEL_RUNNER", os.getenv("VLLM_USE_V2_MODEL_RUNNER"))
    require(str(runner).lower() not in ("0", "false"), "shared KV backing requires the V2 model runner")
    require(
        all(engine.get(key, 1) == 1 for key in ("decode_context_parallel_size", "prefill_context_parallel_size")),
        "rollout context parallelism is unsupported",
    )
    require(
        engine.get("mamba_cache_mode", "none") == "none"
        and engine.get("mamba_cache_dtype", "auto") in ("auto", "bfloat16")
        and engine.get("mamba_ssm_cache_dtype", "auto") in ("auto", "float32")
        and engine.get("kv_cache_dtype", "auto") in ("auto", "bfloat16"),
        "requires BF16 cache with mamba_cache_mode=none",
    )
    require(
        not any(
            engine.get(k)
            for k in (
                "kv_offloading_size",
                "cpu_offload_gb",
                "speculative_config",
                "disable_hybrid_kv_cache_manager",
                "quantization",
                "enable_eplb",
                "kv_transfer_config",
            )
        ),
        "unsupported vLLM engine option",
    )
