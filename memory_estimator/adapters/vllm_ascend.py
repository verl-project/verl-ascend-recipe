"""Validate the rollout options assumed by the K3 recipe."""

from ..core.validation import positive, require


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
    require(
        not any((r.get("quantization") or {}).get(k) for k in ("linear", "moe", "config_file")),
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
    require(
        engine.get("mamba_cache_mode", "none") == "none"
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
            )
        ),
        "unsupported vLLM engine option",
    )
