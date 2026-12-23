"""Resolve the patched K3 recipe without constructing workers, tokenizers or weights."""

import json
import os
from copy import deepcopy
from pathlib import Path

from ..parallel.fsdp import Mesh

LAYER = "language_model.model.layers.{*}"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(**values):
    for key, value in values.items():
        require(type(value) is int and value > 0, f"{key} must be a positive integer")


def resolve(cfg):
    """Plain mappings are already resolved snapshots. Only DictConfig needs verl."""
    if isinstance(cfg, dict):
        job = deepcopy(cfg)
        alg = job["algorithm"]
        actor = job["actor_rollout_ref"]["actor"]
        ref = alg.get("use_kl_in_reward", False) or actor["use_kl_loss"]
        critic = job.get("critic", {}).get("enable")
        reward = job.get("reward", {}).get("reward_model", {}).get("enable")
    else:
        from omegaconf import OmegaConf, open_dict
        from verl.trainer.ppo.utils import need_critic, need_reference_policy, need_reward_model
        from verl.utils.config import omega_conf_to_dataclass, validate_config

        cfg = deepcopy(cfg)
        with open_dict(cfg):
            cfg.pop("estimator", None)
        OmegaConf.resolve(cfg)
        ref, critic, reward = need_reference_policy(cfg), need_critic(cfg), need_reward_model(cfg)
        validate_config(cfg, use_reference_policy=ref, use_critic=critic)
        omega_conf_to_dataclass(cfg.actor_rollout_ref.rollout)
        job = OmegaConf.to_container(cfg, resolve=True)

    root = job["actor_rollout_ref"]
    require(
        job["algorithm"]["adv_estimator"] == "grpo" and not critic and not reward,
        "requires GRPO without critic or neural reward model",
    )
    require(
        root["hybrid_engine"]
        and not root["rollout"].get("nnodes")
        and not job.get("async_training")
        and not job.get("distillation", {}).get("enable"),
        "requires synchronous colocated GRPO",
    )
    model = root["model"]
    model_path = model.get("hf_config_path") or model.get("path")
    require(model_path, "missing local model.hf_config_path or model.path")
    path = Path(model_path).expanduser()
    file = path / "config.json"
    if not file.is_file():
        raise ValueError(f"local HF configuration required: {file}")
    hf = json.loads(file.read_text(encoding="utf-8"))
    require(hf["model_type"] == "kimi_k3", "requires model_type=kimi_k3")
    overrides = model.get("override_config") or {}
    overrides = overrides.get("model_config", overrides)
    source = "config.json"
    if not isinstance(cfg, dict) and "AutoConfig" in hf.get("auto_map", {}) and model.get("trust_remote_code"):
        from verl.utils.model import get_huggingface_actor_config
        from verl.workers.rollout.r3_utils import get_kimi_full_r3_topk

        config = get_huggingface_actor_config(str(path), overrides, trust_remote_code=True)
        hf = config.to_dict()
        if root["rollout"]["enable_rollout_routing_replay"]:
            require(get_kimi_full_r3_topk(config) == hf["text_config"]["num_experts_per_token"], "R3 top-k mismatch")
        source = "verl.get_huggingface_actor_config"
    else:
        # A shape-only directory need not contain executable HF Python modules.
        def merge(target, changes):
            for key, value in changes.items():
                if isinstance(value, dict):
                    merge(target.setdefault(key, {}), value)
                else:
                    target[key] = value

        merge(hf, overrides)
    return job, hf, ref, source


def topology(job, hf, ref):
    root = job["actor_rollout_ref"]
    a, r, model = root["actor"], root["rollout"], root["model"]
    fs = a["fsdp_config"]
    turbo = fs["turbo_config"]
    d = turbo["distributed"]
    plan = d["fsdp_plan"]
    h = hf["text_config"]
    nodes, devices = job["trainer"]["nnodes"], job["trainer"]["n_gpus_per_node"]
    positive(nodes=nodes, devices=devices)
    world = nodes * devices
    ep, ef = d["expert_parallel_size"], d["expert_fully_shard_parallel_size"]
    tp, dp, target = r["tensor_model_parallel_size"], r["data_parallel_size"], r["expert_parallel_size"]
    positive(
        ep=ep, efsdp=ef, tp=tp, dp=dp, rollout_ep=target, experts=h["num_experts"], topk=h["num_experts_per_token"]
    )
    positive(
        **{
            k: h[k]
            for k in (
                "num_hidden_layers",
                "hidden_size",
                "num_attention_heads",
                "attn_res_block_size",
                "vocab_size",
                "intermediate_size",
                "moe_intermediate_size",
                "routed_expert_hidden_size",
                "num_shared_experts",
            )
        }
    )
    positive(**{k: h["linear_attn_config"][k] for k in ("head_dim", "num_heads", "short_conv_kernel_size")})
    require(
        a["strategy"] == "fsdp_turbo" and a["optim"]["optimizer"].lower() == "adamw", "requires fsdp_turbo and AdamW"
    )
    require(
        not any(
            fs.get(k)
            for k in (
                "offload_policy",
                "param_offload",
                "optimizer_offload",
                "forward_only",
                "use_no_sync_for_gradient_accumulation",
            )
        ),
        "requires resident actor shards and optimizer with per-microbatch reduction",
    )
    require(
        not any(
            model.get(k)
            for k in ("enable_gradient_checkpointing", "enable_activation_offload", "lora_rank", "use_remove_padding")
        ),
        "requires padded full-model training with Turbo recompute only",
    )
    require(
        not any(x.get("mtp", {}).get("enable") for x in (model, r)) and not r.get("multi_turn", {}).get("enable"),
        "MTP and multi-turn are unsupported",
    )
    require(
        not fs.get("qat", {}).get("enable")
        and not any((r.get("quantization") or {}).get(k) for k in ("linear", "moe", "config_file")),
        "quantization is unsupported",
    )
    require(
        all(
            x in ("bf16", "bfloat16")
            for x in (fs["model_dtype"], plan["param_dtype"], plan["reduce_dtype"], r["dtype"])
        ),
        "requires BF16 model, reduction and rollout",
    )
    require(
        d["fully_shard_parallel_size"] == ep * ef == world
        and h["num_experts"] % ep == 0
        and h["moe_intermediate_size"] % ef == 0,
        "requires world=FSDP=EP*eFSDP and divisible expert shards",
    )
    require(
        d["tensor_parallel_size"]
        == d["ulysses_parallel_size"]
        == a.get("ulysses_sequence_parallel_size", 1)
        == d.get("kvallgather_parallel_size", 1)
        == 1,
        "requires training TP1/CP1",
    )
    require(
        fs["reshard_after_forward"]
        and plan.get("fsdp_implementation", "native") == "native"
        and not plan.get("enable_lp_all_gather"),
        "requires native Turbo reshard_after_forward",
    )
    require(
        turbo["memory"]["recompute"] and LAYER in turbo["memory"]["recompute_plan"],
        "requires Turbo whole-layer recompute",
    )
    modules = plan["apply_modules"]
    expected = {LAYER + "." + x for x in ("self_attn", "mlp", "block_sparse_moe")}
    expected.update(("language_model.model.embed_tokens", "language_model.lm_head"))
    require(expected.issubset(modules) and not any(modules.values()), "unsupported FSDP wrap plan")
    packed = d["ep_plan"]
    for key in ("apply_modules", "apply_efsdp_modules"):
        require(LAYER + ".block_sparse_moe.experts" in packed[key], "requires packed experts")
    require(
        dict(packed["efsdp_shard_placements"]) == {"gate_up_proj": 2, "down_proj": 1},
        "unexpected eFSDP shard placements",
    )
    require(
        r["name"] == "vllm"
        and tp == 16
        and r["pipeline_model_parallel_size"] == 1
        and target == tp * dp
        and world % target == 0
        and h["num_experts"] % target == 0,
        "requires vLLM TP16, PP1 and EP=TP*DP dividing world and experts",
    )
    require(h["num_experts_per_token"] <= h["num_experts"], "top-k exceeds experts")
    require(
        r["free_cache_engine"] and not r["enable_prefix_caching"] and not r.get("disaggregation", {}).get("enabled"),
        "requires cache release, no prefix caching or disaggregation",
    )
    require(
        not r.get("over_sample_rate") and r["log_prob_use_dynamic_bsz"] == a["use_dynamic_bsz"],
        "requires equal actor/rollout batching without oversampling",
    )
    if ref:
        other = root["ref"]
        rd = other["fsdp_config"]["turbo_config"]["distributed"]
        require(
            other["strategy"] == "fsdp_turbo"
            and other["fsdp_config"]["model_dtype"] in ("bf16", "bfloat16")
            and all(
                rd[k] == d[k]
                for k in (
                    "fully_shard_parallel_size",
                    "expert_parallel_size",
                    "expert_fully_shard_parallel_size",
                    "ulysses_parallel_size",
                )
            ),
            "requires matching Ref mesh",
        )
    return Mesh(world, world, 1, ep, ef, 1)


def workload(job, hf, mesh, ref):
    root = job["actor_rollout_ref"]
    a, r, data = root["actor"], root["rollout"], job["data"]
    batch, mini, n = data["train_batch_size"], a["ppo_mini_batch_size"], r["n"]
    prompt, response = data["max_prompt_length"], data["max_response_length"]
    positive(prompt=prompt, response=response)
    length = prompt + response
    limit = length if r["max_model_len"] is None else r["max_model_len"]
    positive(
        batch=batch,
        mini=mini,
        n=n,
        max_model_len=limit,
        max_num_seqs=r["max_num_seqs"],
        max_num_batched_tokens=r["max_num_batched_tokens"],
    )
    require(batch % mini == 0 and mini * n % mesh.world == 0, "requires batch % mini = 0 and mini*n divisible by world")
    context = hf.get("max_position_embeddings") or hf["text_config"].get("max_position_embeddings")
    require(length <= limit and (not context or limit <= context), "check task length, max_model_len and HF context")
    require(
        r["enable_chunked_prefill"] or r["max_num_batched_tokens"] >= limit,
        "unchunked prefill requires token budget >= max_model_len",
    )

    def split(role, count):
        actor = role == "actor"
        config = root[role]
        prefix = "ppo_" if actor else "log_prob_"
        dynamic = config["use_dynamic_bsz" if actor else "log_prob_use_dynamic_bsz"]
        key = prefix + ("max_token_len_per_gpu" if dynamic else "micro_batch_size_per_gpu")
        value = config[key]
        positive(**{key: value})
        if dynamic:
            require(value >= length, f"{role}.{key} below full trajectory length")
            # Equal-length case of verl.rearrange_micro_batches.
            parts = (count * length + value - 1) // value
        else:
            require(count % value == 0, f"{role} static microbatch does not divide local trajectories")
            parts = count // value
        largest = (count + parts - 1) // parts
        return dict(
            source=f"actor_rollout_ref.{role}.{key}",
            value=value,
            count=parts,
            max_sequences=largest,
            max_tokens=largest * length,
        )

    samples = batch * n
    local = mini * n // mesh.world
    micro = {"actor": split("actor", local)}
    if (job["algorithm"].get("rollout_correction") or {}).get("bypass_mode"):
        require(r.get("calculate_log_probs"), "bypass requires rollout log probabilities")
    else:
        micro["old"] = split("rollout", samples // mesh.world)
    if ref:
        micro["ref"] = split("ref", samples // mesh.world)
    replicas = mesh.world // r["expert_parallel_size"]
    groups = replicas * r["data_parallel_size"]
    offered = (samples + groups - 1) // groups
    env = job.get("ray_kwargs", {}).get("ray_init", {}).get("runtime_env", {}).get("env_vars", {})
    key = "VERL_KIMI_MLP_CHUNK_TOKENS"
    chunk = max(0, int(env.get(key, os.getenv(key, "0"))))
    turbo = a["fsdp_config"]["turbo_config"]
    attention = turbo["model"]["attn_implementation"]
    require(attention in ("eager", "flash_attention_2"), "unsupported attention implementation")
    return dict(
        trajectories=samples,
        batch=batch,
        mini=mini,
        n=n,
        prompt=prompt,
        response=response,
        step_tokens=r["max_num_batched_tokens"],
        max_num_seqs=r["max_num_seqs"],
        utilization=r["gpu_memory_utilization"],
        updates=batch // mini,
        local_update=local,
        micro=micro,
        length=length,
        model_len=limit,
        replicas=replicas,
        request_groups=groups,
        offered=offered,
        target_sequences=min(offered, r["max_num_seqs"], r["max_num_batched_tokens"]),
        chunk_tokens=chunk,
        chunk_source="worker env" if key in env else "local env" if key in os.environ else "Turbo default",
        replay=r["enable_rollout_routing_replay"],
        attention=attention,
        recompute=turbo["memory"]["recompute_plan"],
    )
