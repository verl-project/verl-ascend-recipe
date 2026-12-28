"""Resolve the patched K3 recipe without constructing workers, tokenizers or weights."""

import json
import os
from copy import deepcopy
from pathlib import Path

from ..core.validation import positive, require
from ..models.registry import get_model
from ..rl.data import batch_profiles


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
    model_type = hf["model_type"]
    adapter = get_model(model_type)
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
    require(hf["model_type"] == model_type, "model_type override must match the original HF config")
    adapter.validate(hf)
    return job, hf, ref, source, adapter


def verl_microbatches(lengths, budget):
    """Run verl's local partitioner on CPU, without weights, workers or DP collectives."""
    import torch
    from tensordict import TensorDict
    from verl.utils.seqlen_balancing import rearrange_micro_batches

    # Only the mask contributes to the workload. Never construct a token dataset.
    lengths = tuple(lengths)
    width = max(lengths)
    require(width <= budget, "trajectory exceeds the microbatch token budget")
    positions = torch.arange(width, device="cpu")
    mask = positions < torch.tensor(lengths, device="cpu")[:, None]
    batch = TensorDict(
        {"input_ids": torch.zeros((), dtype=torch.uint8, device="cpu").expand_as(mask), "attention_mask": mask},
        batch_size=[len(lengths)],
    )
    _, partitions = rearrange_micro_batches(batch, max_token_len=budget, same_micro_num_in_dp=False)
    return batch_profiles(lengths, partitions, max_tokens=budget)


def equal_length_batches(count, length, budget):
    """Dependency-free equivalent for resolved K3 snapshots with equal-length samples."""
    capacity = budget // length
    require(capacity > 0, "trajectory exceeds the microbatch token budget")
    parts = (count + capacity - 1) // capacity
    small, extra = divmod(count, parts)
    sizes = [small + 1] * extra + [small] * (parts - extra)
    # Match verl's default balanced execution order, including the first microbatch.
    return sizes[::2][::-1] + sizes[1::2]


def workload(job, hf, mesh, ref, *, use_verl):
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
            if use_verl:
                sizes = [len(group) for group in verl_microbatches([length] * count, value)]
            else:
                sizes = equal_length_batches(count, length, value)
        else:
            require(count % value == 0, f"{role} static microbatch does not divide local trajectories")
            sizes = [value] * (count // value)
        largest = max(sizes)
        return dict(
            source=f"actor_rollout_ref.{role}.{key}",
            value=value,
            count=len(sizes),
            sequences_per_batch=sizes,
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
