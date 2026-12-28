"""Resolve the patched K3 recipe without constructing workers, tokenizers or weights."""

import json
import os
from copy import deepcopy
from pathlib import Path

from ..core.validation import positive, require
from ..models.registry import get_model
from ..rl.data import batch_profiles
from .verl_modules import engine_module

# Pinned verl's vLLMHttpServer._preprocess_engine_kwargs rejects these even
# when an override repeats the current value. Importing the server starts
# dependencies that are unavailable on CPU-only estimator hosts.
_MANAGED_ARGS = {
    "tensor_parallel_size",
    "data_parallel_size",
    "enable_expert_parallel",
    "enable_lora",
    "max_lora_rank",
    "enable_return_routed_experts",
}


def _engine_kwargs(rollout):
    options = rollout.setdefault("engine_kwargs", {})
    engine = {}
    for key, value in (options.get("vllm") or {}).items():
        if value is None:
            continue
        name = key.replace("-", "_")
        require(name not in _MANAGED_ARGS, f"engine_kwargs.vllm.{key} is managed by verl")
        require(name not in engine, f"duplicate vLLM option: {name}")
        engine[name] = value
    if rollout.get("limit_images"):
        engine["limit_mm_per_prompt"] = {"image": rollout["limit_images"]}
    options["vllm"] = engine
    return engine


def _read_hf(path):
    file = path / "config.json" if path.is_dir() else path
    require(file.is_file(), f"local HF configuration required: {file}")
    return json.loads(file.read_text(encoding="utf-8"))


def _merge(target, changes):
    """Apply nested HF overrides to a shape-only JSON config."""
    require(isinstance(changes, dict), "expected a mapping for HF overrides")
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge(target[key], value)
        else:
            target[key] = value


def _model_configs(model, engine, replay, use_verl):
    # HFModelConfig reads hf_config_path. vLLM's serve command uses model.path
    # and its own --hf-overrides. Never propagate a training-only shape change.
    require(model.get("path"), "missing local model.path for rollout")
    path = Path(model.get("hf_config_path") or model["path"]).expanduser()
    rollout_path = Path(engine.get("hf_config_path") or model["path"]).expanduser()
    hf = _read_hf(path)
    other = deepcopy(hf) if rollout_path == path else _read_hf(rollout_path)
    model_type = hf["model_type"]
    adapter = get_model(model_type)
    overrides = model.get("override_config") or {}
    overrides = overrides.get("model_config", overrides)
    _merge(hf, overrides)
    _merge(other, engine.get("hf_overrides", {}))
    require(hf["model_type"] == model_type, "model_type override must match the original HF config")
    for field in ("model_type", "text_config", "vision_config", "quantization_config"):
        require(
            hf.get(field) == other.get(field),
            f"training and rollout {field} differ; check model.path, hf_config_path and engine_kwargs.vllm.hf_overrides",
        )

    source = "config.json"
    if use_verl and "AutoConfig" in hf.get("auto_map", {}) and model.get("trust_remote_code"):
        from verl.utils.model import get_huggingface_actor_config
        from verl.workers.rollout.r3_utils import get_kimi_full_r3_topk

        config = get_huggingface_actor_config(str(path), overrides, trust_remote_code=True)
        hf = config.to_dict()
        require(hf["model_type"] == model_type, "unexpected model_type from AutoConfig")
        if replay:
            require(get_kimi_full_r3_topk(config) == hf["text_config"]["num_experts_per_token"], "R3 top-k mismatch")
        source = "verl.get_huggingface_actor_config"
    adapter.validate(hf)
    return hf, source, adapter


def _context_length(hf, use_verl):
    # The bundled shape-only example deliberately needs no tokenizer or
    # transformers code. In that case max_model_len must be explicit.
    key = "max_position_embeddings"
    if hf.get(key) is None and hf["text_config"].get(key) is None:
        return None
    if use_verl:
        from omegaconf import OmegaConf

        try:
            from verl.workers.rollout.utils import get_max_position_embeddings
        except ModuleNotFoundError as error:
            # Minimal installs can omit the HTTP server dependencies.
            if (error.name or "").startswith("verl"):
                raise
        else:
            return get_max_position_embeddings(OmegaConf.create(hf))
    return int(hf[key] if hf.get(key) is not None else hf["text_config"][key])


def _normalize_rollout(rollout, engine, hf, data, use_verl):
    # Server validation runs *before* engine_kwargs is merged into the CLI.
    context = _context_length(hf, use_verl)
    if rollout.get("max_model_len") is None:
        require(context is not None, "need max_position_embeddings when rollout.max_model_len is unset")
        rollout["max_model_len"] = context
    positive(max_model_len=rollout["max_model_len"])
    require(context is None or rollout["max_model_len"] <= context, "max_model_len exceeds HF context")
    if not rollout["enable_chunked_prefill"]:
        rollout["max_num_batched_tokens"] = max(rollout["max_num_batched_tokens"], rollout["max_model_len"])

    rollout.setdefault("prompt_length", data["max_prompt_length"])
    rollout.setdefault("response_length", data["max_response_length"])
    rollout.setdefault("enable_sleep_mode", True)
    for key in (
        "dtype",
        "max_model_len",
        "max_num_seqs",
        "enable_chunked_prefill",
        "max_num_batched_tokens",
        "enable_prefix_caching",
        "enable_sleep_mode",
        "enforce_eager",
        "gpu_memory_utilization",
    ):
        if key in engine:
            rollout[key] = engine[key]
    budget = rollout["max_num_batched_tokens"]
    positive(
        max_model_len=rollout["max_model_len"], max_num_seqs=rollout["max_num_seqs"], max_num_batched_tokens=budget
    )
    require(context is None or rollout["max_model_len"] <= context, "vLLM max_model_len exceeds HF context")
    require(budget >= rollout["max_num_seqs"], "max_num_batched_tokens must be >= max_num_seqs")
    require(
        rollout["enable_chunked_prefill"] or budget >= rollout["max_model_len"], "insufficient unchunked prefill budget"
    )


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
        from verl.trainer.ppo.utils import need_critic, need_reference_policy, need_reward_model, need_teacher_policy
        from verl.utils.config import omega_conf_to_dataclass, validate_config

        cfg = deepcopy(cfg)
        with open_dict(cfg):
            cfg.pop("estimator", None)
        OmegaConf.resolve(cfg)
        ref, critic, reward = need_reference_policy(cfg), need_critic(cfg), need_reward_model(cfg)
        validate_config(cfg, use_reference_policy=ref, use_critic=critic)
        require(not need_teacher_policy(cfg), "distillation is unsupported")
        rollout = omega_conf_to_dataclass(cfg.actor_rollout_ref.rollout)
        job = OmegaConf.to_container(cfg, resolve=True)
        # Include scalar defaults, such as enable_sleep_mode, absent from YAML.
        job["actor_rollout_ref"]["rollout"].update(
            {key: value for key, value in vars(rollout).items() if isinstance(value, (str, int, float, bool))}
        )

    root = job["actor_rollout_ref"]
    rollout = root["rollout"]
    trainer = job["trainer"]
    distillation = job.get("distillation") or {}
    require(
        job["algorithm"]["adv_estimator"] == "grpo" and not critic and not reward,
        "requires GRPO without critic or neural reward model",
    )
    require(
        root["hybrid_engine"]
        and not rollout.get("nnodes")
        and (not trainer.get("use_v1", True) or trainer.get("v1", {}).get("trainer_mode", "sync") == "sync")
        and not job.get("async_training")
        and not distillation.get("enabled", distillation.get("enable", False)),
        "requires synchronous colocated GRPO",
    )
    require(
        (rollout.get("agent") or {}).get("default_agent_loop", "single_turn_agent") == "single_turn_agent",
        "requires the single-turn agent loop",
    )
    use_verl = not isinstance(cfg, dict)
    engine = _engine_kwargs(rollout)
    hf, source, adapter = _model_configs(root["model"], engine, rollout["enable_rollout_routing_replay"], use_verl)
    _normalize_rollout(rollout, engine, hf, job["data"], use_verl)
    return job, hf, ref, source, adapter


def _verl_batches(lengths, value, dynamic):
    import torch
    from tensordict import TensorDict
    from verl.utils import tensordict_utils as tu

    # Static batching only uses the number of rows. The dynamic partitioner
    # needs an attention mask but does not read the values of input_ids.
    width = max(lengths) if dynamic else 1
    batch = TensorDict({"input_ids": torch.zeros((), device="cpu").expand(len(lengths), width)}, [len(lengths)])
    if dynamic:
        require(width <= value, "trajectory exceeds the microbatch token budget")
        batch["attention_mask"] = torch.arange(width, device="cpu") < torch.tensor(lengths, device="cpu")[:, None]
    key = "max_token_len_per_gpu" if dynamic else "micro_batch_size_per_gpu"
    tu.assign_non_tensor(batch, use_dynamic_bsz=dynamic, sp_size=1, force_group_size=1, **{key: value})
    batches, partitions = engine_module("utils").prepare_micro_batches(batch, same_micro_num_in_dp=False)
    if dynamic:
        return batch_profiles(lengths, partitions, max_tokens=value)
    return tuple((lengths[0],) * len(group) for group in batches)


def verl_microbatches(lengths, budget):
    """Run verl's local partitioner on CPU, without weights, workers or DP collectives."""
    return _verl_batches(tuple(lengths), budget, True)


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
    epochs = a.get("ppo_epochs", 1)
    prompt, response = r["prompt_length"], r["response_length"]
    positive(prompt=prompt, response=response, batch=batch, mini=mini, n=n, ppo_epochs=epochs)
    length = prompt + response
    limit = r["max_model_len"]
    require(length <= limit, "full trajectory exceeds max_model_len")
    require(mini * n % mesh.world == 0, "mini*n must be divisible by world")
    require(batch % mini == 0, "equal-length estimator does not support synthetic V1 padding samples")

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
        else:
            require(count % value == 0, f"{role} static microbatch does not divide local trajectories")
        if use_verl:
            sizes = [len(group) for group in _verl_batches((length,) * count, value, dynamic)]
        elif dynamic:
            sizes = equal_length_batches(count, length, value)
        else:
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

    def attention(role):
        model = root[role]["fsdp_config"]["turbo_config"].get("model") or {}
        impl = model.get("attn_implementation", "eager")
        require(impl in ("eager", "flash_attention_2"), f"unsupported {role} attention implementation")
        return impl

    # The patched NPU log-probability kernel promotes one chunk at a time.
    log_prob_chunk = 1024
    if use_verl:
        from inspect import signature
        from verl.utils.torch_functional import logprobs_from_logits_torch_npu

        log_prob_chunk = signature(logprobs_from_logits_torch_npu).parameters["chunk_size"].default

    return dict(
        trajectories=samples,
        batch=batch,
        mini=mini,
        n=n,
        data_prompt=data["max_prompt_length"],
        data_response=data["max_response_length"],
        prompt=prompt,
        response=response,
        step_tokens=r["max_num_batched_tokens"],
        max_num_seqs=r["max_num_seqs"],
        utilization=r["gpu_memory_utilization"],
        ppo_epochs=epochs,
        updates=batch // mini * epochs,
        local_update=local,
        batch_source="verl.prepare_micro_batches" if use_verl else "equal-length snapshot",
        micro=micro,
        length=length,
        model_len=limit,
        replicas=replicas,
        request_groups=groups,
        offered=offered,
        target_sequences=min(offered, r["max_num_seqs"]),
        chunk_tokens=chunk,
        chunk_source="worker env" if key in env else "local env" if key in os.environ else "Turbo default",
        replay=r["enable_rollout_routing_replay"],
        attention=attention("actor"),
        ref_attention=attention("ref") if ref else None,
        log_prob_chunk_tokens=log_prob_chunk,
        recompute=turbo["memory"]["recompute_plan"],
    )
