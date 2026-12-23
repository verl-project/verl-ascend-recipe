"""Project the audited verl v1 FSDP configuration into RLConfig."""

import json
from pathlib import Path

from ...core.config import AttentionSpec, Config, Memory, Parallel, Training
from ...rl.config import Cluster, RLConfig, Role, Rollout, Workflow, Workload
from ..hf_model_parser import from_hf_config

DTYPES = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}


def dtype(value):
    return DTYPES.get(value, value)


def model_from_local(path, *, overrides=None):
    path = Path(path)
    config = json.loads((path / "config.json" if path.is_dir() else path).read_text(encoding="utf-8-sig"))
    resolved = {**(overrides or {})}
    if "attention_layers" in resolved:
        resolved["attention_layers"] = tuple(AttentionSpec(**spec) for spec in resolved["attention_layers"])
    model = config.get("text_config", config)
    declared = model.get("layer_types") or ()
    special = any(kind not in ("full_attention", "sliding_attention") for kind in declared)
    special |= any(model.get(key) for key in ("kv_lora_rank", "index_topk", "linear_key_head_dim"))
    if special and not resolved.get("attention_layers"):
        raise ValueError(f"{path}: supply explicit attention_layers for this architecture")
    if declared and not special and not resolved.get("attention_layers"):
        resolved["attention_layers"] = tuple(
            AttentionSpec(kind="swa", window=model["sliding_window"])
            if kind == "sliding_attention"
            else AttentionSpec()
            for kind in declared
        )
    return from_hf_config(model, **resolved)


def _role(options, model_options, devices, model, scoring, *, scalar=False):
    strategy = options.get("strategy", "fsdp")
    if strategy not in ("fsdp", "fsdp2", "fsdp_turbo"):
        raise ValueError(f"UNVERIFIED training strategy: {strategy}")
    fsdp = options.get("fsdp_config", options.get("engine", {}))
    turbo = fsdp.get("turbo_config", {}).get("distributed", {}) if strategy == "fsdp_turbo" else {}
    plan = turbo.get("fsdp_plan", {})
    degree = turbo.get("fully_shard_parallel_size", fsdp.get("fsdp_size", -1))
    cp = turbo.get(
        "ulysses_parallel_size",
        fsdp.get("ulysses_sequence_parallel_size", options.get("ulysses_sequence_parallel_size", 1)),
    )
    mixed = fsdp.get("mixed_precision") or {}
    compute = dtype(plan.get("param_dtype", mixed.get("param_dtype", "bf16")))
    reduce = dtype(plan.get("reduce_dtype", mixed.get("reduce_dtype", "fp32")))
    dynamic = options.get("use_dynamic_bsz", False)
    batch = options.get("ppo_micro_batch_size_per_gpu") or options.get("micro_batch_size_per_gpu")
    if batch is None and not dynamic and "ppo_micro_batch_size" in options:
        legacy = options["ppo_micro_batch_size"]
        if legacy:
            raise ValueError("use the resolved per-GPU microbatch field")
    forward_only = fsdp.get("forward_only", False)
    native = strategy in ("fsdp", "fsdp2")
    # Native FSDP2 uses per-group CPU offload for forward-only models and explicit offload_policy.
    hook_offload = strategy == "fsdp2" and (forward_only or fsdp.get("offload_policy", False))
    param_offload = fsdp.get("param_offload", False)
    optimizer_offload = fsdp.get("optimizer_offload", False)
    optimizer_residency = "always" if native else "follow_role"
    if native and optimizer_offload and not hook_offload:
        optimizer_residency = "update_only"
    storage = dtype(fsdp.get("model_dtype") or ("fp32" if native and not forward_only else compute))
    optim = options.get("optim") or {}
    torch_adam = optim.get("optimizer_impl") == "torch.optim" and optim.get("optimizer") in ("Adam", "AdamW")
    opts = Config(
        model=model,
        parallel=Parallel(
            world_size=len(devices),
            fsdp=degree if degree > 0 else len(devices),
            cp=cp,
            ep=turbo.get("expert_parallel_size", 1),
            efsdp=turbo.get("expert_fully_shard_parallel_size", 1),
            expert_uses_dense_fsdp=native,
            implementation=plan.get("fsdp_implementation", "custom") if strategy == "fsdp_turbo" else "native",
            forward_prefetch=plan.get("num_to_forward_prefetch", int(bool(fsdp.get("forward_prefetch", False)))),
            backward_prefetch=plan.get("num_to_backward_prefetch", 0),
            reshard_after_forward=fsdp.get("reshard_after_forward", True),
        ),
        training=Training(
            batch=batch or 1,
            seq=cp,
            compute_dtype=compute,
            reduce_dtype=reduce,
            storage_dtype=storage,
            optimizer_dtype=storage if native and torch_adam else "fp32",
            sync_each_microstep=not fsdp.get("use_no_sync_for_gradient_accumulation", False),
        ),
        memory=Memory(
            cpu_offload=hook_offload or (param_offload and not native),
            swap_optimizer=optimizer_offload and not native,
            recompute=model_options.get("enable_gradient_checkpointing", False),
        ),
    )
    train_cap = options.get("ppo_max_token_len_per_gpu")
    score_cap = scoring.get("log_prob_max_token_len_per_gpu") or scoring.get("forward_max_token_len_per_gpu")
    score_dynamic = scoring.get("log_prob_use_dynamic_bsz", scoring.get("use_dynamic_bsz", False))
    return Role(
        tuple(devices),
        opts,
        residency="active" if native and param_offload and not hook_offload else "always",
        optimizer_residency=optimizer_residency,
        value_head=scalar,
        forward_micro_batch=scoring.get("log_prob_micro_batch_size_per_gpu") or 1,
        dynamic_batch=dynamic,
        train_max_tokens_per_rank=(train_cap or 0) if dynamic else 0,
        forward_dynamic_batch=score_dynamic,
        max_tokens_per_rank=(score_cap or 0) if score_dynamic else 0,
        data_layout="remove_padding" if model_options.get("use_remove_padding", False) else "padded",
    )


def adapt_config(native, deployment):
    """Return estimated configuration plus an explicit coverage report."""
    serial = json.dumps(native)
    if "${" in serial or "defaults" in native:
        raise ValueError("resolve the Hydra defaults and interpolations before adapting")
    arr, trainer, data = (native[key] for key in ("actor_rollout_ref", "trainer", "data"))
    if trainer.get("use_v1", True) is False:
        raise ValueError("UNVERIFIED legacy trainer config")
    mode = trainer.get("v1", {}).get("trainer_mode", "sync")
    separate = mode == "separate_async"
    if separate and arr.get("hybrid_engine", True):
        raise ValueError("UNVERIFIED separate_async with hybrid rollout switching")
    nodes = trainer["nnodes"]
    actor_count = nodes * trainer["n_gpus_per_node"]
    if separate:
        rollout_count = arr["rollout"]["nnodes"] * arr["rollout"]["n_gpus_per_node"]
    else:
        rollout_count = actor_count
    placements = deployment.get("placements", {})
    actor_devices = tuple(placements.get("actor", range(actor_count)))
    rollout_devices = tuple(
        placements.get("rollout", range(actor_count, actor_count + rollout_count) if separate else actor_devices)
    )
    if len(actor_devices) != actor_count or len(rollout_devices) != rollout_count:
        raise ValueError("deployment rank counts disagree with verl resource pools")
    declared = [*actor_devices, *rollout_devices, *(rank for pool in placements.values() for rank in pool)]
    cluster = Cluster(**{"devices": max(declared) + 1, **deployment["cluster"]})

    def model(opts):
        name = opts["path"]
        return model_from_local(
            deployment.get("model_paths", {}).get(name, name), overrides=deployment.get("model_overrides", {}).get(name)
        )

    actor_model = model(arr["model"])
    actor = _role(arr["actor"], arr["model"], actor_devices, actor_model, arr["rollout"])
    algorithm = native["algorithm"]
    adv = algorithm["adv_estimator"]
    if adv not in ("gae", "grpo", "grpo_passk", "reinforce_plus_plus", "reinforce_plus_plus_baseline", "rloo", "remax"):
        raise ValueError(f"UNVERIFIED advantage estimator: {adv}")
    if native.get("distillation", {}).get("enabled", False):
        raise ValueError("UNVERIFIED native teacher inference placement; use the portable OPD/MOPD profile")
    ref = arr.get("ref", {})
    use_ref = algorithm.get("use_kl_in_reward", False) or arr["actor"].get("use_kl_loss", False)
    adapter_rank = arr["model"].get("lora", {}).get("rank", 0) or arr["model"].get("lora_rank", 0)
    shared_ref = use_ref and (adapter_rank > 0 or arr["model"].get("lora_adapter_path") is not None)
    reference = (
        _role(ref, arr["model"], placements.get("reference", actor_devices), actor_model, ref)
        if use_ref and not shared_ref
        else None
    )
    critic_options = native.get("critic", {})
    critic_enabled = critic_options.get("enable")
    critic = None
    if critic_enabled if critic_enabled is not None else adv == "gae":
        info = critic_options["model"]
        critic = _role(
            critic_options, info, placements.get("critic", actor_devices), model(info), critic_options, scalar=True
        )
    reward_options = native.get("reward", {}).get("reward_model", {})
    if reward_options.get("enable"):
        raise ValueError("UNVERIFIED reward inference engine placement; use the portable reward profile")
    r = arr["rollout"]
    if r.get("data_parallel_size", 1) != 1:
        raise ValueError("UNVERIFIED in-engine rollout data parallelism")
    tp = r.get("tensor_model_parallel_size", 1)
    pp = r.get("pipeline_model_parallel_size", 1)
    rollout = Rollout(
        rollout_devices,
        actor_model,
        tp=tp,
        pp=pp,
        ep=r.get("expert_parallel_size", 1),
        backend=r["name"],
        dtype=dtype(r.get("dtype", "bf16")),
        kv_dtype=dtype(deployment.get("kv_dtype", r.get("dtype", "bf16"))),
        block_size=deployment.get("block_size", 16),
        max_num_seqs=r.get("max_num_seqs", 16),
        max_num_batched_tokens=r.get("max_num_batched_tokens", 4096),
        memory_utilization=r.get("gpu_memory_utilization", 0.65),
        cache_mode="budget",
        dynamic_scheduling=True,
        prefix_sharing=r.get("enable_prefix_caching", False),
        prefill_chunk_tokens=r.get("max_num_batched_tokens", 4096) if r.get("enable_chunked_prefill", False) else 0,
        free_cache_engine=r.get("free_cache_engine", True),
        weight_residency="active" if r.get("free_cache_engine", True) and not separate else "always",
    )
    n = r.get("n", 1)
    workload = Workload(
        prompts=data["train_batch_size"],
        responses_per_prompt=n,
        prompt_tokens=data["max_prompt_length"],
        response_tokens=data["max_response_length"],
        update_epochs=arr["actor"].get("ppo_epochs", 1),
        steps=deployment.get("steps", 1),
        response_lengths=tuple(deployment.get("response_lengths", ())),
        actor_minibatch=arr["actor"]["ppo_mini_batch_size"] * n,
        critic_minibatch=critic_options.get("ppo_mini_batch_size", 0) * n if critic else 0,
    )
    checkpoint = r.get("checkpoint_engine", {})
    workflow = Workflow(
        algorithm="ppo" if critic else "grpo",
        mode=mode,
        use_reference=use_ref,
        ref_in_actor=shared_ref,
        recompute_old_logprob=not (algorithm.get("rollout_correction") or {}).get("bypass_mode", False),
        parameter_sync_step=trainer.get("v1", {}).get("separate_async", {}).get("parameter_sync_step", 1)
        if separate
        else 1,
        checkpoint_every=max(0, trainer.get("save_freq", 0)),
        validation_every=max(0, trainer.get("test_freq", 0)),
        include_entropy=bool(arr["actor"].get("calculate_entropy") or arr["actor"].get("entropy_coeff")),
        sync_bucket_mib=checkpoint.get("update_weights_bucket_megabytes", 64),
        stage_durations=deployment.get("stage_durations", {}),
    )
    return RLConfig(cluster, actor, rollout, workload, workflow, reference, critic).validate(), {
        "adv_estimator": adv,
        "trainer_mode": mode,
        "checkpoint_backend": checkpoint.get("backend", "naive"),
        "confidence": "UNVERIFIED",
        "unverified": [
            "Rank-to-physical placement without Ray inventory",
            "Initial model load and validation memory",
            "Actual request lengths, backend KV/cache allocator, and custom FSDP hook lifetimes",
            "Warmup, async producer queue and controller gen spans",
            "Kernel workspace and process-external memory",
        ],
    }
