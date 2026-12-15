"""Portable RL configuration, explicit resource placement. Not a verl Hydra parser."""

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

from ..config import DTYPE, Config, Model, config_from_mapping, read_config_mapping


@dataclass(frozen=True)
class Role:
    devices: tuple[int, ...]
    config: Config
    residency: str = "always"  # always | active (host parked outside active stages)
    forward_micro_batch: int = 1
    max_tokens_per_rank: int = 0  # approximate token cap for logprob/value scoring
    value_head: bool = False
    optimizer_residency: str = "follow_role"  # always | update_only | follow_role


@dataclass(frozen=True)
class Rollout:
    devices: tuple[int, ...]
    model: Model
    tp: int = 1
    pp: int = 1
    ep: int = 1  # expert sharding instead of TP for expert weights
    dtype: str = "bf16"
    kv_dtype: str = "bf16"
    block_size: int = 16
    max_num_seqs: int = 16  # per replica
    max_num_batched_tokens: int = 4096
    memory_utilization: float = 0.65
    cache_mode: str = "demand"  # demand | budget | fixed
    fixed_cache_gib: float = 0
    weight_residency: str = "always"  # always | active
    free_cache_engine: bool = True
    graph_gib: float = 0.25
    workspace_gib: float = 0.25
    backend: str = "vllm"  # label: same candidate cost model for sglang
    prefix_sharing: bool = False
    speculative_extra_tokens: int = 0
    extra_draft_weight_gib: float = 0
    extra_draft_cache_gib: float = 0
    runtime_gib: float = 0.15


@dataclass(frozen=True)
class Workload:
    prompts: int = 8
    responses_per_prompt: int = 4
    prompt_tokens: int = 512
    response_tokens: int = 512
    # optional response-length profile, repeats cyclically for generated responses
    response_lengths: tuple[int, ...] = ()
    steps: int = 2
    update_epochs: int = 1
    actor_minibatch: int = 0  # global samples (0 = all); estimate serial micro steps
    critic_minibatch: int = 0


@dataclass(frozen=True)
class Workflow:
    algorithm: str = "grpo"
    mode: str = "sync"  # sync, colocate_async, separate_async
    use_reference: bool = True
    ref_in_actor: bool = False  # caller explicitly confirms adapter-only ref sharing
    reward_type: str = "rule"  # rule, model, remote
    recompute_old_logprob: bool = True
    parameter_sync_step: int = 1
    queue_batches: int = 2  # bounded candidate controller buffer
    checkpoint_every: int = 0
    validation_every: int = 0
    initial_weight_sync: bool = True
    sync_bucket_mib: int = 64
    sync_double_buffer: bool = True
    sync_full_export: bool = False
    checkpoint_staging_mib: int = 64
    include_entropy: bool = True
    entropy_chunk_tokens: int = 0
    trajectory_dtype: str = "fp32"
    stage_durations: dict = field(default_factory=dict)  # overriding abstract stage durations
    reward_on_cpu: bool = True  # advantage/controller on host


@dataclass(frozen=True)
class Cluster:
    devices: int = 8
    capacity_gib: float = 64
    runtime_gib: float = 0.5
    reserve_overhead: float = 0.05
    alignment: int = 512


@dataclass(frozen=True)
class RLConfig:
    cluster: Cluster
    actor: Role
    rollout: Rollout
    workload: Workload = field(default_factory=Workload)
    workflow: Workflow = field(default_factory=Workflow)
    reference: Role | None = None
    critic: Role | None = None
    reward: Role | None = None

    def validate(self):
        c, w, f, r = self.cluster, self.workload, self.workflow, self.rollout

        def need(ok, msg):
            if not ok:
                raise ValueError(msg)

        need(
            c.devices > 0 and c.capacity_gib > 0 and c.runtime_gib >= 0 and c.reserve_overhead >= 0 and c.alignment > 0,
            "invalid cluster",
        )
        need(f.algorithm in ("grpo", "ppo"), "algorithm must be grpo or ppo")
        need(f.mode in ("sync", "colocate_async", "separate_async"), "invalid workflow mode")
        need(f.reward_type in ("rule", "model", "remote"), "invalid reward_type")
        need(
            all(type(v) in (int, float) and isfinite(v) and v > 0 for v in f.stage_durations.values()),
            "stage durations must be positive",
        )
        need(f.algorithm != "ppo" or self.critic is not None, "PPO requires critic")
        need(f.algorithm != "grpo" or self.critic is None, "GRPO profile excludes critic")
        need(
            not f.use_reference or f.ref_in_actor or self.reference is not None,
            "reference required; or explicit ref_in_actor",
        )
        need(
            not f.ref_in_actor or (f.use_reference and self.reference is None),
            "ref_in_actor requires use_reference and no separate reference",
        )
        need((f.reward_type == "model") == (self.reward is not None), "reward role required exactly for model reward")
        need(f.use_reference or self.reference is None, "reference present but disabled")
        need(
            all(
                type(v) is int and v > 0
                for v in (
                    w.prompts,
                    w.responses_per_prompt,
                    w.prompt_tokens,
                    w.response_tokens,
                    w.steps,
                    w.update_epochs,
                    f.parameter_sync_step,
                    f.queue_batches,
                    f.sync_bucket_mib,
                    r.tp,
                    r.pp,
                    r.ep,
                    r.block_size,
                    r.max_num_seqs,
                    r.max_num_batched_tokens,
                )
            ),
            "positive integer knobs required",
        )
        need(
            all(
                type(v) is int and v >= 0
                for v in (
                    w.actor_minibatch,
                    w.critic_minibatch,
                    f.checkpoint_every,
                    f.validation_every,
                    f.entropy_chunk_tokens,
                    f.checkpoint_staging_mib,
                    r.speculative_extra_tokens,
                )
            ),
            "nonnegative knobs",
        )
        need(
            all(type(x) is int and 0 <= x <= w.response_tokens for x in w.response_lengths), "invalid response_lengths"
        )
        need(
            r.backend in ("vllm", "sglang")
            and r.dtype in DTYPE
            and r.kv_dtype in DTYPE
            and f.trajectory_dtype in DTYPE,
            "invalid backend/dtype",
        )
        need(
            r.cache_mode in ("demand", "budget", "fixed") and r.weight_residency in ("always", "active"),
            "invalid rollout residency/cache",
        )
        need(
            0 < r.memory_utilization <= 1
            and all(
                x >= 0
                for x in (
                    r.fixed_cache_gib,
                    r.graph_gib,
                    r.workspace_gib,
                    r.extra_draft_weight_gib,
                    r.extra_draft_cache_gib,
                    r.runtime_gib,
                )
            ),
            "invalid rollout memory config",
        )
        need(r.cache_mode != "fixed" or r.fixed_cache_gib > 0, "fixed cache requires bytes")
        need(r.model.layers >= r.pp and r.model.heads % r.tp == 0, "invalid rollout PP/TP")
        need(len(r.devices) % (r.pp * r.tp) == 0 and len(r.devices) > 0, "rollout devices must divide PP*TP")
        need(r.ep in (1, r.tp), "prototype supports EP=1 or EP=TP within replica")
        need(r.ep == 1 or (r.model.experts > 0 and r.model.experts % r.ep == 0), "invalid rollout EP")

        def placement(devices):
            need(
                len(set(devices)) == len(devices) and all(type(d) is int and 0 <= d < c.devices for d in devices),
                "invalid physical device mapping",
            )

        placement(r.devices)
        for role in (self.actor, self.reference, self.critic, self.reward):
            if role is None:
                continue
            placement(role.devices)
            role.config.validate()
            need(len(role.devices) == role.config.parallel.world_size, "role devices != role world size")
            need(
                role.residency in ("always", "active")
                and role.optimizer_residency in ("always", "update_only", "follow_role")
                and role.forward_micro_batch > 0
                and role.max_tokens_per_rank >= 0,
                "invalid role residency/batch",
            )
            # config-derived workload sequence is rounded to CP size later
        need(r.model.output_head == "lm" and not self.actor.value_head, "actor and rollout require LM heads")
        need(self.critic is None or self.critic.value_head, "critic requires scalar value_head")
        need(r.model == self.actor.config.model, "rollout/actor model specs must match for synchronization")
        if f.mode == "separate_async":
            need(
                not set(r.devices).intersection(self.actor.devices),
                "separate_async requires disjoint actor/rollout pools",
            )
            need(f.queue_batches >= 2, "separate_async overlap needs at least 2 queued batches")
        if f.mode == "colocate_async":
            need(
                set(r.devices) == set(self.actor.devices),
                "colocate_async requires same actor/rollout devices in this prototype",
            )
        return self


def load_rl_config(path):
    """Load a portable RL workload and its inline or referenced training models."""
    p = Path(path)
    x = read_config_mapping(p)

    def role(name):
        obj = x.get(name)
        if obj is None:
            return None
        obj = dict(obj)
        cfg = obj.pop("config")
        cfg = config_from_mapping(read_config_mapping(p.parent / cfg) if isinstance(cfg, str) else cfg)
        obj["devices"] = tuple(obj["devices"])
        if name in ("critic", "reward"):
            obj.setdefault("value_head", True)
        return Role(config=cfg, **obj)

    ro = dict(x["rollout"])
    model = ro.pop("model", None)
    actor = role("actor")
    if actor is None:
        raise ValueError("actor role is required")
    ro["devices"] = tuple(ro["devices"])
    return RLConfig(
        Cluster(**x.get("cluster", {})),
        actor,
        Rollout(model=actor.config.model if model is None else Model(**model), **ro),
        Workload(**x.get("workload", {})),
        Workflow(**x.get("workflow", {})),
        role("reference"),
        role("critic"),
        role("reward"),
    ).validate()
