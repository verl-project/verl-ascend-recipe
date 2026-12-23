"""Portable RL configuration, explicit resource placement. Not a verl Hydra parser."""

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

from ..core.config import DTYPE, Config, Model, config_from_mapping, read_config_mapping


@dataclass(frozen=True)
class Role:
    devices: tuple[int, ...]
    config: Config
    residency: str = "always"  # always | active (host parked outside active stages)
    forward_micro_batch: int = 1
    max_tokens_per_rank: int = 0  # approximate token cap for logprob/value scoring
    value_head: bool = False
    data_layout: str = "padded"  # padded | remove_padding | packing
    dynamic_batch: bool = False
    train_max_tokens_per_rank: int | None = None
    forward_dynamic_batch: bool | None = None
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
    dynamic_scheduling: bool = False
    prefill_chunk_tokens: int = 0
    prefix_cache_blocks: int = 0  # inactive blocks retained within one rollout stage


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
    prefix_paths: tuple[tuple[str, ...], ...] = ()  # full prompt block identities per prompt
    trajectory_profiles: tuple[tuple[tuple[int, int, int], ...], ...] = ()  # reply, tool tokens, wait
    teacher_routes: tuple[str, ...] = ()  # optional repeating route by sample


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
    sync_export_mode: str = "legacy"  # legacy | streaming | layered
    sync_transport: str = "device"  # device | host
    checkpoint_staging_mib: int = 64
    include_entropy: bool = True
    entropy_chunk_tokens: int = 0
    trajectory_dtype: str = "fp32"
    stage_durations: dict = field(default_factory=dict)  # overriding abstract stage durations
    reward_on_cpu: bool = True  # advantage/controller on host
    queue_low_watermark: int | None = None  # resume producing at or below this count
    partial_rollout: bool = False
    partial_replay_ticks: float = 0
    wakeup_ticks: float = 0
    sleep_ticks: float = 0
    weight_restore_groups: int = 1
    weight_restore_staging_mib: int = 0


@dataclass(frozen=True)
class Teacher:
    name: str
    role: Role
    top_k: int = 0  # sampled-token logprob when zero
    loss: str = "sampled_kl"  # sampled_kl | topk_forward_kl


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
    teachers: tuple[Teacher, ...] = ()

    def validate(self):
        c, w, f, r = self.cluster, self.workload, self.workflow, self.rollout

        def need(ok, msg):
            if not ok:
                raise ValueError(msg)

        need(
            c.devices > 0 and c.capacity_gib > 0 and c.runtime_gib >= 0 and c.reserve_overhead >= 0 and c.alignment > 0,
            "invalid cluster",
        )
        need(f.algorithm in ("grpo", "ppo", "opd", "mopd"), "invalid algorithm")
        need(f.algorithm != "opd" or len(self.teachers) == 1, "OPD requires one teacher")
        need(f.algorithm != "mopd" or len(self.teachers) >= 2, "MOPD requires multiple teachers")
        names = [teacher.name for teacher in self.teachers]
        need(all(name in names for name in w.teacher_routes), "teacher route references an unknown teacher")
        need(len(set(names)) == len(names) and all(name.isidentifier() for name in names), "invalid teacher names")
        need(
            all(
                not teacher.role.value_head
                and teacher.role.config.model.output_head == "lm"
                and teacher.role.config.model.vocab == self.actor.config.model.vocab
                and teacher.loss in ("sampled_kl", "topk_forward_kl")
                and type(teacher.top_k) is int
                and 0 <= teacher.top_k <= self.actor.config.model.vocab
                and (teacher.top_k > 0) == (teacher.loss == "topk_forward_kl")
                for teacher in self.teachers
            ),
            "distillation needs compatible vocabularies and a valid teacher loss/top-k",
        )
        need(f.mode in ("sync", "colocate_async", "separate_async"), "invalid workflow mode")
        need(f.reward_type in ("rule", "model", "remote"), "invalid reward_type")
        need(
            all(type(v) in (int, float) and isfinite(v) and v > 0 for v in f.stage_durations.values()),
            "stage durations must be positive",
        )
        need(f.algorithm != "ppo" or self.critic is not None, "PPO requires critic")
        need(f.algorithm == "ppo" or self.critic is None, "only the PPO profile uses a critic")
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
                    f.weight_restore_groups,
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
                    r.prefill_chunk_tokens,
                    r.prefix_cache_blocks,
                    f.weight_restore_staging_mib,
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
        need(
            not (r.prefill_chunk_tokens or r.prefix_cache_blocks or w.prefix_paths or w.trajectory_profiles)
            or r.dynamic_scheduling,
            "chunked prefill, prefix paths and agent trajectories require dynamic_scheduling",
        )
        need(
            (not (w.prefix_paths or r.prefix_cache_blocks) or r.prefix_sharing)
            and (not w.prefix_paths or len(w.prefix_paths) == w.prompts)
            and all(
                len(path) <= w.prompt_tokens // r.block_size and all(isinstance(x, str) for x in path)
                for path in w.prefix_paths
            ),
            "prefix paths require sharing and one path of full blocks per prompt",
        )
        need(
            all(
                profile
                and all(len(turn) == 3 and all(type(value) is int and value >= 0 for value in turn) for turn in profile)
                for profile in w.trajectory_profiles
            ),
            "trajectory profiles must contain (reply tokens, tool tokens, wait ticks) turns",
        )
        need(
            all(
                type(value) in (int, float) and isfinite(value) and value >= 0
                for value in (f.wakeup_ticks, f.sleep_ticks, f.partial_replay_ticks)
            ),
            "invalid sleep/wakeup duration",
        )
        need(
            f.sync_export_mode in ("legacy", "streaming", "layered") and f.sync_transport in ("device", "host"),
            "invalid checkpoint sync configuration",
        )
        need(not f.sync_full_export or f.sync_export_mode == "legacy", "sync_full_export is only used in legacy mode")
        need(not f.partial_replay_ticks or f.partial_rollout, "partial replay requires partial rollout")
        need(
            not (f.partial_rollout or f.queue_low_watermark is not None) or f.mode == "separate_async",
            "partial rollout and watermarks require separate_async",
        )
        need(
            f.queue_low_watermark is None
            or type(f.queue_low_watermark) is int
            and 0 <= f.queue_low_watermark < f.queue_batches,
            "queue low watermark must be below queue_batches",
        )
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
        for role in (self.actor, self.reference, self.critic, self.reward, *(t.role for t in self.teachers)):
            if role is None:
                continue
            placement(role.devices)
            role.config.validate()
            need(len(role.devices) == role.config.parallel.world_size, "role devices != role world size")
            need(
                role.residency in ("always", "active")
                and role.optimizer_residency in ("always", "update_only", "follow_role")
                and role.forward_micro_batch > 0
                and role.max_tokens_per_rank >= 0
                and role.data_layout in ("padded", "remove_padding", "packing")
                and (role.train_max_tokens_per_rank is None or role.train_max_tokens_per_rank >= 0)
                and (
                    not role.dynamic_batch
                    or (
                        role.max_tokens_per_rank
                        if role.train_max_tokens_per_rank is None
                        else role.train_max_tokens_per_rank
                    )
                    > 0
                )
                and (not role.forward_dynamic_batch or role.max_tokens_per_rank > 0),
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

    def role(name, obj):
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
    actor = role("actor", x.get("actor"))
    if actor is None:
        raise ValueError("actor role is required")
    ro["devices"] = tuple(ro["devices"])
    return RLConfig(
        Cluster(**x.get("cluster", {})),
        actor,
        Rollout(model=actor.config.model if model is None else Model(**model), **ro),
        Workload(**x.get("workload", {})),
        Workflow(**x.get("workflow", {})),
        role("reference", x.get("reference")),
        role("critic", x.get("critic")),
        role("reward", x.get("reward")),
        tuple(
            Teacher(item["name"], role("teacher", item["role"]), item.get("top_k", 0), item.get("loss", "sampled_kl"))
            for item in x.get("teachers", ())
        ),
    ).validate()
