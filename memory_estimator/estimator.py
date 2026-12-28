"""Python entry point for the colocated verl memory estimator."""

from math import isfinite

from .adapters.fsdp_turbo import reshard_planner, topology
from .adapters.verl_config import resolve, workload
from .adapters.vllm_ascend import validate_rollout
from .core.memory import GIB
from .core.validation import require
from .rl.grpo import estimate

__all__ = ["estimate_from_config"]


def gib(value):
    require(type(value) in (int, float) and isfinite(value) and value >= 0, "expected finite nonnegative GiB")
    return round(value * GIB)


def estimate_from_config(
    cfg,
    *,
    hbm_gib,
    reserve_gib=0,
    startup_free_gib=None,
    profile_extra_gib=None,
    blocks=None,
    extras=None,
    rank=None,
    rollout_vision_gib=None,
    forward_workspace_gib=None,
):
    """Estimate a patched verl DictConfig or an already resolved job mapping.

    Extra costs are keyed by stage, in GiB. A complete scenario requires an
    explicit increment (possibly zero) for every executed stage.
    """
    require(extras is None or isinstance(extras, dict), "extras must map stage names to GiB")
    try:
        job, hf, ref, source, model = resolve(cfg)
        use_verl = not isinstance(cfg, dict)
        sources = {}
        mesh = topology(job, hf, ref, use_framework=use_verl, provenance=sources)
        validate_rollout(job, hf, mesh.world)
        load = workload(job, hf, mesh, ref, use_verl=use_verl)
        target = job["actor_rollout_ref"]["rollout"]["expert_parallel_size"]
        planner, budget = reshard_planner() if use_verl and mesh.ep != target else (None, None)
        return estimate(
            job,
            hf,
            mesh,
            load,
            source,
            model=model,
            planner=planner,
            buffer_bytes=budget,
            use_framework=use_verl,
            sources=sources,
            hbm=gib(hbm_gib),
            reserve=gib(reserve_gib),
            rank=rank,
            startup=None if startup_free_gib is None else gib(startup_free_gib),
            profile=None if profile_extra_gib is None else gib(profile_extra_gib),
            blocks=blocks,
            extras={k: gib(v) for k, v in (extras or {}).items()},
            vision=None if rollout_vision_gib is None else gib(rollout_vision_gib),
            workspace=None if forward_workspace_gib is None else gib(forward_workspace_gib),
        )
    except KeyError as exc:
        raise ValueError(f"missing K3 recipe or HF field: {exc}") from exc
