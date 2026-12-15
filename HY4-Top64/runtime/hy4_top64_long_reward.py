"""Collect structural pairing, reward, and TP4 cold-load evidence for long GRPO."""

import json
from pathlib import Path

import torch
from hy4_top64_rl_gate import FIELDS, IDENTITY, compose, output_root, publish, save_json, validate
from top32_countbenchqa_weighted_reward import score_components


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    correct, legal, reward = score_components(solution_str, ground_truth)
    return {"score": reward, "strict_correct": int(correct), "legal_boxed": int(legal)}


def batch_directory(step):
    return output_root() / "reward-batches" / f"step-{step:06}"


def capture_rollout(batch, step, version):
    fields = tuple(name for name in FIELDS if name != "old_log_probs")
    evidence = compose(batch, step, version, fields=fields)
    publish(batch_directory(step) / "rollout.pt", lambda stream: torch.save(evidence, stream))


def audit_step(batch, step, version):
    tensors = batch.batch
    identities = batch.non_tensor_batch
    names = (
        "prompts",
        "input_ids",
        "attention_mask",
        "position_ids",
        "responses",
        "response_mask",
        "old_log_probs",
        "rollout_log_probs",
    )
    evidence = {key: tensors[key].detach().cpu() for key in names}
    evidence.update(
        trajectory_keys=[{"request_uid": str(uid)} for uid in identities["uid"]],
        rollout_observations=identities[IDENTITY],
        weight_step=version,
    )
    actor_record = {
        key: evidence[key] for key in ("trajectory_keys", "responses", "response_mask", "old_log_probs", "weight_step")
    }
    actor_record["trajectory_keys"] = [
        dict(request_uid=str(uid), candidate=int(cand), request_id=obs["request_id"])
        for uid, cand, obs in zip(identities["uid"], identities["hy4_candidate_id"], identities[IDENTITY], strict=True)
    ]
    publish(batch_directory(step) / "actor-logp.pt", lambda stream: torch.save(actor_record, stream))
    problems = validate(evidence)
    for row, obs in enumerate(identities[IDENTITY]):
        if (
            str(identities["uid"][row]) != obs["parent_uid"]
            or int(identities["hy4_candidate_id"][row]) != obs["candidate"]
        ):
            problems.append(f"candidate identity mismatch at row {row}")
    from r3_evidence import digest_ids, verify_consumption

    verify_consumption(step, "rescore")
    for row, obs in enumerate(identities[IDENTITY]):
        routes = tensors["routed_experts"][row][tensors["attention_mask"][row].bool()]
        if digest_ids(routes, len(routes) - 1) != obs["r3_sha256"]:
            problems.append(f"R3 causal route mismatch at row {row}")
    mask = evidence["response_mask"].bool()
    actor, rollout = (evidence[key][mask].double() for key in ("old_log_probs", "rollout_log_probs"))
    if actor.numel() < 2 or not torch.isfinite(actor).all() or not torch.isfinite(rollout).all():
        problems.append("Incomplete or nonfinite paired log probabilities")
    prob_actor, prob_rollout = actor.exp(), rollout.exp()
    pa, pr = prob_actor - prob_actor.mean(), prob_rollout - prob_rollout.mean()
    denom = float(pa.norm() * pr.norm())
    signed = actor - rollout
    rewards = tensors["token_level_scores"].detach().sum(-1).cpu()
    if not torch.isfinite(rewards).all():
        problems.append("Nonfinite rewards")
    groups = {}
    for uid, reward in zip(identities["uid"], rewards, strict=True):
        groups.setdefault(str(uid), []).append(float(reward))
    report = {
        "step": step,
        "weight_step": version,
        "valid_response_tokens": actor.numel(),
        "probability_pearson": float(pa.dot(pr)) / denom if denom else None,
        "signed_logp_mean": float(signed.mean()) if not problems else None,
        "logp_mae": float(signed.abs().mean()) if not problems else None,
        "strict_correct_rate": float(sum(identities["strict_correct"]) / len(rewards)),
        "legal_boxed_rate": float(sum(identities["legal_boxed"]) / len(rewards)),
        "reward_mean": float(rewards.mean()) if not problems else None,
        "nonconstant_reward_groups": sum(len(set(group)) > 1 for group in groups.values()),
        "group_reward": groups,
        "pairing_errors": problems,
    }
    from strict24 import metrics

    measured, errors = metrics(actor, rollout)
    report.update(measured)
    problems.extend(errors)
    if not errors and not (measured["probability_pearson"] > 0.99 and abs(measured["signed_logp_mean"]) < 0.01):
        problems.append("FP64 pre-optimizer threshold failed")
    save_json(output_root() / "reward-steps" / f"step-{step:06}.json", report)
    print("HY4_LONG_REWARD " + json.dumps({k: v for k, v in report.items() if k != "group_reward"}), flush=True)
    if problems:
        raise RuntimeError(f"Cannot update on structurally invalid rollout data: {problems}")


def save_cold_signature(model):
    from hy4_top32_reload_witness import snapshot
    from vllm.distributed import get_dp_group, get_tensor_model_parallel_rank

    dp, tp = get_dp_group().rank_in_group, get_tensor_model_parallel_rank()
    save_json(
        output_root() / "cold-resident" / f"dp{dp}-tp{tp}.json", {"dp_rank": dp, "rank": tp, "after": snapshot(model)}
    )


def compare_cold_signature(audit):
    def read(paths):
        rows = {}
        for path in paths:
            value = json.loads(path.read_text())
            key = value["dp_rank"], value["rank"]
            if key in rows:
                raise RuntimeError(f"Duplicate TP4 weight audit for rank {key}")
            rows[key] = value["after"]
        if set(rows) != {(dp, tp) for dp in range(8) for tp in range(4)}:
            raise RuntimeError("Incomplete TP4 cold or hot resident signatures")
        return rows

    cold, hot = read((audit.parent / "cold-resident").glob("dp*-tp*.json")), read(audit.glob("rollout-reload-*.json"))
    keys = ("dtype", "shape", "stride", "samples", "sample_sha256")
    mismatched = []
    samples = 0
    for rank, reference in cold.items():
        observed = hot[rank]
        names = reference.keys() & observed.keys()
        mismatched.extend((rank, name) for name in reference.keys() ^ observed.keys())
        mismatched.extend(
            (rank, name) for name in names if any(reference[name][key] != observed[name][key] for key in keys)
        )
        samples += len(names)
    report = {
        "baseline": "same TP4 engine cold checkpoint",
        "ranks": len(cold),
        "comparisons": samples,
        "mismatched": sorted(mismatched),
    }
    save_json(Path(audit) / "tp4-cold-hot.json", report)
    if mismatched:
        raise RuntimeError(f"TP4 first hot load differs from the cold checkpoint at {mismatched[:8]}")
    return report
