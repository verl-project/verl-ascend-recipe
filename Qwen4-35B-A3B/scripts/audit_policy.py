"""Reconstruct actor witnesses and compare each published BF16 sample with all rollout workers."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import torch


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def assemble(shards, name):
    if {d["rank"] for d in shards} != set(range(8)) or len(shards) != 8:
        raise ValueError("Expected exactly eight actor weight records")
    by_rank = {d["rank"]: d for d in shards}
    layout = shards[0]["layout"][name]
    shape = layout["global_shape"]
    weights = [d["weights"][name] for d in shards]
    if all(list(t.shape) == shape for t in weights):
        if not all(torch.equal(weights[0], t) for t in weights):
            raise ValueError(f"Replicated actor weights disagree for {name}")
        return weights[0]
    placements = [p for p in layout["placements"] if p not in {"R", "Replicate()"}]
    if len(placements) != 1:
        raise ValueError(f"Unhandled FSDP layout: {layout}")
    match = re.fullmatch(r"(?:S\((\d+)\)|Shard\(dim=(\d+)\))", placements[0])
    if not match or len(layout["mesh_ranks"] or []) != 8:
        raise ValueError(f"Unhandled FSDP placement: {layout}")
    axis = int(match.group(1) or match.group(2))
    complete = torch.cat([by_rank[r]["weights"][name] for r in layout["mesh_ranks"]], axis)
    if list(complete.shape) != shape:
        raise ValueError(f"Shards do not cover the logical tensor: {name}")
    return complete


def audit(root, steps=2):
    groups = defaultdict(list)
    for path in root.glob("*.pt"):
        phase, seq, _, _ = path.stem.rsplit("-", 3)
        groups[(phase, int(seq))].append(path)

    def load_group(phase, seq):
        return [torch.load(path, map_location="cpu", weights_only=True) for path in groups[(phase, seq)]]

    names = ("hc_norm", "input_mix_weight_up")
    versions = []
    previous = None
    for version in range(steps + 1):
        sources = load_group("actor_before", 0) if version == 0 else load_group("actor_after", version - 1)
        actor = {n: assemble(sources, n) for n in names}
        actor_hash = {n: digest(t) for n, t in actor.items()}
        replicas = load_group("rollout", version)
        replica_pids = {r["pid"] for r in replicas}
        if len(replica_pids) != 8 or len(replicas) != 8:
            raise ValueError(f"Expected 8 rollout worker records at publication {version}")
        if any(r["gamma_matches_current_weight"] is not True for r in replicas):
            raise ValueError(f"Derived TextGR gamma is absent or stale at publication {version}")
        bad_workers = {
            n: sum(
                (r.get("digests") or {}).get(n, "") != actor_hash[n]
                if n not in r["weights"]
                else not torch.equal(actor[n], r["weights"][n])
                for r in replicas
            )
            for n in names
        }
        changed = {n: int((actor[n] != previous[n]).sum()) for n in names} if previous else None
        versions.append(
            dict(
                version=version,
                worker_pids=sorted(replica_pids),
                actor_sha256=actor_hash,
                differing_workers_vs_actor=bad_workers,
                changed_since_previous=changed,
            )
        )
        previous = actor
    changed_updates = [v["version"] for v in versions[1:] if sum(v["changed_since_previous"].values()) > 0]
    passed = all(sum(v["differing_workers_vs_actor"].values()) == 0 for v in versions) and {1, 2}.issubset(
        changed_updates
    )
    return dict(passed=passed, publications=len(versions), changed_updates=changed_updates, versions=versions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=2)
    args = parser.parse_args()
    result = audit(args.evidence / "policy", args.steps)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"POLICY_SYNC_PASS={result['passed']}")

    if not result["passed"]:
        raise SystemExit(1)
