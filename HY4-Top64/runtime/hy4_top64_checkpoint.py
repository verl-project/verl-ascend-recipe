"""Publish synchronous per-host verl DCP shards as a single shared resume point."""

import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path

CHUNK = 16 * 1024**2


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy_local(source, target):
    source = Path(source)
    target = Path(target)
    entries = {}
    if not (source / "actor").is_dir():
        raise FileNotFoundError(f"Missing local actor shards: {source}")
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected checkpoint link: {path}")
        if not path.is_file():
            continue
        name = path.relative_to(source)
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        checksum = hashlib.sha256()
        with path.open("rb") as src, destination.open("xb") as dst:
            while block := src.read(CHUNK):
                checksum.update(block)
                dst.write(block)
            dst.flush()
            os.fsync(dst.fileno())
        entries[str(name)] = {"size": path.stat().st_size, "sha256": checksum.hexdigest()}
    return entries


def merge(copies, destination):
    destination.mkdir()
    entries = {}
    for directory, manifest in copies:
        for name, item in manifest.items():
            path = directory / name
            if path.stat().st_size != item["size"] or digest(path) != item["sha256"]:
                raise OSError(f"Shared checkpoint readback mismatch: {path}")
            if name in entries:
                if entries[name] != item:
                    raise ValueError(f"Nodes wrote different content at {name}")
                path.unlink()
                continue
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            path.rename(target)
            entries[name] = item
    return entries


def verify_layout(destination, entries):
    from torch.distributed.checkpoint import FileSystemReader

    for filename in ("data.pt", "actor/ckpt_contents.json"):
        if filename not in entries:
            raise FileNotFoundError(f"Missing {filename}")
    for role in ("model", "optimizer", "extra"):
        relative = Path("actor") / role / "dist_ckpt"
        metadata = FileSystemReader(destination / relative).read_metadata()
        entries_for_role = metadata.storage_data
        if not entries_for_role:
            raise ValueError(f"Checkpoint contains no DCP data for {role}")
        for item in entries_for_role.values():
            entry = entries.get(str(relative / item.relative_path))
            if entry is None or entry["size"] < item.offset + item.length:
                raise ValueError(f"Missing or short DCP shard for {role}: {item}")


def remove_published_local(local_step):
    candidate = Path(local_step)
    expected = (
        Path(os.environ["LOCAL_CKPT_ROOT"]) / Path(os.environ["HY4_TOP64_OUT"]).name / "checkpoints" / candidate.name
    )
    if (
        candidate != expected
        or candidate.resolve() != expected
        or not candidate.name.startswith("global_step_")
        or not candidate.name[12:].isdigit()
    ):
        raise ValueError(f"Unexpected local checkpoint path: {candidate}")
    shutil.rmtree(candidate)


def publish(local_step, step):
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    local_step = Path(local_step)
    out = Path(os.environ["HY4_TOP64_OUT"])
    shared = out / "checkpoints"
    shared.mkdir(exist_ok=True)
    final = shared / local_step.name
    if final.exists():
        raise FileExistsError(final)
    expected = set(os.environ["HY4_TOP64_NODES"].split())
    nodes = {node["NodeManagerAddress"]: node["NodeID"] for node in ray.nodes() if node["Alive"]}
    if nodes.keys() != expected:
        raise RuntimeError(f"Unexpected checkpoint writers: {list(nodes)}")

    staging = shared / f".{local_step.name}.{uuid.uuid4().hex}"
    staging.mkdir()
    scheduling = {address: NodeAffinitySchedulingStrategy(node_id, soft=False) for address, node_id in nodes.items()}
    copy = ray.remote(num_cpus=1)(copy_local)
    directories = [staging / address for address in sorted(nodes)]
    manifests = ray.get(
        [
            copy.options(scheduling_strategy=scheduling[directory.name]).remote(str(local_step), str(directory))
            for directory in directories
        ]
    )
    merged = staging / "merged"
    entries = merge(zip(directories, manifests, strict=True), merged)
    verify_layout(merged, entries)
    sync_text(merged / "files.json", json.dumps(entries, indent=2, sort_keys=True) + "\n")
    merged.rename(final)
    tracker = staging / "latest"
    sync_text(tracker, f"{step}\n")
    tracker.replace(shared / "latest_checkpointed_iteration.txt")
    for directory in directories:
        for subdirectory in sorted(directory.rglob("*"), reverse=True):
            subdirectory.rmdir()
        directory.rmdir()
    staging.rmdir()
    print(f"HY4 checkpoint published and verified: {final} ({len(entries)} files)", flush=True)
    clean = ray.remote(num_cpus=1)(remove_published_local)
    ray.get([clean.options(scheduling_strategy=strategy).remote(str(local_step)) for strategy in scheduling.values()])


def sync_text(path, text):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
