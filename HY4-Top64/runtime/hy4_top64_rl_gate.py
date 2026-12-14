"""Pair independent vLLM evidence with actor logp and gate a real RL step."""

import json
import os
from collections import Counter
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

FIELDS = (
    "prompts",
    "input_ids",
    "attention_mask",
    "position_ids",
    "responses",
    "response_mask",
    "old_log_probs",
    "rollout_log_probs",
)
IDENTITY = "hy4_rollout_observation"


def output_root():
    return Path(os.environ["HY4_TOP64_RL_EVIDENCE"])


def publish(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="wb", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink()


def save_json(path, data):
    publish(path, lambda stream: stream.write((json.dumps(data, indent=2, allow_nan=False) + "\n").encode()))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def media_image(image):
    key = sha256(repr((image.mode, image.size)).encode())
    key.update(image.tobytes())
    fingerprint = key.hexdigest()
    path = output_root() / "media" / f"{fingerprint}.png"
    if not path.exists():
        try:
            publish(path, lambda stream: image.save(stream, format="PNG"))
        except FileExistsError:
            pass
    return {"pixel_sha256": fingerprint, "mode": image.mode, "size": list(image.size)}


def observation(result, sample, token_ids, logp, submission_ids, replica, weight_step, mode, images):
    return {
        "request_id": str(result.request_id),
        "replica": int(replica),
        "weight_step": weight_step,
        "engine_prompt_ids": list(result.prompt_token_ids),
        "submission_prompt_ids": list(submission_ids),
        "response_ids": list(token_ids),
        "raw_logp": list(logp),
        "images": [media_image(x) for x in images or ()],
        "scoring": {
            "mode": mode,
            "temperature": float(sample.temperature),
            "top_k": int(sample.top_k),
            "top_p": float(sample.top_p),
            "repetition_penalty": float(sample.repetition_penalty),
        },
    }


def metadata(value):
    if value is None or isinstance(value, (str, int, float, bool, bytes)):
        return value
    if isinstance(value, dict):
        return {str(key): metadata(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [metadata(item) for item in value]
    if hasattr(value, "tolist"):
        return metadata(value.tolist())
    from PIL.Image import Image

    if isinstance(value, Image):
        return {"image_ref": media_image(value)}
    raise TypeError(f"Unexpected prompt metadata type {type(value).__name__}")


def media_reference(values, known):
    if not values:
        return None
    tensors = {
        name: value.detach().cpu().contiguous()
        for name, value in sorted(values.items())
        if isinstance(value, torch.Tensor)
    }
    attributes = {name: metadata(value) for name, value in values.items() if name not in tensors}
    key = sha256()
    for name, tensor in tensors.items():
        key.update(repr((name, str(tensor.dtype), tuple(tensor.shape))).encode())
        key.update(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
    if attributes:
        key.update(repr(attributes).encode())
    fingerprint = key.hexdigest()
    if fingerprint not in known:
        known[fingerprint] = {"tensors": tensors, "attributes": attributes}
    return fingerprint


def compose(batch, step, version, *, fields=FIELDS):
    evidence = {name: batch.batch[name].detach().cpu() for name in fields}
    identities = batch.non_tensor_batch
    counts = Counter()
    keys, observations, inputs = [], [], {}
    records = identities.get(IDENTITY)
    raw_prompt = identities.get("raw_prompt")
    actor_media = identities.get("multi_modal_inputs")
    for row, (uid, info) in enumerate(zip(identities["uid"], identities["extra_info"], strict=True)):
        uid = str(uid)
        keys.append({"request_uid": uid, "candidate": counts[uid], "sample_index": str(info["index"])})
        counts[uid] += 1
        observations.append(records[row] if records is not None else None)
        keys[-1]["actor_media_ref"] = media_reference(actor_media[row], inputs) if actor_media is not None else None
        keys[-1]["raw_prompt"] = metadata(raw_prompt[row]) if raw_prompt is not None else None
    evidence.update(
        step=int(step),
        weight_step=int(version),
        trajectory_keys=keys,
        checkpoint_index_sha256=os.environ["HY4_TOP32_CHECKPOINT_INDEX_SHA256"],
        actor_multimodal_inputs=inputs,
        rollout_observations=observations,
    )
    return evidence


def validate(evidence):
    problems = []
    keys = evidence["trajectory_keys"]
    expected_prompts = int(os.environ.get("HY4_TOP64_EXPECT_PROMPTS", "4"))
    expected_candidates = int(os.environ.get("HY4_TOP64_EXPECT_N", "2"))
    if (
        len(keys) != expected_prompts * expected_candidates
        or len({key["request_uid"] for key in keys}) != expected_prompts
    ):
        problems.append(f"expected {expected_prompts} requests with {expected_candidates} responses each")
    if set(Counter(key["request_uid"] for key in keys).values()) != {expected_candidates}:
        problems.append("invalid response count by request")
    width = evidence["prompts"].shape[1]
    if not torch.equal(evidence["input_ids"][:, :width], evidence["prompts"]):
        problems.append("actor prompt differs from its input-ID prefix")
    if evidence["position_ids"].shape[-1] != evidence["input_ids"].shape[-1]:
        problems.append("position IDs do not cover actor input IDs")
    if evidence["position_ids"].shape[0] != len(keys):
        problems.append("position IDs do not cover all trajectories")
    seen = set()
    for row, item in enumerate(evidence["rollout_observations"]):
        if not isinstance(item, dict):
            problems.append(f"row {row} missing rollout observation")
            continue
        if item["request_id"] in seen:
            problems.append(f"row {row} duplicate engine request ID")
        seen.add(item["request_id"])
        if item["weight_step"] != evidence["weight_step"]:
            problems.append(f"row {row} rollout weight version mismatch")
        scoring = dict(item["scoring"])
        top_k = scoring.pop("top_k", None)
        if top_k not in (-1, 0) or scoring != {
            "mode": "raw_logprobs",
            "temperature": 1.0,
            "top_p": 1.0,
            "repetition_penalty": 1.0,
        }:
            problems.append(f"row {row} incompatible rollout scoring settings")
        mask = evidence["response_mask"][row].bool()
        prompt_mask = evidence["attention_mask"][row, :width].bool()
        if item["engine_prompt_ids"] != evidence["prompts"][row][prompt_mask].tolist():
            problems.append(f"row {row} effective prompt IDs differ")
        if item["response_ids"] != evidence["responses"][row][mask].tolist():
            problems.append(f"row {row} raw response IDs differ")
        score = evidence["rollout_log_probs"][row][mask]
        if not torch.equal(score, torch.tensor(item["raw_logp"], dtype=score.dtype)):
            problems.append(f"row {row} raw rollout scores differ after packing")
    mask = evidence["response_mask"].bool()
    for name in ("old_log_probs", "rollout_log_probs"):
        scores = evidence[name]
        if scores.dtype != torch.float32 or bool((scores[mask] > 0).any()):
            problems.append(f"{name} is not a valid FP32 logp array")
    return problems


def gate(*args, **kwargs):
    raise RuntimeError("This recipe only supports reward-long with audit_step")


def stage(step, event, **details):
    if event in {"rollout-start", "weight-sync-committed"}:
        from time import monotonic_ns, time_ns

        details.update(wall_ns=time_ns(), monotonic_ns=monotonic_ns())
    save_json(output_root() / "lifecycle" / f"{step:06}-{event}.json", {"step": step, "event": event, **details})


def synchronization_begin(version):
    lifecycle = output_root() / "lifecycle"
    stage(version, "weight-sync-start")
    pending = lifecycle / f"sync-{version:06}"
    publish(pending, lambda stream: stream.write(f"{version}\n".encode()))
    os.replace(pending, lifecycle / "active-sync")


def sync_directory(expected_version=None):
    from time import monotonic, sleep

    base = output_root() / "lifecycle"
    deadline = monotonic() + 75
    if expected_version is None:
        marker = base / "active-sync"
    else:
        marker = base / f"{expected_version:06}-weight-sync-start.json"
    while True:
        try:
            content = marker.read_text()
        except FileNotFoundError:
            if monotonic() >= deadline:
                raise
            sleep(0.2)
        else:
            break
    if expected_version is None:
        version = int(content)
    else:
        record = json.loads(content)
        if record != {"step": expected_version, "event": "weight-sync-start"}:
            raise RuntimeError(f"IPC start marker does not identify version {expected_version}: {record}")
        version = expected_version
    path = output_root() / f"weights-{version:06}"
    path.mkdir(parents=True, exist_ok=True)
    return version, path
