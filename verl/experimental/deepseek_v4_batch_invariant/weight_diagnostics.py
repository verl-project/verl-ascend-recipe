"""Read-only checkpoint sample comparisons for initial native GRPO sync diagnosis."""

import json
from pathlib import Path

import torch
from safetensors import safe_open


def inspect_initial_weights(worker):
    source = Path(worker.model_runner.model_config.model)
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    model = worker.model_runner.model
    rows = []
    skipped = []

    def compare(name, actual, key):
        if key not in index:
            skipped.append((name, key))
            return
        actual = actual.detach().reshape(-1)[:64].float().cpu().contiguous()
        with safe_open(source / index[key], framework="pt", device="cpu") as handle:
            tensor = handle.get_slice(key)
            shape = tensor.get_shape()
            selection = tuple(slice(0, min(size, 64)) if dim == 0 else slice(None) for dim, size in enumerate(shape))
            reference = tensor[selection].reshape(-1)[:64].float().contiguous()
        assert actual.shape == reference.shape, (name, actual.shape, key, reference.shape)
        rows.append(
            dict(
                name=name,
                key=key,
                count=actual.numel(),
                mismatch=int((actual.view(torch.int32) != reference.view(torch.int32)).sum()),
                max_abs=float((actual - reference).abs().max()),
                actual=actual[:6].tolist(),
                reference=reference[:6].tolist(),
            )
        )

    for name, parameter in model.named_parameters():
        key = name.removeprefix("model.")
        key = key.replace("embed_tokens.", "embed.").replace("lm_head.", "head.")
        key = key.replace(".self_attn.", ".attn.").replace(".mlp.", ".ffn.")
        key = key.replace(".input_layernorm.", ".attn_norm.").replace(".post_attention_layernorm.", ".ffn_norm.")
        key = key.replace(".gate.e_score_correction_bias", ".gate.bias")
        key = key.removesuffix("_fp32") if key.endswith(".gate.weight_fp32") else key
        if key.endswith(".attn.wo_a.weight") and parameter.ndim == 3:
            compare(name, parameter[0, :64, 0], key)
        elif key.endswith(".w13_weight") or key.endswith(".w2_weight"):
            base = key.split(".experts.")[0] + ".experts."
            # Ascend live layout is [expert, hidden, 2*intermediate] / [expert, intermediate, hidden].
            for expert in (0, parameter.shape[0] - 1):
                if key.endswith(".w13_weight"):
                    half = parameter.shape[2] // 2
                    compare(f"{name}[{expert},:64,0]", parameter[expert, :64, 0], f"{base}{expert}.w1.weight")
                    compare(f"{name}[{expert},:64,{half}]", parameter[expert, :64, half], f"{base}{expert}.w3.weight")
                else:
                    compare(f"{name}[{expert},:64,0]", parameter[expert, :64, 0], f"{base}{expert}.w2.weight")
        elif key.endswith(".shared_experts.gate_up_proj.weight"):
            base = key.removesuffix("gate_up_proj.weight")
            half = parameter.shape[0] // 2
            compare(name + "[gate]", parameter[0, :64], base + "w1.weight")
            compare(name + "[up]", parameter[half, :64], base + "w3.weight")
        else:
            key = key.replace(".shared_experts.down_proj.", ".shared_experts.w2.")
            compare(name, parameter.reshape(-1)[:64], key)
    return dict(rank=worker.rank, rows=rows, skipped=skipped)


def record_initial_sync(worker, directory):
    import os

    result = inspect_initial_weights(worker)
    result["scope"] = "Initial policy checkpoint samples only; not a full-weight or train/infer acceptance proof"
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    replica = os.environ.get("VERL_REPLICA_RANK", "0")
    (destination / f"initial-sync-replica{replica}-rank{worker.rank}.json").write_text(json.dumps(result, indent=2))
    failures = [row for row in result["rows"] if row["mismatch"]]
    print("GRPO_INITIAL_SYNC_SAMPLES", replica, worker.rank, len(result["rows"]), len(failures), flush=True)
    if failures:
        raise ValueError(f"Initial checkpoint sample mismatch after GRPO sync: {failures[:3]}")
