"""Compare selected cold checkpoint tensors against each rank's outgoing export."""

import json
from hashlib import sha256
from pathlib import Path

import torch
from safetensors import safe_open


def _digest(tensor):
    raw = tensor.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8)
    return sha256(memoryview(raw.numpy())).hexdigest()


def witness_export(weights, model_path):
    root = Path(model_path)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    selected = {f"model.layers.{layer}.self_attn.learnable_sink_param" for layer in (0, 37, 77)}
    selected.update(f"model.layers.{layer}.mlp.gate.weight" for layer in (37, 77))
    rank = torch.distributed.get_rank()
    for name, tensor in weights:
        if name in selected:
            selected.remove(name)
            with safe_open(root / index[name], framework="pt", device="cpu") as shard:
                original = shard.get_tensor(name)
            actual = _digest(tensor)
            expected = _digest(original)
            matches = actual == expected and tensor.shape == original.shape and tensor.dtype == original.dtype
            print(
                f"HY4 export witness rank={rank} name={name} device={tensor.device.type} same={matches} "
                f"export={tuple(tensor.shape)}/{tensor.dtype}/{actual} "
                f"checkpoint={tuple(original.shape)}/{original.dtype}/{expected}",
                flush=True,
            )
        yield name, tensor
    if selected:
        print(f"HY4 export witness rank={rank} missing={sorted(selected)}", flush=True)
