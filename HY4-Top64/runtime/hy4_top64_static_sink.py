"""Keep checkpoint FP32 sink values in the audited first IPC export."""

import json
import re
from pathlib import Path

import torch
from safetensors import safe_open

SINK_NAME = re.compile(r"model\.layers\.\d+\.self_attn\.learnable_sink_param")


def preserve_static_sink(weights, checkpoint, audit):
    root = Path(checkpoint)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    rank = torch.distributed.get_rank()
    before_exact = 0
    before_rounded = 0
    for name, value in weights:
        if SINK_NAME.fullmatch(name):
            with safe_open(root / index[name], framework="pt", device="cpu") as shard:
                source = shard.get_tensor(name)
            observed = value.detach().cpu()
            if (
                source.dtype != torch.float32
                or source.shape != observed.shape
                or observed.dtype not in (torch.float32, torch.bfloat16)
            ):
                raise ValueError(f"Unexpected static sink layout for {name}")
            if observed.dtype == torch.float32 and torch.equal(observed, source):
                before_exact += 1
            elif torch.equal(observed.float(), source.bfloat16().float()):
                before_rounded += 1
            else:
                raise ValueError(f"Static export sink differs from the checkpoint beyond BF16 rounding for {name}")
            value = source.to(device=value.device)
        yield name, value

    report = {"rank": rank, "input_already_fp32": before_exact, "input_bf16_rounded": before_rounded}
    path = Path(audit) / f"static-sink-export-rank{rank:02}.json"
    with path.open("x") as stream:
        json.dump(report, stream)
    print(f"HY4 static IPC FP32 sink {report}", flush=True)
