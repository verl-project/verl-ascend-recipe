"""Use the same SwiGLU weight partitions in the shared expert's first projection."""

import os
from pathlib import Path

import torch
import torch.nn.functional as F

ENABLED = (Path(os.environ.get("HY4_TOP64_OUT", ".")) / "shared-fc1-rows").is_file()
ROWS = 128
PART = 512


def project(x, w):
    if (
        x.dtype != torch.bfloat16
        or w.dtype != x.dtype
        or x.shape[-1] != 6144
        or w.shape not in ((1024, 6144), (2048, 6144))
    ):
        raise ValueError(f"Unexpected shared expert input {tuple(x.shape)} and matrix {tuple(w.shape)}")
    flat = x.reshape(-1, 6144)
    if not len(flat):
        return F.linear(x, w)
    width = w.shape[0] // 2
    gate, up = w.split(width, dim=0)
    out = x.new_empty((len(flat), 2 * width))
    for col in range(0, width, PART):
        weights = w if width == PART else torch.cat((gate[col : col + PART], up[col : col + PART]), dim=0)
        for start in range(0, len(flat), ROWS):
            b = flat[start : start + ROWS]
            n = len(b)
            if n != ROWS:
                b = F.pad(b, (0, 0, 0, ROWS - n))
            g, u = F.linear(b.contiguous(), weights)[:n].chunk(2, dim=-1)
            out[start : start + n, col : col + PART] = g
            out[start : start + n, width + col : width + col + PART] = u
    return out.view(*x.shape[:-1], 2 * width)


def install_actor(module):
    if not ENABLED or getattr(module, "_hy4_shared_fc1_installed", False):
        return
    if module.bias is not None or module.gather_output:
        raise ValueError("Expected bias-free column-parallel shared FC1")
    from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
    from nine_o_projection import NativeVJP

    native = module.forward

    def forward(x, *args, **kwargs):
        if args or kwargs:
            raise ValueError("Unexpected arguments to shared FC1")
        with torch.no_grad():
            full = gather_from_sequence_parallel_region(x, group=module.tp_group) if module.sequence_parallel else x
            y = project(full, module.weight)
        if torch.is_grad_enabled() and (x.requires_grad or module.weight.requires_grad):
            orig, bias = native(x)
            if bias is not None or orig.shape != y.shape:
                raise ValueError("Unexpected native shared FC1 output")
            y = NativeVJP.apply(orig, y)
        return y, None

    module.forward = forward
    module._hy4_shared_fc1_installed = True
