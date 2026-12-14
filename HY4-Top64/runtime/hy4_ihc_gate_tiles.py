"""Remove token-batch width from the shape seen by the FP32 iHC gate GEMM."""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import torch
import torch.nn.functional as F

_native = ContextVar("hy4_ihc_native_gate_dot", default=False)
# Match the earlier HY4 m08/m20 gate arithmetic on both runtimes and all widths.
ROWS = 128


@contextmanager
def native_gate():
    token = _native.set(True)
    try:
        yield
    finally:
        _native.reset(token)


def gate_dot(x, weight):
    if (
        x.ndim != 2
        or weight.shape != (8, 24576)
        or x.shape[1] != weight.shape[1]
        or x.dtype != torch.float32
        or weight.dtype != torch.float32
    ):
        raise ValueError("Unexpected iHC gate projection layout")
    if x.shape[0] == 0:
        return F.linear(x, weight)
    parts = []
    for tile in x.split(ROWS):
        rows = tile.shape[0]
        if rows < ROWS:
            tile = F.pad(tile, (0, 0, 0, ROWS - rows))
        parts.append(F.linear(tile.contiguous(), weight)[:rows])
    return torch.cat(parts) if len(parts) > 1 else parts[0]


def bind(pre, *, rollout, announce=False):
    if not (Path(os.environ["HY4_TOP64_OUT"]) / "fixed-ihc-gate-dot").is_file():
        return
    mod = pre.hc_fn
    if getattr(mod, "_hy4_fixed_gate", False):
        return
    if mod.bias is not None:
        raise ValueError("Expected an unbiased iHC gate")
    native = mod.forward
    seen = False

    def forward(x):
        nonlocal seen
        if _native.get():
            return native(x)
        result = gate_dot(x, mod.weight)
        if announce and not seen:
            print(f"HY4 fixed iHC gate dot rollout={rollout} shape={tuple(x.shape)} tile={ROWS}", flush=True)
            seen = True
        if rollout and mod.return_bias:
            return result, None
        return result

    mod.forward = forward
    mod._hy4_fixed_gate = True
