"""Build the CANN sequence wrapper against the same headers and ABI as the image."""

import os
import sys
from pathlib import Path

import torch_npu  # noqa: F401  Register the NPU backend before building.
from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import text_gated_residual_op_builder
from torch.utils.cpp_extension import load


def build(root):
    cfg = text_gated_residual_op_builder
    cfg.ensure_initialized()
    target = root / "runtime/q4_textgr_chunks"
    target.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MAX_JOBS", "1")
    module = load(
        name="q4_textgr_chunks",
        sources=[str(root / "scripts/q4_textgr_chunks.cpp")],
        extra_include_paths=cfg.get_absolute_paths(cfg.include_paths()),
        extra_cflags=cfg.cxx_args(),
        extra_ldflags=cfg.extra_ldflags(),
        build_directory=str(target),
        verbose=True,
    )
    print(module.__file__, flush=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
