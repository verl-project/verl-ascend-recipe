"""Frozen-batch controls for late FP32 expert weights and TP4 arithmetic in the shared expert."""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

ENABLED = (Path(os.environ.get("HY4_TOP64_OUT", ".")) / "fp32-expert-combine").is_file()
_shared = ContextVar("hy4_shared_expert_tiles", default=False)


def use_shared_tiles():
    return _shared.get()


@contextmanager
def shared_tile_mode(enabled):
    previous = _shared.set(enabled)
    try:
        yield
    finally:
        _shared.reset(previous)
