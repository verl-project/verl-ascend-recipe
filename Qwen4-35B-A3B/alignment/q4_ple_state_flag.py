"""Keep the PLE prefill operator's read-only initial-state flag on its owning stream."""

from functools import lru_cache

import torch


@lru_cache(maxsize=32)
def initial_flag(device, stream):
    with torch.inference_mode(False), torch.no_grad():
        return torch.zeros(1, device=device, dtype=torch.bool)
