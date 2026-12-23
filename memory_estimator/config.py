"""Compatibility exports for the original configuration API."""

from .core.config import (
    DTYPE,
    GIB,
    AttentionSpec,
    Config,
    Hardware,
    Memory,
    Model,
    Parallel,
    Training,
    config_from_mapping,
    load_config,
    read_config_mapping,
)

__all__ = [
    "DTYPE",
    "GIB",
    "AttentionSpec",
    "Config",
    "Hardware",
    "Memory",
    "Model",
    "Parallel",
    "Training",
    "config_from_mapping",
    "load_config",
    "read_config_mapping",
]
