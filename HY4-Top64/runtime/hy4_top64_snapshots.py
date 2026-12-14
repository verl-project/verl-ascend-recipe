"""Compatibility hooks for the HY4 engine with allocator profiling disabled."""

import os

if os.environ.get("HY4_TOP64_SNAPSHOT") == "1":
    raise RuntimeError("Allocator snapshots are not supported by the long-run recipe")


def _unprofiled(method):
    return method


track_actor_initialize = track_actor_batch = track_actor_transfer = track_actor_optimizer = _unprofiled


def phase(role, label, **kwargs):
    return None


def actor_microbatch_memory(engine, batch):
    return None
