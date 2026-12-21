"""Context required by the engine when activation offload is disabled."""

import os
from contextlib import contextmanager


@contextmanager
def swapcore_batch(engine, forward_only):
    if os.environ.get("HY4_TOP64_DISABLE_ACTIVATION_OFFLOAD") != "1":
        raise RuntimeError("This four-node recipe requires activation offload to be disabled")
    yield
