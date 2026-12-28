"""Load the pinned verl planning functions without importing worker backends."""

from functools import lru_cache
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


@lru_cache(maxsize=2)
def engine_module(name):
    """Import a standalone engine utility from the installed verl checkout."""
    import verl

    if name not in ("utils", "fsdp.kimi_packed_weights"):
        raise ValueError(f"unsupported verl planning module: {name}")
    module_name = f"verl.workers.engine.{name}"
    try:
        return import_module(module_name)
    except ModuleNotFoundError as error:
        # engine.__init__ registers all backends, including optional ones
        # such as PEFT. Both leaf files have only absolute imports.
        filename = Path(verl.__file__).parent / "workers" / "engine" / (name.replace(".", "/") + ".py")
        if (error.name or "").startswith("verl") or not filename.is_file():
            raise
        spec = spec_from_file_location(module_name, filename)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
