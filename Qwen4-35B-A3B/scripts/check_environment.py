"""Check versions, extension availability and the source that each worker will import."""

import argparse
import importlib
from importlib.metadata import version
from pathlib import Path

REQUIRED = {
    "torch": "2.13.0+cpu",
    "torch-npu": "2.13.0.post1",
    "transformers": "5.26.0",
}
OBSERVED = {
    "flash-linear-attention-npu-a5": "26.11.0.dev20261210+f7a61ae",
    "cann-ops-transformer": "1.0.0",
    "triton-ascend": "3.6.0.post2",
    "ray": "2.48.0",
    "TransferQueue": "0.1.12",
    "datasets": "5.2.0",
    "torchdata": "0.11.0",
    "tensordict": "0.10.0",
    "hydra-core": "1.3.8",
    "meteorjson": "3.13.0",
}


def check(root):
    for name, expected in {**REQUIRED, **OBSERVED}.items():
        actual = version(name)
        print(name, actual, "OK" if actual == expected else f"tested with {expected}")
        if name in REQUIRED and actual != expected:
            raise RuntimeError(f"Unexpected {name} version {actual}, expected {expected}")
    for module, subdir in (
        ("verl", "verl"),
        ("fsdp_turbo", "FSDPTurbo"),
        ("vllm", "vllm"),
        ("vllm_ascend", "vllm-ascend"),
        ("mindspeed_ops.api.triton.utils", "MindSpeed-Ops"),
    ):
        source = Path(importlib.import_module(module).__file__).resolve()
        if not source.is_relative_to((root / subdir).resolve()):
            raise RuntimeError(f"{module} loaded outside the prepared source tree at {source}")
        print(module, source)
    for module in ("torch_npu", "fla_npu.ops.ascendc", "cann_ops_transformer", "vllm_ascend.vllm_ascend_C"):
        print(module, importlib.import_module(module).__file__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    check(parser.parse_args().source_root)
