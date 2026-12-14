# SPDX-License-Identifier: Apache-2.0
"""Connect patched Python sources to the supplied image without editing site-packages."""

import argparse
import hashlib
import importlib
import importlib.metadata as metadata
import importlib.util
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ["WORKSPACE_DIR"]).resolve()
RECIPE = Path(__file__).resolve().parents[1]
REPOS = {"verl": "verl", "fsdp_turbo": "FSDPTurbo", "vllm": "vllm", "vllm_ascend": "vllm-ascend"}


def link(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    if dst.is_symlink() and dst.resolve() == src.resolve():
        return
    dst.symlink_to(src.resolve(), target_is_directory=src.is_dir())


def image_versions():
    record = Path("/usr/share/vllm-ascend/build-info.json")
    image = json.loads(record.read_text()) if record.is_file() else {}
    components = image.get("components", {})
    for package, key in (("triton-ascend", "triton_ascend"), ("torch", "torch"), ("torch-npu", "framework_pt_adapter")):
        actual = metadata.version(package)
        built = components.get(key, {}).get("version")
        print(f"{package}: installed={actual}, image={built or 'unrecorded'}")
        if built not in (None, "unknown", "not found", actual):
            print(f"Warning: {package} differs from the image. Preserving installed {actual}.", file=sys.stderr)
    return image


def install_training_deps():
    """Add missing training packages in a dedicated venv. Keep the image stack fixed."""
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Create and activate a dedicated venv with --system-site-packages first")
    image_versions()
    keep = (
        "torch",
        "torch-npu",
        "torchvision",
        "torchaudio",
        "triton-ascend",
        "numpy",
        "transformers",
        "ray",
        "vllm",
        "vllm-ascend",
        "tilelang",
        "apache-tvm-ffi",
        "flash-attn-npu",
        "flash-linear-attention-npu-a3",
        "flash-linear-attention-npu-a5",
    )
    pins = []
    for name in keep:
        try:
            pins.append(f"{name}=={metadata.version(name)}")
        except metadata.PackageNotFoundError:
            continue
    # Do not let a transitive dependency install the CUDA Triton distribution on top of triton-ascend.
    constraints = ROOT / "image-constraints.txt"
    constraints.write_text("\n".join([*pins, "triton<0", ""]))
    lines = (ROOT / "verl/requirements-npu.txt").read_text().splitlines()
    requirements = [line for line in lines if line and not line.startswith(("#", "triton-ascend", "tilelang", "numpy"))]
    subprocess.run([sys.executable, "-m", "pip", "install", "-c", str(constraints), *requirements], check=True)
    image_versions()


def prepare():
    for name in ("vllm", "vllm_ascend"):
        spec = importlib.util.find_spec(name)
        if spec is None or not spec.origin:
            raise RuntimeError(f"Install {name} in the base image first")
        source = Path(spec.origin).resolve().parent
        dest = ROOT / REPOS[name] / name
        if source == dest:
            raise RuntimeError("Start a fresh shell without the recipe PYTHONPATH before running setup/install.sh")
        print(f"Native artifacts for {name} from {source}")
        link(source / "_version.py", dest / "_version.py")
        if name == "vllm_ascend":
            link(source / "_build_info.py", dest / "_build_info.py")
            # The pinned checkout already tracks _cann_ops_custom/.gitkeep.
            custom = Path("_cann_ops_custom")
            (dest / custom).mkdir(exist_ok=True)
            link(source / custom / "vendors", dest / custom / "vendors")
            if not list(source.glob("vllm_ascend_C*.so")):
                raise RuntimeError("Missing native vllm_ascend_C extension")
        for library in source.glob("*.so"):
            link(library, dest / library.name)

    native = os.getenv("TEXTGR_SO")
    source_root = os.getenv("TEXTGR_SOURCE_ROOT")
    if native and source_root:
        raise ValueError("Select only one of TEXTGR_SO or TEXTGR_SOURCE_ROOT")
    target = ROOT / "textgr"
    target.mkdir(exist_ok=True)
    if source_root:
        source_root = Path(source_root).resolve(strict=True)
        script = source_root / "scripts/build_textgr_chunks.py"
        subprocess.run([sys.executable, str(script), str(source_root)], check=True)
        native = source_root / "runtime/q4_textgr_chunks/q4_textgr_chunks.so"
    src = Path(native).resolve(strict=True) if native else RECIPE / "ops/q4_textgr_chunks.py"
    dst = target / ("q4_textgr_chunks.so" if native else "q4_textgr_chunks.py")
    if any(p != dst for p in target.glob("q4_textgr_chunks.*")):
        raise RuntimeError("Use a fresh workspace to change TextGR implementations")
    link(src, dst)
    print(f"TextGR: {src}")


def verify():
    image = image_versions()
    import torch
    import torch_npu  # noqa: F401
    import triton

    print("triton", triton.__file__)
    if not torch.npu.is_available():
        raise RuntimeError("NPU unavailable. Check device mounts and the CANN environment.")
    for name, folder in REPOS.items():
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        print(name, path)
        if path.parent != ROOT / folder / name:
            raise RuntimeError(f"Unexpected import path for {name}: {path}")

    from vllm_ascend.device.device_config import check_ascend_device_type, get_ascend_device_type
    from vllm_ascend.utils import bootstrap_custom_op_env

    check_ascend_device_type()
    bootstrap_custom_op_env()
    importlib.import_module("vllm_ascend.vllm_ascend_C")
    importlib.import_module("verl.trainer.main_ppo")
    importlib.import_module("transfer_queue")
    importlib.import_module("q4_chunk_gdn")
    importlib.import_module("fsdp_turbo.models.qwen.qwen4_moe.modeling_qwen4_moe")
    importlib.import_module("q4_phase_gdn")
    importlib.import_module("q4_textgr_backward")
    extension = importlib.import_module("q4_textgr_chunks")
    path = Path(extension.__file__)
    if path.parent != ROOT / "textgr" or not callable(extension.forward):
        raise RuntimeError(f"Unexpected TextGR module: {path}")
    for op in ("text_gated_residual", "_text_gated_residual_backward"):
        getattr(torch.ops.cann_ops_transformer, op)
    versions = {}
    for dist in metadata.distributions():
        if dist.name:
            versions.setdefault(dist.name, dist.version)
    info = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "interpreter": sys.executable,
        "trees": {
            name: subprocess.check_output(["git", "-C", str(ROOT / repo), "write-tree"], text=True).strip()
            for name, repo in REPOS.items()
        },
        "npu": get_ascend_device_type().name,
        "cann": os.environ.get("CANN_VERSION"),
        "image": image,
        "textgr": path.name,
        "textgr_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "distributions": versions,
    }
    (ROOT / "environment.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    print(f"Verified imports on {info['npu']}. Runtime versions saved in {ROOT / 'environment.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {"prepare": prepare, "verify": verify, "deps": install_training_deps}
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
