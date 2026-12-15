"""Validate shared inputs without importing torch, Ray or any device backend."""

import hashlib
import ipaddress
import json
import os
import shutil
import sys
from pathlib import Path


def prepare(action):
    env = os.environ
    ips = [str(ipaddress.IPv4Address(ip)) for ip in env["HY4_TOP64_NODES"].split()]
    if len(set(ips)) != 4 or len(ips) != 4:
        raise ValueError("Expected four different node addresses")
    root = Path(env["HY4_TOP64_OUT"])
    local = Path(env["LOCAL_CKPT_ROOT"])
    model = Path(env["MODEL_PATH"])
    paths = [model, Path(env["TRAIN_FILE"]), Path(env["VAL_FILE"]), root, local]
    for path in paths:
        if not path.is_absolute() or ".." in path.parts or any(c in str(path) for c in ",=[]{} \t\n"):
            raise ValueError(f"Use simple absolute paths for Hydra overrides: {path}")
    for path in paths[1:3]:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
    cfg = json.loads((model / "config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    if cfg.get("num_hidden_layers") != 78:
        raise ValueError("Expected the original 78-layer model")
    index = model / "model.safetensors.index.json"
    digest = hashlib.sha256(index.read_bytes()).hexdigest()
    if digest != "fb0480cfe9681ac4027acb495b3a43bf364eac02cd35a8c335dcac0a669ec12f":
        raise ValueError("Unexpected Top64 checkpoint index")
    for shard in set(json.loads(index.read_text())["weight_map"].values()):
        if not (model / shard).is_file():
            raise FileNotFoundError(shard)
    features = json.loads(Path(__file__).with_name("features.json").read_text())
    spec = dict(nodes=ips, paths=list(map(str, paths)), features=features, index=digest)
    if action == "prepare":
        root.mkdir(mode=0o700)
        (root / "evidence").mkdir()
        for name, value in features.items():
            (root / name).write_text(value + "\n" if value else "")
        (root / "run-config").write_text("reward-long 32 120 four-node micro1\n")
        (root / "run.json").write_text(json.dumps(spec, indent=2))
        return
    if json.loads((root / "run.json").read_text()) != spec:
        raise ValueError("Node settings differ from the head node")
    for name, value in features.items():
        if (root / name).read_text().strip() != value:
            raise ValueError(f"Unexpected feature value for {name}")
    if action == "ray":
        if local.resolve() != local or shutil.disk_usage(local).free <= 1_500_000_000_000:
            raise ValueError("Use an absolute, non-symlink local disk with >1.5 TB free")
        if (local / root.name).exists():
            raise FileExistsError(local / root.name)
        spool = Path("/hy4-weight-spool")
        if not spool.is_mount() or any(spool.iterdir()):
            raise ValueError("Mount an empty per-container tmpfs at /hy4-weight-spool")


if __name__ == "__main__":
    prepare(sys.argv[1])
