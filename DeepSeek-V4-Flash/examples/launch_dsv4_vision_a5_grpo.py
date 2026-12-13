"""Replay the recorded c05 launch arguments inside its legacy A5 runtime."""

import argparse
import ipaddress
import json
import os
import re
import subprocess
import sys
import tempfile
import uuid
from importlib.metadata import version
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parent
WORKER_ENV = "ray_kwargs.ray_init.runtime_env.env_vars."
BASELINE_50_OVERRIDES = {
    "trainer.experiment_name": "geo3k-full-bs64n8-p1024r512-100step-c05-2net-head26-eval10-nockpt",
    "trainer.save_freq": "-1",
    "trainer.test_freq": "10",
}
INPUTS = (
    "MODEL_PATH",
    "PROCESSOR_DIR",
    "TRAIN_FILE",
    "VAL_FILE",
    "REWARD_FILE",
    "OUTPUT_ROOT",
    "EXTENSIONS_DIR",
    "HC_POST_LIBRARY",
    "LEGACY_PYTHONPATH",
    "RAY_ADDRESS",
    "COMM_IFACE",
    "VERL_DIR",
)


def plan(example=False, output_override=None, *, profile="checkpoint"):
    values = {key: os.environ.get(key, "") for key in INPUTS}
    if not values["REWARD_FILE"]:
        values["REWARD_FILE"] = str(ROOT / "dsv4_vision_geo3k_accuracy_reward.py")
    if example:
        values = {key: "/legacy/" + key.lower() for key in INPUTS}
        values.update(RAY_ADDRESS="192.0.2.10:26950", COMM_IFACE="eth0")
    if output_override is not None:
        values["OUTPUT_ROOT"] = output_override
    missing = [key for key, value in values.items() if not value]
    if missing:
        raise ValueError("Missing environment variables: " + ", ".join(missing))
    for key, value in values.items():
        if not re.fullmatch(r"[A-Za-z0-9_./:-]+", value):
            raise ValueError(f"Unsupported characters in {key}")
    values["OUTPUT_ROOT"] = str(Path(values["OUTPUT_ROOT"]).resolve()) if not example else values["OUTPUT_ROOT"]
    steps = int("100" if example else os.environ.get("TRAINING_STEPS", "100"))
    if steps < 1:
        raise ValueError("TRAINING_STEPS must be positive")
    values.update(TRAINING_STEPS=str(steps), RUN_TOKEN="example-run" if example else str(uuid.uuid4()))
    lines = (ROOT / "dsv4_vision_a5_grpo_overrides.txt").read_text(encoding="utf-8").splitlines()
    if profile == "baseline50":
        keys = {line.partition("=")[0] for line in lines}
        if BASELINE_50_OVERRIDES.keys() - keys:
            raise ValueError("The baseline50 profile no longer matches dsv4_vision_a5_grpo_overrides.txt")
        for index, line in enumerate(lines):
            key = line.partition("=")[0]
            if key in BASELINE_50_OVERRIDES:
                lines[index] = f"{key}={BASELINE_50_OVERRIDES[key]}"
    overrides = [Template(line).substitute(values) for line in lines]
    env = dict(os.environ)
    for override in overrides:
        key, value = override.lstrip("+").split("=", 1)
        if key.startswith(WORKER_ENV):
            env[key.removeprefix(WORKER_ENV)] = json.loads(value)
    output = Path(values["OUTPUT_ROOT"])
    env.update(
        XDG_CACHE_HOME=str(output / "cache"),
        RAY_DATA_HOME=str(output / "ray-data"),
        ASCEND_PROCESS_LOG_PATH=str(output / "ascend-logs"),
    )
    args = [
        sys.executable,
        "-m",
        "verl.trainer.main_ppo",
        "--config-path=config",
        "--config-name=ppo_megatron_trainer.yaml",
        *overrides,
    ]
    return values, env, args


def check_files(values):
    model = Path(values["MODEL_PATH"])
    cfg = json.loads((model / "config.json").read_text())
    if (cfg.get("num_hidden_layers"), cfg.get("n_routed_experts")) != (43, 256):
        raise ValueError("Expected the complete 43-layer, 256-expert BF16 checkpoint")
    index = json.loads((model / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if len(shards) != 48 or not all((model / shard).is_file() for shard in shards):
        raise ValueError("Expected all 48 checkpoint shards")
    for path in [Path(values[key]) for key in ("TRAIN_FILE", "VAL_FILE", "REWARD_FILE", "HC_POST_LIBRARY")] + [
        Path(values["PROCESSOR_DIR"]) / "processor_config.json",
        Path(values["VERL_DIR"]) / "verl/trainer/main_ppo.py",
    ]:
        if not path.is_file():
            raise ValueError(f"Missing file: {path}")
    if not Path(values["EXTENSIONS_DIR"]).is_dir():
        raise ValueError("EXTENSIONS_DIR must be a dedicated copy of the legacy extension cache")


def check_cluster(address):
    import ray

    head, port = address.rsplit(":", 1)
    head = str(ipaddress.IPv4Address(head))
    if not 1 <= int(port) <= 65535:
        raise ValueError("Invalid Ray head port")
    nodes = [str(ipaddress.IPv4Address(ip.strip())) for ip in os.environ["RAY_NODE_IPS"].split(",")]
    if len(nodes) != 4 or len(set(nodes)) != 4 or head not in nodes:
        raise ValueError("RAY_NODE_IPS must contain the four distinct Ray addresses, including the head")
    try:
        ray.init(address=address, log_to_driver=False)
        resources = {
            node["NodeManagerAddress"]: node["Resources"].get("NPU", 0) for node in ray.nodes() if node["Alive"]
        }
        if resources != dict.fromkeys(nodes, 8):
            raise ValueError(f"Expected exactly four Ray nodes with eight NPUs each, found {resources}")
    finally:
        ray.shutdown()


def make_run_dirs(output):
    output.mkdir(parents=True, exist_ok=True)
    for directory in (
        "rollout-text",
        "checkpoints",
        "runtime/config-locks",
        "runtime/hf",
        "cache",
        "ray-data",
        "logp",
        "level3-evidence",
        "triton",
        "ascend-logs",
    ):
        (output / directory).mkdir(parents=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--example", action="store_true")
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--check-config", action="store_true")
    modes.add_argument("--launch", action="store_true")
    parser.add_argument(
        "--profile",
        choices=("checkpoint", "baseline50"),
        default="checkpoint",
        help="Use baseline50 for the historical run with checkpoint saves disabled.",
    )
    mode = parser.parse_args()
    values, env, args = plan(mode.example, profile=mode.profile)
    if mode.example or mode.dry_run:
        print(json.dumps(args, indent=2))
        return 0
    check_files(values)
    if version("torch-npu") != "2.10.0.post4":
        raise ValueError("Use the legacy c05 runtime with torch-npu 2.10.0.post4")
    if mode.check_config:
        with tempfile.TemporaryDirectory(prefix="c05-compose-") as scratch:
            values, env, args = plan(output_override=scratch, profile=mode.profile)
            make_run_dirs(Path(scratch))
            return subprocess.run([*args, "--cfg", "job"], env=env, cwd=values["VERL_DIR"]).returncode
    output = Path(values["OUTPUT_ROOT"])
    if output.exists():
        raise ValueError(f"Choose a fresh output directory: {output}")
    cluster_probe = "import sys; from launch_dsv4_vision_a5_grpo import check_cluster; check_cluster(sys.argv[1])"
    subprocess.run([sys.executable, "-c", cluster_probe, values["RAY_ADDRESS"]], env=env, cwd=ROOT, check=True)
    output.mkdir(parents=True)
    make_run_dirs(output)
    with (output / "console.log").open("x", encoding="utf-8") as log:
        return subprocess.run(args, env=env, cwd=values["VERL_DIR"], stdout=log, stderr=subprocess.STDOUT).returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
