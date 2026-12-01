"""Build public Ray runtime settings and check local prerequisites.

Workers read credentials from VPN_CONFIG through framework.worker_setup;
only public settings are passed to the native trainer as Hydra arguments.
"""

import importlib.util
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check():
    """Check local dependencies, patch state, topology and dataset bindings."""
    for name in ("python3", "git", "ssh", "curl", "ray"):
        if not shutil.which(name):
            raise ValueError(f"Missing command: {name}")
    # Check import availability without starting NPU or sandbox workloads.
    for name in ("torch_npu", "ray", "e2b", "pyarrow", "swebench", "psutil", "yaml"):
        if importlib.util.find_spec(name) is None:
            raise ValueError(f"Missing Python dependency: {name}")
    # The patch is tied to this Uni-Agent revision; reject other checkouts.
    source = Path(os.environ["UNI_AGENT_ROOT"])
    revision = "04d38d47b9085709c2e3700bd913020d601a82bc"
    actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if actual != revision:
        raise ValueError(f"UNI_AGENT_ROOT must use upstream revision {revision}")
    # A reverse dry-run succeeds only when the Claude patch is already applied.
    subprocess.run(
        [
            "git",
            "-C",
            str(source),
            "apply",
            "--reverse",
            "--check",
            str(ROOT.parent / "claude_local/claude-install.patch"),
        ],
        check=True,
        capture_output=True,
    )
    # Check the trainer source and model configuration before allocating workers.
    verl = Path(os.environ["VERL_SOURCE"])
    if not (verl / "verl/trainer/main_ppo.py").is_file():
        raise ValueError("VERL_SOURCE does not contain verl/trainer/main_ppo.py")
    if not (Path(os.environ["MODEL_PATH"]) / "config.json").is_file():
        raise ValueError("MODEL_PATH must contain config.json")
    # This launch profile allocates two nodes with sixteen NPUs each.
    nodes = int(os.environ.get("NNODES", "2"))
    devices = int(os.environ.get("NGPUS_PER_NODE", "16"))
    if (nodes, devices) != (2, 16):
        raise ValueError("This recipe requires the configured 2 x 16 NPU topology")
    # Multiply model-parallel dimensions to check that the 32 ranks divide evenly.
    parallel = 1
    for key, default in (("TRAIN_TP", "4"), ("TRAIN_PP", "2"), ("TRAIN_CP", "4")):
        value = int(os.environ.get(key, default))
        if value < 1:
            raise ValueError(f"{key} must be positive")
        parallel *= value
    if 32 % parallel:
        raise ValueError("TP * PP * CP must divide 32")
    # One callback and one reverse port are reserved for each Gateway.
    gateways = int(os.environ.get("GATEWAY_COUNT", "8"))
    if gateways < 1:
        raise ValueError("GATEWAY_COUNT must be positive")
    port_names = (("CALLBACK_PORT", 40193), ("REVERSE_PORT", 30193))
    for name, default in port_names:
        port = int(os.environ.get(name, str(default)))
        if not 0 < port <= 65536 - gateways:
            raise ValueError(f"{name} + GATEWAY_COUNT exceeds valid port range")
    import pyarrow.parquet as pq

    # Validate row schemas locally; no sandbox is created by this preflight.
    keys = ("TRAIN_FILE", "TEST_FILE")
    for index, key in enumerate(keys):
        path = Path(os.environ[key])
        rows = pq.read_table(path).to_pylist()
        # Training needs a complete prompt batch; validation needs at least one row.
        minimum = int(os.environ.get("TRAIN_PROMPT_BSZ", "32")) if index == 0 else 1
        if len(rows) < minimum:
            raise ValueError(f"{key} needs at least {minimum} rows")
        for row in rows:
            task = row.get("extra_info", {}).get("tools_kwargs", {}).get("task", {})
            expected = "swe_bench"
            sandbox = task.get("sandbox", {})
            # Reject rows without the native task name, E2B provider or template binding.
            if (
                task.get("name") != expected
                or sandbox.get("provider") != "e2b"
                or (not sandbox.get("sandbox_kwargs", {}).get("template"))
            ):
                raise ValueError(f"{key}: each row must bind {expected} to an E2B template")
            from uni_agent.sandbox.e2b import E2BSandbox
            from uni_agent.tasks.swe_bench.task import SWEBenchTaskConfig

            # Let the native config classes validate the remaining task and sandbox fields.
            config = SWEBenchTaskConfig(**task)
            E2BSandbox.from_config(config.sandbox)
    print("Local preflight passed; live sandbox connectivity is checked during launch")


def runtime_overrides():
    """Return concrete string overrides and the setup hook for every Ray worker."""
    # Forward only deployment and execution settings; credentials stay in the file.
    names = (
        "ROOT",
        "VPN_CONFIG",
        "RELAY_TARGET",
        "RELAY_SSH_PORT",
        "SANDBOX_HOST",
        # Worker-created Gateways need the same callback port ranges as the launcher.
        "CALLBACK_PORT",
        "REVERSE_PORT",
        "VPN_KNOWN_HOSTS",
        "RELAY_NETWORK_SCRIPT",
        "E2B_DOMAIN",
        "E2B_API_URL",
        "E2B_SANDBOX_URL",
        "E2B_DEBUG",
        "PYTHONPATH",
        "VLLM_USE_V1",
        "VLLM_USE_V2_MODEL_RUNNER",
        "VLLM_ASCEND_ENABLE_TOPK_OPTIMIZE",
        "TASK_QUEUE_ENABLE",
        "VLLM_ASCEND_TASK_QUEUE_ENABLE",
        "CPU_AFFINITY_CONF",
        "OMP_PROC_BIND",
        # Keep collective communication settings consistent across Ray workers.
        "HCCL_HOST_SOCKET_PORT_RANGE",
        "HCCL_NPU_SOCKET_PORT_RANGE",
        "TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT",
        "VLLM_LOGGING_LEVEL",
        "VLLM_LOG_STATS_INTERVAL",
        "PYTHONWARNINGS",
        "WANDB_MODE",
    )
    env = {name: os.environ[name] for name in names if name in os.environ}
    env["TRANSFORMERS_VERBOSITY"] = "error"
    # The hook also runs in native task subprocesses, before sandbox creation.
    args = ["++ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=framework.worker_setup"]
    for name, value in env.items():
        if any(char in value for char in "\n\r\0"):
            raise ValueError(f"Expected a single-line environment value: {name}")
        # Hydra only unescapes backslashes before quotes or the closing delimiter.
        quoted = re.sub(r'(\\*)"', lambda match: "\\" * (2 * len(match[1]) + 1) + '"', value)
        quoted = re.sub(r"(\\+)$", lambda match: match[1] * 2, quoted)
        args.append(f'++ray_kwargs.ray_init.runtime_env.env_vars.{name}="{quoted}"')
    return args


if __name__ == "__main__":
    import sys

    command = sys.argv[1] if len(sys.argv) == 2 else ""
    if command == "preflight":
        check()
    elif command == "runtime-overrides":
        print("\n".join(runtime_overrides()))
    else:
        raise SystemExit("Usage: runtime.py {preflight|runtime-overrides}")
