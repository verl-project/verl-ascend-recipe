"""Build public Ray runtime settings for the native local training entry.

Workers read credentials from VPN_CONFIG through framework.worker_setup, rather
than receiving secrets in Hydra arguments. No trainer wrapper is needed.
"""

import os
import re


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
    # One argument per line lets Bash preserve spaces without evaluating shell code.
    print("\n".join(runtime_overrides()))
