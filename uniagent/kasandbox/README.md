# KASandbox training on two Ascend nodes

## Introduction

This recipe runs Qwen3.5-9B GRPO on two Ascend nodes with KASandbox, using native Uni-Agent SWE-bench execution and scoring. It starts Ray, connects the sandbox API, client proxy and Gateway callbacks through the shared VPN relay, and runs the native verl trainer in local mode. The shared Claude patch allows HTTP binary installation without upload APIs or NFS.

## Usage

Use two 16-NPU Ascend containers with a compatible verl/Ray training stack and shared model/data paths. Include the shared [relay](../relay/README.md) and [Claude installer](../claude_local/README.md).

From this directory, copy the configuration and edit its model/data paths, sandbox credentials and relay settings:

```bash
mkdir -p private
chmod 700 private
cp config.env.example private/config.env
chmod 600 private/config.env
export SANDBOX_ENV_FILE="$PWD/private/config.env"
```

Set `VPN_KNOWN_HOSTS` to a verified relay host-key file. After editing the configuration, install dependencies:

```bash
set -a; source "$SANDBOX_ENV_FILE"; set +a
python3 preparation/prepare.py setup --target "$UNI_AGENT_ROOT"
python3 -m pip install --no-deps -e "$UNI_AGENT_ROOT"
python3 -m pip install e2b==2.66.0 swebench==4.1.0 pyarrow PyYAML psutil
chmod 755 ../relay/network.py
```

Parquet rows need native `swe_bench` metadata and template bindings; templates need `/testbed` and benchmark dependencies. Run on both nodes:

```bash
export SANDBOX_ENV_FILE="$PWD/private/config.env"
bash launch.sh
```

Append Hydra overrides to the command. The head exits when training ends; the worker waits for platform cleanup. Ray workers read credentials from the shared private configuration.

For optional data preparation:

```bash
python3 preparation/prepare.py data --help
```
