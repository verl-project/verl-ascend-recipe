# AgentENV training through a VPN relay

## Introduction

This recipe runs Qwen3.5-9B GRPO on two Ascend nodes with prebuilt AgentENV sandboxes. It supplies settings to the native Uni-Agent launcher, connects the sandbox API and model callbacks through the shared VPN relay, and installs Claude from HTTP when configured. Task execution and scoring use native Uni-Agent SWE-bench and SWE-rebench modules.

## Usage

Use two 16-NPU Ascend containers with a compatible verl/Ray training stack and shared model/data paths. Include the shared [relay](../relay/README.md) and [Claude installer](../claude_local/README.md).

From this directory:

```bash
mkdir -p deps private
chmod 700 private
git clone https://github.com/verl-project/uni-agent.git deps/uni-agent
git -C deps/uni-agent checkout 04d38d47b9085709c2e3700bd913020d601a82bc
python3 -m pip install -e deps/uni-agent
python3 -m pip install e2b==2.62.0 swebench==3.0.15 pyarrow
chmod 755 ../relay/network.py
```

Create the private configuration below, replacing the example values. Use a previously verified relay host-key file in OpenSSH `known_hosts` format.

```bash
umask 077
cat > private/config.env <<'EOF'
RELAY_TARGET=root@relay.example
RELAY_SSH_PORT=22222
SANDBOX_HOST=192.0.2.10
E2B_API_KEY=replace-with-your-key
VERL_SOURCE=/verl
MODEL_PATH=/models/Qwen3.5-9B
TRAIN_DATA=/data/train.parquet
VAL_DATA=/data/validation.parquet
CLAUDE_BINARY_URL=http://assets.example.com/claude
EOF
chmod 600 private/config.env
cp /path/to/verified_relay_known_hosts private/known_hosts
chmod 600 private/known_hosts
```

Set `TRAIN_DATA` and `VAL_DATA` to the training and validation Parquet files. Each row must contain a native `swe_bench` or `swe_rebench` task in `extra_info.tools_kwargs.task`, with `sandbox.provider=e2b` and its template ID in `sandbox.sandbox_kwargs.template`. Templates must contain the task repository at `/testbed` and the benchmark environment expected by the native task.

For legacy AgentENV exports, convert each split before training and point `TRAIN_DATA` and `VAL_DATA` to the outputs. Already-native data can be used directly.

```bash
python3 preparation/prepare.py --input /data/train-export.parquet --output /data/train.parquet
python3 preparation/prepare.py --input /data/validation-export.parquet --output /data/validation.parquet
```

Run on both nodes:

```bash
bash launch.sh train
```

Append Hydra overrides after `train`. The head runs the native trainer in local mode, then exits and cleans up its Ray service and tunnels. Ray workers load credentials from the shared private configuration at startup. The worker waits for the experiment platform to reclaim it.
