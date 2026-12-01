# Sandbox connections through a VPN relay

## Introduction

Private training nodes reach the sandbox API through a VPN relay, and sandbox agents send model requests back through that relay. `network.py` runs on both the training nodes and the relay host. On each training node, its `api` command starts an SSH client connected to the relay's SSH server and keeps an API forward (`ssh -L`) open while training runs. The relay's SSH server forwards those API requests to the sandbox over the existing VPN. On the relay host, `network.py relay` monitors the VPN address and, for callbacks, maintains a listener that forwards sandbox requests into a reverse SSH tunnel. `framework.py` runs only on training nodes: `VPNFramework` calls `network.SSH` to open that reverse tunnel (`ssh -R`) from the training worker to the relay and replaces the Gateway session URL with the relay listener's address.

```mermaid
flowchart LR
    subgraph Training[Training node]
        Client[Sandbox API client]
        Gateway[Model Gateway]
    end
    subgraph Relay[Relay host]
        SSH[SSH server]
        Listener["network.py callback listener<br/>VPN IP:CALLBACK_PORT+i"]
        Reverse["SSH reverse listener<br/>127.0.0.1:REVERSE_PORT+i"]
    end
    subgraph Sandbox[Sandbox platform]
        API[Sandbox API]
        Claude[Claude in sandbox]
    end
    Client -->|"1. API request: SSH -L"| SSH
    SSH -->|VPN| API
    Claude -->|"2. Model request: VPN"| Listener
    Listener -->|Local TCP| Reverse
    Reverse -->|"SSH -R"| Gateway
```

Arrows show request paths. Responses return over the same connections.

## Usage

Run on each training node. Copy the script to the relay, then keep the API tunnel open while the training command runs. The final argument selects `VPNFramework` from `framework.py`.

```bash
cd /path/to/verl-ascend-recipe/uniagent/relay
set -a; source /path/to/private/config.env; set +a
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

# Copy network.py to the relay before starting training.
RELAY_NETWORK_SCRIPT="$(python3 network.py deploy)"
export RELAY_NETWORK_SCRIPT

# Open the API tunnel, then launch training with VPNFramework.
python3 network.py api bash /path/to/train.sh \
  ++actor_rollout_ref.rollout.custom.agent_framework.framework_class_fqn=framework.VPNFramework
```

Set the following in the private configuration:

| Parameter | Meaning |
|---|---|
| `RELAY_TARGET` | SSH destination, such as `user@relay.example`. |
| `SANDBOX_HOST` | Numeric sandbox host IP reachable from the relay through its VPN. |
| `RELAY_SSH_PORT` | Relay SSH port; default `22`. |
| `SANDBOX_API_PORT` / `API_PORT` | Sandbox API port / local forwarded port; defaults `8000` / `40190`. |
| `CALLBACK_PORT` / `REVERSE_PORT` | First relay VPN listener / reverse SSH port; defaults `40193` / `30193`, incremented per Gateway. |

SSH uses your key and verified `~/.ssh/known_hosts` by default. Set `VPN_KNOWN_HOSTS` for another host-key file, or `VPN_SSH_PASSWORD` for password authentication. KASandbox's separate client proxy also needs `SANDBOX_PROXY_PORT` and `PROXY_PORT`.

Pass the relay settings, `PYTHONPATH` and deployed `RELAY_NETWORK_SCRIPT` to Ray workers through `runtime_env.env_vars`. `VPNFramework` starts callback tunnels and relay listeners when Gateway sessions open. Both included platform launchers already perform this setup.
