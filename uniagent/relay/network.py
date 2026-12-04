#!/usr/bin/env python3
"""Connect private training nodes to a VPN relay.

Training launchers use this module to deploy the relay script and open API
forwards. Its relay command runs on the middle host and forwards callbacks.
The Uni-Agent adapter lives separately in framework.py.
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import hashlib
import json
import os
import selectors
import shlex
import signal
import subprocess
import sys
import urllib.request
from pathlib import Path


def vpn_address(sandbox):
    """Run on the relay and return the source IP selected for sandbox traffic."""
    route = json.loads(subprocess.check_output(["ip", "-j", "route", "get", sandbox]))[0]
    if route.get("dev") != "ppp0" or not route.get("prefsrc"):
        raise RuntimeError(f"Sandbox route must use ppp0: {route}")
    return route["prefsrc"]


def ssh_options():
    """Use the same authentication and host checks for deployment and tunnels."""
    env = os.environ.copy()
    password = env.get("VPN_SSH_PASSWORD") or env.get("KASANDBOX_SSH_PASSWORD")
    args = [
        "ssh",
        "-T",
        "-p",
        env.get("RELAY_SSH_PORT", "22"),
        "-o",
        # Reject unknown relay keys; unattended jobs must not accept a different host.
        "StrictHostKeyChecking=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        # Probe idle SSH connections and exit after three unanswered probes.
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        # Fail if a requested port cannot bind; give each job its own SSH process.
        "ExitOnForwardFailure=yes",
        "-o",
        "ControlMaster=no",
        "-o",
        # Use the verified keys supplied for this deployment.
        f"UserKnownHostsFile={env.get('VPN_KNOWN_HOSTS', str(Path.home() / '.ssh/known_hosts'))}",
    ]
    # askpass supplies the password without placing it in the SSH argv.
    if password:
        env.update(
            VPN_SSH_PASSWORD=password,
            SSH_ASKPASS=str(Path(__file__).resolve()),
            # Force askpass even though training has no interactive terminal.
            SSH_ASKPASS_REQUIRE="force",
            DISPLAY=env.get("DISPLAY", ":0"),
            VPN_ASKPASS="1",
        )
        args += ["-o", "BatchMode=no", "-o", "NumberOfPasswordPrompts=1"]
    else:
        args += ["-o", "BatchMode=yes"]
    return args, env


class SSH:
    """One owned SSH connection; closing stdin also stops its relay process."""

    def __init__(self, forward, remote):
        # One SSH process owns both port forwards and the remote relay command.
        args, env = ssh_options()
        # Append -L/-R rules and quote the command for the relay shell.
        args += forward + [env["RELAY_TARGET"], shlex.join(remote)]
        self.process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        atexit.register(self.close)
        try:
            # The relay prints one JSON line after route/listener initialization.
            with selectors.DefaultSelector() as selector:
                selector.register(self.process.stdout, selectors.EVENT_READ)
                if not selector.select(30):
                    raise TimeoutError("SSH relay did not become ready within 30 seconds")
                line = self.process.stdout.readline()
            # EOF before the JSON response means the remote command never became ready.
            if not line:
                raise RuntimeError(
                    f"SSH relay {env['RELAY_TARGET']}:{env.get('RELAY_SSH_PORT', '22')} "
                    "closed before readiness; see the SSH error above. "
                    "A connection timeout occurs before VPN or sandbox access."
                )
            # Save the relay VPN address for the URL returned to sandbox sessions.
            self.ready = json.loads(line)
        except BaseException:
            self.close()
            raise

    def close(self):
        """Close SSH stdin so the remote relay can exit. Stop SSH if it stays running."""
        p = self.process
        if p.stdin and not p.stdin.closed:
            p.stdin.close()
        if p.poll() is None:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                # Give a stuck SSH process one final chance to exit before killing it.
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
        # Release the local pipe even if SSH already exited.
        if p.stdout and not p.stdout.closed:
            p.stdout.close()


async def relay(args):
    """Run on the relay; optionally expose a callback listener on its VPN IP."""
    address = vpn_address(args.sandbox)

    async def copy(reader, writer):
        # Preserve half-close so responses can finish after request EOF.
        try:
            while chunk := await reader.read(65536):
                writer.write(chunk)
                # Pause reads when the destination cannot accept more bytes.
                await writer.drain()
        finally:
            if writer.can_write_eof():
                writer.write_eof()

    async def forward(sandbox_reader, sandbox_writer):
        # The reverse SSH listener is loopback-only; this is its VPN-facing entry.
        ssh_writer = None
        try:
            ssh_reader, ssh_writer = await asyncio.wait_for(
                asyncio.open_connection("127.0.0.1", args.upstream), timeout=15
            )
            # Copy requests and responses concurrently over the same pair of sockets.
            await asyncio.gather(
                copy(sandbox_reader, ssh_writer),
                copy(ssh_reader, sandbox_writer),
            )
        # A failed socket ends this callback connection; keep serving other sessions.
        except (OSError, asyncio.TimeoutError):
            pass
        finally:
            sandbox_writer.close()
            if ssh_writer:
                ssh_writer.close()

    # API-only mode needs the route check but no callback listener.
    server = await asyncio.start_server(forward, address, args.port) if args.port else None
    # Tell the SSH owner that the route and optional listener are ready.
    print(json.dumps({"vpn_ip": address}), flush=True)
    # SSH owns stdin: EOF means the training-side owner has closed the tunnel.
    stdin_reader = asyncio.StreamReader()
    transport, _ = await asyncio.get_running_loop().connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(stdin_reader), sys.stdin
    )
    try:
        while True:
            try:
                if not await asyncio.wait_for(stdin_reader.read(1), timeout=5):
                    break
            # An idle stdin is expected; use the interval to detect a changed VPN address.
            except asyncio.TimeoutError:
                if vpn_address(args.sandbox) != address:
                    raise RuntimeError("VPN address changed; restart this training job") from None
    finally:
        # Release stdin monitoring and stop accepting new callbacks on exit.
        transport.close()
        if server:
            server.close()
            await server.wait_closed()


def deploy():
    """Copy this file over SSH and print its versioned path on the relay."""
    source = Path(__file__).resolve().read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    args, env = ssh_options()
    # The bootstrap needs only Python. Script bytes travel on SSH stdin.
    bootstrap = """
import hashlib, os, sys, tempfile
from pathlib import Path
source = sys.stdin.buffer.read()
digest, directory = sys.argv[1:]
if hashlib.sha256(source).hexdigest() != digest:
    raise ValueError("Relay script checksum mismatch")
# Different versions use separate paths so concurrent jobs cannot replace each other.
base = Path(directory) if directory else Path.home() / ".cache/uni-agent-relay"
target = base / digest / "network.py"
target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
if not target.is_file() or target.read_bytes() != source:
    fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=".network-")
    try:
        # Rename only after the complete file has been written.
        with os.fdopen(fd, "wb") as stream:
            stream.write(source)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
print(target.resolve())
"""
    directory = env.get("RELAY_DEPLOY_DIR", "")
    if directory and not directory.startswith("/"):
        raise ValueError("RELAY_DEPLOY_DIR must be an absolute relay path")
    remote = ["python3", "-c", bootstrap, digest, directory]
    # A failed upload must stop the launcher before it starts training.
    result = subprocess.run(
        args + [env["RELAY_TARGET"], shlex.join(remote)],
        input=source,
        stdout=subprocess.PIPE,
        env=env,
        check=True,
        timeout=60,
    )
    path = result.stdout.decode().strip()
    if not path.startswith("/") or "\n" in path:
        raise RuntimeError("Relay deployment did not return one absolute script path")
    print(path)


def remote_command(*args):
    """Build the relay-side command using the deployed copy of this module."""
    return [
        "python3",
        os.environ["RELAY_NETWORK_SCRIPT"],
        "relay",
        "--sandbox",
        os.environ["SANDBOX_HOST"],
        # Callback mode adds the VPN listener port and its loopback destination.
        *map(str, args),
    ]


def api(command):
    """Keep local API forwards alive for the lifetime of the training command."""
    port = os.environ.get("API_PORT", "40190")
    target = f"{os.environ['SANDBOX_HOST']}:{os.environ.get('SANDBOX_API_PORT', '8000')}"
    forwards = ["-L", f"127.0.0.1:{port}:{target}"]
    # Some platforms expose a separate client proxy for sandbox commands and files.
    if os.environ.get("SANDBOX_PROXY_PORT"):
        forwards += [
            "-L",
            f"127.0.0.1:{os.environ['PROXY_PORT']}:{os.environ['SANDBOX_HOST']}:{os.environ['SANDBOX_PROXY_PORT']}",
        ]
    tunnel = SSH(forwards, remote_command())
    # Start training only after the forward reaches a healthy sandbox API.
    child = None
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=15) as response:
            if response.status not in (200, 204):
                raise RuntimeError("Sandbox API health check failed")
        print(f"Sandbox API ready; current VPN address: {tunnel.ready['vpn_ip']}", flush=True)
        # Give the child its own process group so cleanup can stop its descendants.
        child = subprocess.Popen(command, start_new_session=True)
        # Poll while training runs so a lost API tunnel stops the child process.
        while True:
            try:
                return child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                if tunnel.process.poll() is not None:
                    raise RuntimeError("Sandbox API tunnel exited") from None
    finally:
        # Stop the whole training subprocess group before removing its API path.
        if child and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        tunnel.close()


def main():
    # SSH_ASKPASS reinvokes this executable with a password prompt as argv[1].
    if os.environ.get("VPN_ASKPASS") == "1" and sys.argv[1] not in ("api", "relay", "deploy"):
        print(os.environ["VPN_SSH_PASSWORD"])
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("deploy", help="Copy network.py to the relay and print its path")
    # Relay mode runs over SSH; api mode runs beside the training launcher.
    p = sub.add_parser("relay")
    p.add_argument("--sandbox", required=True)
    p.add_argument("--port", type=int)
    p.add_argument("--upstream", type=int)
    # Preserve all remaining arguments as the child command to execute.
    p = sub.add_parser("api")
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    def stop(*_):
        raise KeyboardInterrupt

    # Turn termination into an exception so finally blocks close connections.
    signal.signal(signal.SIGTERM, stop)
    if args.mode == "deploy":
        deploy()
        return 0
    if args.mode == "relay":
        asyncio.run(relay(args))
        return 0
    return api(args.command)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
