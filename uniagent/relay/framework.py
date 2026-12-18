"""Route native Uni-Agent Gateway sessions through the shared SSH relay.

Native sessions return training-network addresses that sandbox guests cannot
reach. This adapter publishes the relay address while retaining native sessions.
Only training workers import this module; the relay needs network.py alone.
"""

import asyncio
import dataclasses
import os
import subprocess
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from network import SSH, remote_command

ROOT = Path(os.environ.get("ROOT", str(Path(__file__).resolve().parent)))


def worker_setup():
    """Read secrets on each worker, rather than putting them in Hydra arguments."""
    config = os.environ.get("VPN_CONFIG", str(ROOT / "private/config.env"))
    if not Path(config).is_file():
        if os.environ.get("VPN_CONFIG"):
            raise FileNotFoundError(config)
        return
    # Source shell assignments, then use NUL separators to preserve spaces in values.
    raw = subprocess.check_output(["bash", "-c", 'set -a; source "$1"; env -0', "bash", config])
    values = dict(item.decode().split("=", 1) for item in raw.split(b"\0") if b"=" in item)
    # Copy only credentials and installer settings from the private shell environment.
    for name in (
        "AENV_API_KEY",
        "E2B_API_KEY",
        "VPN_SSH_PASSWORD",
        "KASANDBOX_SSH_PASSWORD",
        "CLAUDE_BINARY_URL",
    ):
        if name in values:
            os.environ[name] = values[name]
    # Accept the older AgentENV key name when the native E2B key is unset.
    os.environ["E2B_API_KEY"] = os.environ.get("E2B_API_KEY") or os.environ.get("AENV_API_KEY", "")


class RoutedManager:
    """Keep native sessions, but publish callback URLs reachable from guests."""

    def __init__(self, manager):
        self.manager = manager
        # Cache tunnels by actual Gateway endpoint, not by individual session ID.
        self.routes = {}
        self.lock = asyncio.Lock()

    def __getattr__(self, name):
        # Delegate all operations that do not need network adaptation.
        return getattr(self.manager, name)

    async def create_session(self, session_id, **kwargs):
        # First obtain the real Gateway endpoint and session-specific URL.
        handle = await self.manager.create_session(session_id=session_id, **kwargs)
        try:
            url = urlsplit(handle.base_url)
            if not url.hostname or not url.port:
                raise ValueError("Gateway did not return an explicit host and port")
            endpoint = (url.hostname, url.port)
            # Concurrent sessions sharing a Gateway must share one port pair.
            async with self.lock:
                if endpoint not in self.routes:
                    index = len(self.routes)
                    # Allocate matching VPN-facing and loopback ports for this Gateway.
                    public = int(os.environ.get("CALLBACK_PORT", "40193")) + index
                    private = int(os.environ.get("REVERSE_PORT", "30193")) + index
                    # SSH runs on the worker; -R opens a loopback port on the relay.
                    # Run blocking SSH readiness outside the asyncio event loop.
                    tunnel = await asyncio.to_thread(
                        SSH,
                        ["-R", f"127.0.0.1:{private}:{url.hostname}:{url.port}"],
                        remote_command("--port", public, "--upstream", private),
                    )
                    self.routes[endpoint] = (tunnel, public)
                # Reuse the saved pair, but do not return a URL whose SSH process has exited.
                tunnel, port = self.routes[endpoint]
                if tunnel.process.poll() is not None:
                    raise RuntimeError("Gateway callback tunnel exited")
            # Preserve the session path/query; only the network entry changes.
            base_url = urlunsplit(("http", f"{tunnel.ready['vpn_ip']}:{port}", url.path, url.query, url.fragment))
            return dataclasses.replace(handle, base_url=base_url)
        except BaseException:
            # A session without a reachable callback must not remain allocated.
            await self.manager.abort_session(session_id)
            raise

    async def shutdown(self):
        """Close native sessions, then release only this wrapper's tunnels."""
        try:
            await self.manager.shutdown()
        finally:
            for tunnel, _ in self.routes.values():
                await asyncio.to_thread(tunnel.close)
            self.routes.clear()


class VPNFramework:
    """Factory hook: replace the manager, then construct the native framework."""

    @classmethod
    def from_config(cls, **kwargs):
        from uni_agent.framework.framework import GatewayAgentFramework

        # Load worker settings before wrapping the manager supplied by Uni-Agent.
        worker_setup()
        kwargs["gateway_manager"] = RoutedManager(kwargs["gateway_manager"])
        # Return the native framework with the wrapped manager injected.
        return GatewayAgentFramework.from_config(**kwargs)
