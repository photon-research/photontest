"""Installed PhotonDesk launcher: one loopback server, no Node runtime."""

from __future__ import annotations

import argparse
import os
import secrets
import socket
import threading
import time
import webbrowser
from dataclasses import dataclass


LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def validate_host(host: str) -> str:
    if host not in LOOPBACK_HOSTS:
        raise ValueError("PhotonDesk may bind only to a loopback host")
    return host


@dataclass(frozen=True)
class LauncherConfig:
    host: str = "127.0.0.1"
    port: int = 0
    open_browser: bool = True

    def __post_init__(self) -> None:
        validate_host(self.host)
        if not 0 <= self.port <= 65535:
            raise ValueError("port must be between 0 and 65535")


def _open_when_ready(server, url: str) -> None:
    for _ in range(200):
        if server.started:
            try:
                opened = webbrowser.open(url)
            except Exception as exc:  # browser integration must not kill the server
                print(f"Browser open failed ({exc}); open {url} manually")
                return
            if not opened:
                print(f"Browser did not open; open {url} manually")
            return
        if server.should_exit:
            return
        time.sleep(0.025)


def _available_port(host: str, requested: int) -> int:
    if requested:
        return requested
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((host, 0))
        return int(probe.getsockname()[1])


def _running_desk() -> str | None:
    """The address of a PhotonDesk this user already runs (its launch record answers), else None."""
    import json
    from urllib.request import ProxyHandler, Request, build_opener

    from photondesk.config import DATA_DIR

    try:
        record = json.loads((DATA_DIR / "runtime.json").read_text(encoding="utf-8"))
        url = record["url"]
        request = Request(url + "/api/health", headers={
            "x-photondesk-capability": record["capability"], "Origin": record.get("origin", url)})
        with build_opener(ProxyHandler({})).open(request, timeout=5) as response:
            # The page to open: the dev launcher serves it from its own port, recorded as the origin.
            return record.get("origin", url) if json.load(response).get("status") == "ok" else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def run(config: LauncherConfig) -> int:
    # A second start (the PhotonDesk icon clicked again) shows the running Desk instead of starting another one.
    # An explicit port asks for a server of its own.
    if not config.port:
        running = _running_desk()
        if running:
            print(f"PhotonDesk is already running: {running}")
            if config.open_browser:
                webbrowser.open(running)
            return 0

    import uvicorn

    capability = secrets.token_urlsafe(32)
    actual_port = _available_port(config.host, config.port)
    origin = f"http://{config.host}:{actual_port}"
    os.environ.update(
        {
            "PHOTONDESK_CAPABILITY_TOKEN": capability,
            "PHOTONDESK_ALLOWED_HOST": f"{config.host}:{actual_port}",
            "PHOTONDESK_ORIGIN": origin,
            "PHOTONDESK_SERVE_STATIC": "1",
        }
    )
    from photondesk.main import app
    from photondesk.config import DB_PATH
    from photondesk.runtime import runtime_file

    server = uvicorn.Server(
        uvicorn.Config(app, host=config.host, port=actual_port, log_level="info")
    )
    if config.open_browser:
        threading.Thread(
            target=_open_when_ready, args=(server, origin), daemon=True
        ).start()
    print(f"PhotonDesk: {origin}")
    print(f"Workspace data: {DB_PATH}")
    print("Logs: console")
    with runtime_file(
        url=origin, port=actual_port, capability=capability, origin=origin
    ):
        server.run()
    return 0


def main(argv: list[str] | None = None) -> int:
    from photontest.utils.stdio import utf8_pipes

    utf8_pipes()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    try:
        config = LauncherConfig(args.host, args.port, not args.no_browser)
    except ValueError as exc:
        parser.error(str(exc))
    return run(config)
