"""Installed PhotonDesk launcher: one loopback server, no Node runtime."""

from __future__ import annotations

import argparse
from contextlib import suppress
import os
import secrets
import socket
import sys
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


def _open_when_ready(server, origin: str) -> None:
    for _ in range(200):
        if server.started:
            url = _to_open(origin)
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


def _listen(host: str, port: int) -> socket.socket:
    """The port (0: a free one), held from here on: listening at once is what keeps a second Desk from taking it."""
    return socket.create_server((host, port), family=socket.AF_INET6 if ":" in host else socket.AF_INET)


def _to_open(origin: str) -> str:
    """What a browser opens: the private page that signs it in at ``origin``, else the address (development launcher)."""
    from photondesk.config import START_PAGE

    ours = START_PAGE.is_file() and f'"{origin}/start"' in START_PAGE.read_text(encoding="utf-8")
    return START_PAGE.as_uri() if ours else origin


def _running_desk() -> dict | None:
    """The launch record of a PhotonDesk this user already runs (it answers), else None."""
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
            return {"origin": url, **record} if json.load(response).get("status") == "ok" else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def run(config: LauncherConfig) -> int:
    # A second start (the PhotonDesk icon clicked again) shows the running Desk instead of starting another one.
    # An explicit port asks for a server of its own.
    running = _running_desk()
    if running and not config.port:
        print(f"PhotonDesk is already running: {running['origin']}")
        if config.open_browser:
            webbrowser.open(_to_open(running["origin"]))
        return 0

    # Before anything reads the database or the launch record: starting the app marks unfinished runs as interrupted.
    try:
        listener = _listen(config.host, config.port)
    except OSError as exc:
        print(f"error: PhotonDesk cannot use port {config.port}: {os.strerror(exc.errno)}. If PhotonDesk is already open at "
              f"http://{config.host}:{config.port}, use that one; else choose another --port.", file=sys.stderr)
        return 1

    import uvicorn

    # A browser keeps one cookie for all ports of this computer, so two Desks of one user share the key.
    capability = running["capability"] if running else secrets.token_urlsafe(32)
    actual_port = listener.getsockname()[1]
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
    from photondesk.config import DB_PATH, START_PAGE
    from photondesk.runtime import runtime_file, start_page

    server = uvicorn.Server(
        uvicorn.Config(app, host=config.host, port=actual_port, log_level="info",
                       timeout_graceful_shutdown=3)  # an open page keeps its connection
    )
    if config.open_browser:
        threading.Thread(
            target=_open_when_ready, args=(server, origin), daemon=True
        ).start()
    print(f"PhotonDesk: {origin}")
    print(f"To open it yourself: {START_PAGE} (a browser on another computer asks for the start code in its first line)")
    print(f"Workspace data: {DB_PATH}")
    print("Logs: console", flush=True)  # a log file shows the address at once
    with start_page(origin), runtime_file(
        url=origin, port=actual_port, capability=capability, origin=origin
    ):
        with suppress(KeyboardInterrupt):  # Ctrl+C: uvicorn has shut down by then
            server.run(sockets=[listener])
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
