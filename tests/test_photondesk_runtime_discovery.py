from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
import types

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _use_desk_backend(monkeypatch):
    """Import photondesk from this checkout's backend for this test.

    Another test in the same xdist worker may already hold a different ``photondesk``
    in sys.modules (the repo-root namespace package or the installed checkout), which
    has no ``photondesk.runtime``; monkeypatch restores those modules afterwards.
    """
    monkeypatch.syspath_prepend(str(ROOT / "photondesk" / "backend"))
    for name in [name for name in sys.modules if name == "photondesk" or name.startswith("photondesk.")]:
        monkeypatch.delitem(sys.modules, name)


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    _use_desk_backend(monkeypatch)
    from photondesk import config, runtime

    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "configured-data")
    return runtime, config.DATA_DIR / "runtime.json"


def test_runtime_file_is_private_and_removed_on_shutdown(runtime):
    helper, path = runtime
    with helper.runtime_file(
        url="http://127.0.0.1:4321", port=4321, capability="test-secret",
        origin="http://127.0.0.1:4322",
    ):
        assert json.loads(path.read_text()) == {
            "url": "http://127.0.0.1:4321", "port": 4321,
            "capability": "test-secret", "pid": os.getpid(),
            "origin": "http://127.0.0.1:4322",
        }
        if os.name != "nt":  # Windows has no Unix permission bits
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert not path.exists()


def test_runtime_file_is_removed_after_error(runtime):
    helper, path = runtime
    with pytest.raises(RuntimeError, match="server failed"):
        with helper.runtime_file(url="http://127.0.0.1:4321", port=4321, capability="secret"):
            raise RuntimeError("server failed")
    assert not path.exists()


def test_shutdown_does_not_remove_newer_launch_record(runtime):
    helper, path = runtime
    with helper.runtime_file(url="http://127.0.0.1:4321", port=4321, capability="first"):
        newer = {"url": "http://127.0.0.1:4322", "port": 4322,
                 "capability": "newer", "pid": os.getpid()}
        path.write_text(json.dumps(newer))
    assert json.loads(path.read_text()) == newer


def test_installed_launcher_publishes_runtime_during_server_run(runtime, monkeypatch, capsys):
    _helper, path = runtime
    from photondesk import launcher

    for name in ("PHOTONDESK_CAPABILITY_TOKEN", "PHOTONDESK_ALLOWED_HOST",
                 "PHOTONDESK_ORIGIN", "PHOTONDESK_SERVE_STATIC"):
        monkeypatch.setenv(name, "")
    monkeypatch.setitem(sys.modules, "photondesk.main", types.SimpleNamespace(app=object()))
    monkeypatch.setattr(launcher, "_available_port", lambda *_args: 4321)
    monkeypatch.setattr(launcher.secrets, "token_urlsafe", lambda _n: "private-launch-token")
    seen = []

    class Server:
        def __init__(self, _config):
            pass

        def run(self):
            seen.append(json.loads(path.read_text()))

    import uvicorn
    monkeypatch.setattr(uvicorn, "Server", Server)
    assert launcher.run(launcher.LauncherConfig(open_browser=False)) == 0
    assert seen == [{"url": "http://127.0.0.1:4321", "port": 4321,
                     "origin": "http://127.0.0.1:4321", "capability": "private-launch-token",
                     "pid": os.getpid()}]
    assert not path.exists()
    assert "private-launch-token" not in capsys.readouterr().out


def test_second_launch_opens_the_running_desk(runtime, monkeypatch, capsys):
    """A second photondesk (the icon clicked again) opens the Desk that runs instead of starting another server."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    _helper, path = runtime
    from photondesk import launcher

    class Health(BaseHTTPRequestHandler):
        def do_GET(self):
            ok = self.path == "/api/health" and self.headers.get("x-photondesk-capability") == "token"
            body = json.dumps({"status": "ok" if ok else "no"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Health)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"url": url, "port": server.server_port, "capability": "token",
                                "origin": url, "pid": os.getpid()}), encoding="utf-8")
    opened = []
    monkeypatch.setattr(launcher.webbrowser, "open", opened.append)
    import uvicorn
    monkeypatch.setattr(uvicorn, "Server", lambda _config: pytest.fail("started a second server"))
    try:
        assert launcher.run(launcher.LauncherConfig()) == 0
    finally:
        server.shutdown()
    assert opened == [url]
    assert "already running" in capsys.readouterr().out

    # A stale record (nothing answers) starts a new server as before.
    path.write_text(json.dumps({"url": url, "capability": "token", "pid": 1}), encoding="utf-8")
    assert launcher._running_desk() is None
