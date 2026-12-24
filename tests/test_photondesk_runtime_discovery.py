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
    monkeypatch.setattr(config, "START_PAGE", tmp_path / "configured-data" / "start.html")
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
    monkeypatch.setattr(launcher.secrets, "token_urlsafe", lambda _n: "private-launch-token")
    seen = []

    class Server:
        def __init__(self, _config):
            pass

        def run(self, sockets):
            port = sockets[0].getsockname()[1]
            with pytest.raises(OSError):  # the port is held from before the start, so no other Desk can take it
                launcher._listen("127.0.0.1", port)
            seen.append((port, json.loads(path.read_text())))
            sockets[0].close()

    import uvicorn
    monkeypatch.setattr(uvicorn, "Server", Server)
    assert launcher.run(launcher.LauncherConfig(open_browser=False)) == 0
    [(port, record)] = seen
    assert record == {"url": f"http://127.0.0.1:{port}", "port": port, "origin": f"http://127.0.0.1:{port}",
                      "capability": "private-launch-token", "pid": os.getpid()}
    assert not path.exists()
    assert "private-launch-token" not in capsys.readouterr().out


def test_a_busy_port_leaves_the_running_desks_run_and_record_alone(monkeypatch, tmp_path):
    """A second Desk on the first one's port marked its running test as interrupted, and its result was thrown away."""
    import socket
    import sqlite3
    import subprocess

    _use_desk_backend(monkeypatch)
    from photondesk.db import init_db

    data, backend = tmp_path / "desk", str(ROOT / "photondesk" / "backend")
    data.mkdir()
    init_db(data / "photondesk.db")
    with sqlite3.connect(data / "photondesk.db") as conn:
        conn.execute("INSERT INTO runs (id, session_id, run_number, status, created_at) VALUES ('r', 's', 1, 'running', '')")
    record = '{"url": "the first Desk"}'
    (data / "runtime.json").write_text(record)
    with socket.create_server(("127.0.0.1", 0)) as first:
        port = str(first.getsockname()[1])
        second = subprocess.run(
            [sys.executable, "-c", "from photondesk.launcher import main; raise SystemExit(main())", "--port", port,
             "--no-browser"], timeout=120, text=True,
            capture_output=True, env={**os.environ, "PHOTONDESK_DATA_DIR": str(data), "PHOTONDESK_DB_PATH": str(data / "photondesk.db"),
                                      "PYTHONPATH": os.pathsep.join([backend, str(ROOT)])})
    with sqlite3.connect(data / "photondesk.db") as conn:
        assert conn.execute("SELECT status FROM runs").fetchall() == [("running",)]
    assert (data / "runtime.json").read_text() == record
    assert second.returncode == 1 and f"cannot use port {port}" in second.stderr and "Traceback" not in second.stderr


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


def test_two_desks_on_one_folder_leave_each_others_runs_alone(monkeypatch, tmp_path):
    """Only a Desk that is alone marks unfinished runs as interrupted; a killed one leaves no lock behind."""
    import socket
    import sqlite3
    import subprocess
    import time

    _use_desk_backend(monkeypatch)
    from photontest.utils.lockfile import is_locked

    database, desks = tmp_path / "photondesk.db", []
    env = {**os.environ, "PHOTONDESK_DATA_DIR": str(tmp_path), "PHOTONDESK_DB_PATH": str(database),
           "PYTHONPATH": os.pathsep.join([str(ROOT / "photondesk" / "backend"), str(ROOT)])}

    def until(ready):
        deadline = time.monotonic() + 60
        while not ready():
            assert time.monotonic() < deadline
            time.sleep(0.3)

    def start():
        with socket.create_server(("127.0.0.1", 0)) as free:
            port = str(free.getsockname()[1])
        log = tmp_path / f"{port}.log"
        with log.open("w") as out:
            desks.append(subprocess.Popen(
                [sys.executable, "-c", "from photondesk.launcher import main; main()", "--port", port, "--no-browser"],
                env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=out))
        until(lambda: "startup complete" in log.read_text())

    def status():
        with sqlite3.connect(database) as conn:
            return conn.execute("SELECT status FROM runs").fetchone()[0]

    def kill(desk):
        desk.kill()
        desk.wait(20)

    try:
        start()
        with sqlite3.connect(database) as conn:
            conn.execute("INSERT INTO runs (id, session_id, run_number, status, created_at) VALUES ('r', 's', 1, 'running', '')")
        start()
        assert status() == "running"
        kill(desks[0])
        until(lambda: is_locked(database))  # the second takes the lock over, so a third leaves its runs alone
        start()
        assert status() == "running"
        kill(desks[2])
        kill(desks[1])
        start()
        assert status() == "orphaned"
    finally:
        for desk in desks:
            kill(desk)


def test_a_folder_that_cannot_be_locked_does_not_stop_desk(monkeypatch, tmp_path):
    _use_desk_backend(monkeypatch)
    import photondesk.main as main

    (tmp_path / "photondesk.db.lock").mkdir()  # opening the lock file fails, as in a read-only folder
    monkeypatch.setattr(main, "DB_PATH", tmp_path / "photondesk.db")
    assert main._lock_database() is not None  # as if alone: recovery runs
