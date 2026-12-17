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
