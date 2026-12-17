from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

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
SCRIPT = ROOT / "scripts" / "photondesk_dev.py"


def _load_launcher():
    spec = importlib.util.spec_from_file_location("_photondesk_dev_launcher", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_default_specs_start_backend_and_frontend_with_proxy_env():
    launcher = _load_launcher()

    specs = launcher.build_process_specs(
        repo_root=ROOT,
        python_executable="/venv/bin/python",
        npm_executable="npm",
        backend_host="127.0.0.1",
        backend_port=3200,
        frontend_host="127.0.0.1",
        frontend_port=3201,
        include_backend=True,
        include_frontend=True,
        base_env={"PYTHONPATH": "/existing/path"},
    )

    assert [spec.name for spec in specs] == ["backend", "frontend"]

    backend, frontend = specs
    assert backend.cwd == ROOT / "photondesk" / "backend"
    assert backend.argv == [
        "/venv/bin/python",
        "-m",
        "uvicorn",
        "photondesk.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        "3200",
        "--reload",
    ]

    assert frontend.cwd == ROOT / "photondesk" / "frontend"
    assert frontend.argv == [
        "npm",
        "run",
        "dev",
        "--",
        "--host",
        "127.0.0.1",
        "--port",
        "3201",
    ]
    assert frontend.env["PHOTONDESK_BACKEND_HOST"] == "127.0.0.1"
    assert frontend.env["PHOTONDESK_BACKEND_PORT"] == "3200"
    assert frontend.env["PHOTONDESK_FRONTEND_PORT"] == "3201"
    assert backend.env["PHOTONDESK_CAPABILITY_TOKEN"]
    assert backend.env["PHOTONDESK_ALLOWED_HOST"] == "127.0.0.1:3200"
    assert backend.env["PHOTONDESK_ORIGIN"] == "http://127.0.0.1:3201"
    assert (
        frontend.env["PHOTONDESK_DEV_PROXY_CAPABILITY"]
        == backend.env["PHOTONDESK_CAPABILITY_TOKEN"]
    )
    pythonpath_parts = backend.env["PYTHONPATH"].split(os.pathsep)
    assert str(ROOT) in pythonpath_parts
    assert str(ROOT / "photondesk" / "backend") in pythonpath_parts


def test_frontend_spec_resolves_npm_to_an_executable_path():
    launcher = _load_launcher()

    [frontend] = launcher.build_process_specs(
        repo_root=ROOT,
        include_backend=False,
        include_frontend=True,
    )

    assert Path(frontend.argv[0]).is_file()
    assert Path(frontend.argv[0]).name.lower() in {"npm", "npm.cmd", "npm.exe"}


def test_missing_npm_has_actionable_diagnostic(monkeypatch):
    launcher = _load_launcher()
    monkeypatch.setattr(launcher.shutil, "which", lambda *_args, **_kwargs: None)

    with pytest.raises(FileNotFoundError, match="Node.js and npm"):
        launcher.build_process_specs(
            repo_root=ROOT,
            include_backend=False,
            include_frontend=True,
        )


def test_resolved_npm_executable_starts_without_shell():
    launcher = _load_launcher()
    npm_executable = launcher.resolve_npm_executable()
    spec = launcher.ProcessSpec(
        name="npm-version",
        cwd=ROOT / "photondesk" / "frontend",
        argv=[npm_executable, "--version"],
        env=dict(os.environ),
    )

    processes = launcher.start_processes([spec])
    try:
        assert launcher.wait_for_processes(processes) == 0
    finally:
        launcher.stop_processes(processes)


def test_dry_run_prints_both_commands_without_starting_processes(capsys):
    launcher = _load_launcher()

    rc = launcher.main(["--dry-run"])

    out = capsys.readouterr().out
    assert rc == 0
    assert "PhotonDesk dev launcher" in out
    assert "[backend]" in out
    assert "uvicorn photondesk.main:app" in out
    assert "[frontend]" in out
    assert "run dev -- --host 127.0.0.1 --port 3201" in out
    assert "http://127.0.0.1:3201" in out


def test_backend_only_omits_frontend():
    launcher = _load_launcher()

    specs = launcher.build_process_specs(
        repo_root=ROOT,
        include_backend=True,
        include_frontend=False,
    )

    assert [spec.name for spec in specs] == ["backend"]


def test_docs_advertise_installed_primary_and_separate_dev_launcher():
    root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    desk_readme = (ROOT / "photondesk" / "README.md").read_text(encoding="utf-8")

    assert "/photondesk/README.md)" in root_readme
    assert 'pip install -e ".[gui]"' in desk_readme
    assert "\nphotondesk\n" in desk_readme
    assert 'pip install "photontest[gui]"' not in desk_readme
    assert "python -m scripts.photondesk_dev" in desk_readme
    assert "http://127.0.0.1:3201" in desk_readme


@pytest.mark.parametrize("exit_error", [False, True])
def test_backend_runtime_discovery_lifecycle(monkeypatch, tmp_path, capsys, exit_error):
    import json
    _use_desk_backend(monkeypatch)
    from photondesk import config

    launcher = _load_launcher()
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "configured-data")
    runtime_path = config.DATA_DIR / "runtime.json"
    specs = launcher.build_process_specs(include_frontend=False, capability="dev-secret")
    monkeypatch.setattr(launcher, "build_process_specs", lambda **_kwargs: specs)
    processes = [object()]
    monkeypatch.setattr(launcher, "start_processes", lambda _specs: processes)
    stopped = []
    monkeypatch.setattr(launcher, "stop_processes", lambda procs: stopped.extend(procs))

    def wait(procs):
        assert procs == processes
        assert json.loads(runtime_path.read_text()) == {
            "url": "http://127.0.0.1:3200", "port": 3200,
            "origin": "http://127.0.0.1:3201", "capability": "dev-secret", "pid": os.getpid(),
        }
        if exit_error:
            raise RuntimeError("server failed")
        return 0

    monkeypatch.setattr(launcher, "wait_for_processes", wait)
    if exit_error:
        with pytest.raises(RuntimeError, match="server failed"):
            launcher.main(["--backend-only"])
    else:
        assert launcher.main(["--backend-only"]) == 0
    assert stopped == processes
    assert not runtime_path.exists()
    assert "dev-secret" not in capsys.readouterr().out


def test_frontend_only_does_not_publish_runtime(monkeypatch, tmp_path):
    _use_desk_backend(monkeypatch)
    from photondesk import config

    launcher = _load_launcher()
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(launcher, "validate_node_version", lambda _env: None)
    monkeypatch.setattr(launcher, "start_processes", lambda _specs: [])
    monkeypatch.setattr(launcher, "stop_processes", lambda _procs: None)

    def wait(_procs):
        assert not (tmp_path / "runtime.json").exists()
        return 0

    monkeypatch.setattr(launcher, "wait_for_processes", wait)
    assert launcher.main(["--frontend-only"]) == 0
