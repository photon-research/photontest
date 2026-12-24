from __future__ import annotations

import hashlib
import json
from pathlib import Path
import runpy
import sys
import tomllib

import pytest
from fastapi import WebSocket


ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "photondesk" / "backend"


@pytest.fixture(autouse=True)
def _backend_on_path(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(BACKEND))
    # Earlier full-suite tests may have imported the repository-root
    # ``photondesk/`` directory as a namespace package. A cached namespace does
    # not discover the real backend package after syspath_prepend, so isolate the
    # module cache as well as sys.path for every installed-runtime test.
    for name in sorted(
        key for key in sys.modules if key == "photondesk" or key.startswith("photondesk.")
    ):
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield
    for name in sorted(
        key for key in sys.modules if key == "photondesk" or key.startswith("photondesk.")
    ):
        sys.modules.pop(name, None)


def test_asset_manifest_accepts_exact_tree(tmp_path: Path):
    from photondesk.assets import build_manifest, validate_assets

    (tmp_path / "index.html").write_text("<html>ok</html>", encoding="utf-8")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "app.js").write_bytes(b"console.log('ok')")
    manifest = build_manifest(tmp_path, product_version="1.2.3")
    (tmp_path / "asset-manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )

    validated = validate_assets(tmp_path, expected_version="1.2.3")

    assert validated == manifest
    assert manifest["files"]["index.html"] == hashlib.sha256(
        b"<html>ok</html>"
    ).hexdigest()


def test_checked_in_asset_manifest_matches_current_static_tree():
    from photondesk.assets import validate_assets

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    static = BACKEND / "photondesk" / "static"

    validated = validate_assets(
        static, expected_version=project["project"]["version"]
    )

    assert "index.html" in validated["files"]


def test_the_service_worker_leaves_the_page_itself_to_the_server():
    """The page's answer sets the launch cookie. A page from the worker's cache keeps the last launch's cookie, so a
    Desk restarted on the same port refused every call."""
    worker = (BACKEND / "photondesk" / "static" / "sw.js").read_text(encoding="utf-8")

    assert "precacheAndRoute" in worker
    assert "index.html" not in worker and "NavigationRoute" not in worker


def test_installed_smoke_accepts_windows_ctrl_break_exit_code():
    smoke = runpy.run_path(str(ROOT / "scripts" / "smoke_photondesk_installed.py"))

    assert 0xC000013A in smoke["_clean_exit_codes"]("nt")


@pytest.mark.parametrize("mutation", ["missing", "changed", "extra", "version"])
def test_asset_manifest_fails_closed(tmp_path: Path, mutation: str):
    from photondesk.assets import AssetIntegrityError, build_manifest, validate_assets

    (tmp_path / "index.html").write_text("ok", encoding="utf-8")
    manifest = build_manifest(tmp_path, product_version="1.2.3")
    (tmp_path / "asset-manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    if mutation == "missing":
        (tmp_path / "index.html").unlink()
    elif mutation == "changed":
        (tmp_path / "index.html").write_text("changed", encoding="utf-8")
    elif mutation == "extra":
        (tmp_path / "unexpected.js").write_text("surprise", encoding="utf-8")

    with pytest.raises(AssetIntegrityError):
        validate_assets(
            tmp_path,
            expected_version="9.9.9" if mutation == "version" else "1.2.3",
        )


def test_local_security_requires_capability_for_api_and_ws():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from photondesk.security import LocalCapabilityMiddleware

    app = FastAPI()
    app.add_middleware(
        LocalCapabilityMiddleware,
        capability="secret",
        allowed_hosts={"testserver"},
        allowed_origins={"http://testserver"},
    )

    @app.get("/api/value")
    async def value():
        return {"ok": True}

    @app.post("/api/value")
    async def mutate_value():
        return {"ok": True}

    @app.websocket("/ws/value")
    async def ws_value(ws: WebSocket):
        await ws.accept()
        await ws.send_text("ok")

    client = TestClient(app)
    assert client.get("/api/value").status_code == 403
    client.cookies.set("photondesk_capability", "secret")
    assert (
        client.get(
            "/api/value",
            headers={"Origin": "http://evil.invalid"},
        ).status_code
        == 403
    )
    assert (
        client.get(
            "/api/value",
            headers={"Origin": "http://testserver"},
        ).status_code
        == 200
    )
    assert client.post("/api/value").status_code == 403
    assert (
        client.post(
            "/api/value", headers={"Origin": "http://testserver"}
        ).status_code
        == 200
    )
    client.cookies.clear()
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/value"):
            pass
    client.cookies.set("photondesk_capability", "secret")
    with client.websocket_connect(
        "/ws/value",
        headers={
            "origin": "http://testserver",
            "cookie": "photondesk_capability=secret",
        },
    ) as websocket:
        assert websocket.receive_text() == "ok"


def test_local_security_policy_is_shared_with_core():
    from photondesk.security import LocalCapabilityPolicy as desk_policy
    from photontest.local_security import LocalCapabilityPolicy as core_policy

    assert desk_policy is core_policy


def test_development_app_installs_capability_policy_when_launcher_configures_it(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("PHOTONDESK_CAPABILITY_TOKEN", "dev-secret")
    monkeypatch.setenv("PHOTONDESK_ALLOWED_HOST", "testserver")
    monkeypatch.setenv("PHOTONDESK_ORIGIN", "http://127.0.0.1:3201")
    monkeypatch.delenv("PHOTONDESK_SERVE_STATIC", raising=False)

    import photondesk.main as main

    client = TestClient(main.app)
    assert client.get("/api/health").status_code == 403
    assert (
        client.get(
            "/api/health",
            headers={
                "X-PhotonDesk-Capability": "dev-secret",
                "Origin": "http://127.0.0.1:3201",
            },
        ).status_code
        == 200
    )


def test_product_version_needs_no_tomllib(monkeypatch):
    """A7-01: Python 3.10 has no tomllib; the version comes from the imported package."""
    import photontest
    import photondesk.main as main

    monkeypatch.setitem(sys.modules, "tomllib", None)
    assert main._product_version() == photontest.__version__


def test_launcher_rejects_non_loopback_and_builds_ephemeral_server(monkeypatch):
    from photondesk import launcher
    from photondesk.launcher import LauncherConfig, validate_host

    assert validate_host("127.0.0.1") == "127.0.0.1"
    assert validate_host("localhost") == "localhost"
    with pytest.raises(ValueError, match="loopback"):
        validate_host("0.0.0.0")
    with pytest.raises(ValueError, match="loopback"):
        LauncherConfig(host="192.0.2.1")

    class StartedServer:
        started = True
        should_exit = False

    monkeypatch.setattr(launcher.webbrowser, "open", lambda _url: False)
    launcher._open_when_ready(StartedServer(), "http://127.0.0.1:1234")


def test_launch_capabilities_are_not_interchangeable():
    from starlette.datastructures import Headers

    from photondesk.security import _has_capability

    first = Headers({"cookie": "photondesk_capability=first"})
    second = Headers({"cookie": "photondesk_capability=second"})
    assert _has_capability(first, "first")
    assert not _has_capability(first, "second")
    assert _has_capability(second, "second")
    assert not _has_capability(second, "first")


def test_project_exposes_photondesk_as_the_only_supported_gui_script():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = project["project"]["scripts"]

    assert scripts["photondesk"] == "photondesk.launcher:main"
    assert "photontest-gui" not in scripts
    assert "fastapi>=0.115.0" in project["project"]["optional-dependencies"]["gui"]
    assert "uvicorn[standard]>=0.34.0" in project["project"]["optional-dependencies"]["gui"]
    # The legacy_gui extra was removed with the NiceGUI app (2026-07-30); its absence is
    # part of the "only supported GUI" claim.
    assert "legacy_gui" not in project["project"]["optional-dependencies"]
