"""Default data for RTS scripts: the shared default_data setting, shown and edited in Desk."""
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from photondesk.routes.settings import router


@pytest.fixture()
def settings_file(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    monkeypatch.setenv("PHOTONTEST_GUI_SETTINGS_PATH", str(path))
    monkeypatch.delenv("PHOTONTEST_DEFAULT_DATA", raising=False)
    return path


@pytest.fixture()
def http():
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_set_and_clear_default_data_keeps_other_settings(http, settings_file, tmp_path):
    settings_file.write_text(json.dumps({"ui": {"theme": "light"}, "metrics": {"hide_zero_metrics": False}}))
    bars = tmp_path / "bars.parquet"
    bars.write_bytes(b"PAR1")
    assert http.get("/api/settings/default-data").json() == {"default_data": None, "effective": None, "error": None}

    body = http.put("/api/settings/default-data", json={"path": str(bars)}).json()
    assert body["default_data"] == {"kind": "parquet", "path": str(bars)}
    assert body["effective"] == {"kind": "parquet", "path": str(bars), "origin": "default_data setting"}
    saved = json.loads(settings_file.read_text())
    assert saved["ui"] == {"theme": "light"} and saved["metrics"] == {"hide_zero_metrics": False}

    # The same setting the CLI, MCP and runs read.
    from photontest.rts_check import resolve_default_data

    assert resolve_default_data()["path"] == str(bars)

    yahoo = http.put("/api/settings/default-data", json={"path": "yahoo:SPY, QQQ"}).json()
    assert yahoo["default_data"] == {"kind": "yahoo", "symbols": ["SPY", "QQQ"]}

    cleared = http.put("/api/settings/default-data", json={"path": None}).json()
    assert cleared["default_data"] is None and cleared["effective"] is None
    assert json.loads(settings_file.read_text())["ui"] == {"theme": "light"}


def test_csv_folder_is_accepted_and_bad_paths_refused(http, settings_file, tmp_path):
    folder = tmp_path / "csvs"
    folder.mkdir()
    assert http.put("/api/settings/default-data", json={"path": str(folder)}).json()["default_data"] == {
        "kind": "csv", "path": str(folder),
    }
    assert http.put("/api/settings/default-data", json={"path": str(tmp_path / "nope.csv")}).status_code == 422
    doc = tmp_path / "notes.docx"
    doc.write_text("x")
    assert http.put("/api/settings/default-data", json={"path": str(doc)}).status_code == 422
    # Refusals leave the saved value alone.
    assert http.get("/api/settings/default-data").json()["default_data"]["path"] == str(folder)


def test_environment_override_is_reported(http, settings_file, tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTONTEST_DEFAULT_DATA", str(tmp_path / "env.csv"))
    body = http.get("/api/settings/default-data").json()
    assert body["default_data"] is None
    assert body["effective"]["origin"] == "PHOTONTEST_DEFAULT_DATA"
