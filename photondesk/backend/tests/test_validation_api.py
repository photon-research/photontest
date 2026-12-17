"""Test session validation endpoint."""
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

from photondesk.db import init_db, get_connection
from photondesk.services.session_store import SessionStore


@pytest.fixture
async def client():
    import photondesk.main as main_module
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        init_db(db_path)
        conn = get_connection(db_path)
        main_module._session_store = SessionStore(conn)
        transport = ASGITransport(app=main_module.app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            yield c
        conn.close()
        main_module._session_store = None


@pytest.mark.asyncio
async def test_validate_returns_404_for_missing_session(client):
    resp = await client.post("/api/sessions/nonexistent/validate")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_validate_returns_error_when_no_strategies(client):
    # Create session with empty config
    create_resp = await client.post("/api/sessions", json={"name": "Empty"})
    sid = create_resp.json()["id"]
    resp = await client.post(f"/api/sessions/{sid}/validate")
    body = resp.json()
    assert resp.status_code == 200
    assert body["valid"] is False
    assert len(body["errors"]) > 0
    assert "strategies" in body["errors"][0]["message"].lower() or "strateg" in body["errors"][0]["message"].lower()


@pytest.mark.asyncio
async def test_validate_returns_valid_when_photontest_not_installed(client):
    # Create session with valid-looking config
    config = {
        "strategies": [{"name": "S1", "entry_setup": "C > ma_20", "exit_rule": "C < ma_20"}],
    }
    create_resp = await client.post("/api/sessions", json={"name": "Test", "portfolio_config": config})
    sid = create_resp.json()["id"]

    # Mock ImportError for photontest
    with patch("photondesk.routes.sessions._validate_with_photontest", side_effect=ImportError):
        resp = await client.post(f"/api/sessions/{sid}/validate")
    body = resp.json()
    assert resp.status_code == 200
    assert body["valid"] is True


@pytest.mark.asyncio
async def test_validate_returns_errors_from_validator(client):
    config = {
        "strategies": [{"name": "S1", "entry_setup": "C > ma_20", "exit_rule": "C < ma_20"}],
    }
    create_resp = await client.post("/api/sessions", json={"name": "Test", "portfolio_config": config})
    sid = create_resp.json()["id"]

    mock_result = {"valid": False, "errors": ["entry_setup has unknown indicator foo_bar"], "warnings": ["quantity > 1"]}
    with patch("photondesk.routes.sessions._validate_with_photontest", return_value=mock_result):
        resp = await client.post(f"/api/sessions/{sid}/validate")
    body = resp.json()
    assert resp.status_code == 200
    assert body["valid"] is False
    assert len(body["errors"]) == 1
    assert "foo_bar" in body["errors"][0]["message"]
    assert len(body["warnings"]) == 1


def test_validate_with_photontest_uses_configured_engine(monkeypatch):
    from photondesk.routes.sessions import _validate_with_photontest
    from photontest.app_services.adapters import photontest_adapter

    captured = {}

    def fake_validate_portfolio_config(config, engine="photon"):
        captured["engine"] = engine
        return {"valid": True, "errors": [], "warnings": []}

    # Patch the canonical path the route actually imports.
    monkeypatch.setattr(
        photontest_adapter, "validate_portfolio_config", fake_validate_portfolio_config
    )

    result = _validate_with_photontest(
        {
            "name": "Cfg",
            "strategies": [{"name": "S1", "entry_setup": "1", "exit_rule": "0"}],
            "engine_options": {"engine": "advanced_fast"},
        }
    )

    assert result["valid"] is True
    assert captured["engine"] == "advanced_fast"



@pytest.mark.asyncio
async def test_validate_does_not_flag_columns_the_data_file_has(client, tmp_path):
    import pandas as pd

    data = tmp_path / "prepared.parquet"
    idx = pd.MultiIndex.from_tuples([(pd.Timestamp("2020-01-02"), "QQQ")], names=["date", "symbol"])
    pd.DataFrame({"O": [1.0], "H": [1.0], "L": [1.0], "C": [1.0], "V": [1.0], "b2_ibs": [0.1]},
                 index=idx).to_parquet(data)
    config = {
        "name": "Cols",
        "data_source": str(data),
        "strategies": [{"name": "S1", "entry_setup": "b2_ibs < 0.2 and b2_typo > 0", "exit_rule": "C > H[1]"}],
    }
    sid = (await client.post("/api/sessions", json={"name": "Cols", "portfolio_config": config})).json()["id"]
    body = (await client.post(f"/api/sessions/{sid}/validate")).json()
    messages = " ".join(w["message"] for w in body["warnings"])
    assert "'b2_ibs'" not in messages
    assert "'b2_typo'" in messages


def test_known_column_notes_are_dropped_case_insensitively():
    from photontest.app_services.adapters.photontest_adapter import drop_known_column_notes, peek_data_columns

    notes = [
        "s.entry_setup: Unknown identifier 'B2_IBS' - is this a custom column?",
        "s.entry_setup: Unknown identifier 'other' - is this a custom column?",
        "s: quantity 2 > 1 for percent",
    ]
    assert drop_known_column_notes(notes, ["O", "b2_ibs"]) == notes[1:]
    assert peek_data_columns("demo_etf") is None
