# backend/tests/test_sessions_api.py
"""Test session API endpoints."""

import tempfile
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from photondesk.db import init_db, get_connection
from photondesk.models import SessionCreate, SessionUpdate
from photondesk.services.session_store import SessionStore


@pytest.fixture
async def _db():
    """Shared database connection for a test."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        init_db(db_path)
        conn = get_connection(db_path)
        yield conn
        conn.close()


@pytest.fixture
async def stores(_db):
    """Return [SessionStore] sharing the test database."""
    return [SessionStore(_db)]


@pytest.fixture
async def client(_db):
    """Create test client with temp database."""
    import photondesk.main as main_module

    main_module._session_store = SessionStore(_db)

    transport = ASGITransport(app=main_module.app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    main_module._session_store = None


@pytest.mark.asyncio
async def test_create_session(client):
    resp = await client.post("/api/sessions", json={"name": "Test Session"})
    assert resp.status_code == 201
    body = resp.json()
    assert body["name"] == "Test Session"
    assert "id" in body


@pytest.mark.asyncio
async def test_create_session_with_notes(client):
    notes = "Click Run to see the demo."
    resp = await client.post(
        "/api/sessions",
        json={"name": "Momentum Demo", "notes": notes},
    )
    assert resp.status_code == 201
    assert resp.json()["notes"] == notes
    session_id = resp.json()["id"]

    get_resp = await client.get(f"/api/sessions/{session_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["notes"] == notes


@pytest.mark.asyncio
async def test_create_session_unnamed(client):
    resp = await client.post("/api/sessions", json={})
    assert resp.status_code == 201
    assert resp.json()["name"] is None


# --- X1: source_origin (guided-default vs source-preserve) ---------------


@pytest.mark.asyncio
async def test_create_config_session_origin_is_config(client):
    """A config-defined session (no source_text) records origin 'config'."""
    resp = await client.post(
        "/api/sessions",
        json={
            "name": "Config",
            "portfolio_config": {
                "name": "Config",
                "strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "0"}],
            },
        },
    )
    assert resp.status_code == 201
    sid = resp.json()["id"]
    assert resp.json()["source_origin"] == "config"

    # Persists across re-fetch (backend synthesizes source on read; origin stays).
    get_resp = await client.get(f"/api/sessions/{sid}")
    assert get_resp.json()["source_origin"] == "config"


@pytest.mark.asyncio
async def test_create_source_imported_session_origin_is_source(client):
    """A session imported from PTS source (source_text present) records 'source'."""
    resp = await client.post(
        "/api/sessions",
        json={
            "name": "Imported",
            "source_text": "Portfolio: Imported\n    Data: demo_etf\n\nStrategy: S\n    EntrySetup: C > ma_20\n    ExitRule: C < ma_20\n",
            "source_format": "pts",
        },
    )
    assert resp.status_code == 201
    sid = resp.json()["id"]
    assert resp.json()["source_origin"] == "source"

    get_resp = await client.get(f"/api/sessions/{sid}")
    assert get_resp.json()["source_origin"] == "source"


@pytest.mark.asyncio
async def test_create_session_explicit_origin_respected(client):
    """An explicit source_origin override is honored over the heuristic."""
    resp = await client.post(
        "/api/sessions",
        json={"name": "Override", "source_origin": "source"},
    )
    assert resp.status_code == 201
    assert resp.json()["source_origin"] == "source"


@pytest.mark.asyncio
async def test_default_session_origin_is_config(client):
    resp = await client.post("/api/sessions", json={"name": "Bare"})
    assert resp.status_code == 201
    assert resp.json()["source_origin"] == "config"


@pytest.mark.asyncio
async def test_list_sessions_empty(client):
    resp = await client.get("/api/sessions")
    assert resp.status_code == 200
    assert resp.json() == []


@pytest.mark.asyncio
async def test_list_sessions(client):
    await client.post("/api/sessions", json={"name": "A"})
    await client.post("/api/sessions", json={"name": "B"})
    resp = await client.get("/api/sessions")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body) == 2
    assert all(session["run_count"] == 0 for session in body)


@pytest.mark.asyncio
async def test_list_sessions_search(client):
    await client.post("/api/sessions", json={"name": "RSI Momentum"})
    await client.post("/api/sessions", json={"name": "Mean Rev"})
    resp = await client.get("/api/sessions", params={"search": "rsi"})
    assert resp.status_code == 200
    results = resp.json()
    assert len(results) == 1
    assert results[0]["name"] == "RSI Momentum"


@pytest.mark.asyncio
async def test_get_session(client):
    create_resp = await client.post("/api/sessions", json={"name": "Detail"})
    sid = create_resp.json()["id"]
    resp = await client.get(f"/api/sessions/{sid}")
    assert resp.status_code == 200
    assert resp.json()["name"] == "Detail"


@pytest.mark.asyncio
async def test_get_session_reports_removed_engine_options(client):
    """B17: options removed in 0.10 are reported on load, with result equivalence."""
    create_resp = await client.post("/api/sessions", json={
        "name": "Old options",
        "engine_options": {
            "working_orders_mode": "fill_time",
            "max_same_symbol_side_aware": False,
            "engine": "photon",
        },
    })
    sid = create_resp.json()["id"]
    removed = (await client.get(f"/api/sessions/{sid}")).json()["removed_engine_options"]
    by_key = {item["key"]: item for item in removed}
    assert set(by_key) == {"working_orders_mode", "max_same_symbol_side_aware"}
    assert by_key["working_orders_mode"]["value"] == "fill_time"
    assert by_key["working_orders_mode"]["result_equivalent"] is False
    assert "working_orders_mode" in by_key["working_orders_mode"]["message"]
    assert by_key["max_same_symbol_side_aware"]["result_equivalent"] is True

    # Dropping the keys clears the report.
    await client.put(f"/api/sessions/{sid}", json={"engine_options": {"engine": "photon"}})
    assert (await client.get(f"/api/sessions/{sid}")).json()["removed_engine_options"] == []


@pytest.mark.asyncio
async def test_get_session_reports_removed_options_from_portfolio_config(client):
    create_resp = await client.post("/api/sessions", json={
        "name": "Config options",
        "portfolio_config": {"engine_options": {"working_orders_mode": "creation_time"}},
    })
    sid = create_resp.json()["id"]
    removed = (await client.get(f"/api/sessions/{sid}")).json()["removed_engine_options"]
    assert removed == [{
        "key": "working_orders_mode",
        "value": "creation_time",
        "result_equivalent": True,
        "message": "",
    }]


@pytest.mark.asyncio
async def test_get_session_not_found(client):
    resp = await client.get("/api/sessions/nonexistent")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_update_session(client):
    create_resp = await client.post("/api/sessions", json={"name": "Old"})
    sid = create_resp.json()["id"]
    resp = await client.put(f"/api/sessions/{sid}", json={"name": "New"})
    assert resp.status_code == 200
    assert resp.json()["name"] == "New"


@pytest.mark.asyncio
async def test_update_session_not_found(client):
    resp = await client.put("/api/sessions/nonexistent", json={"name": "X"})
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_delete_session(client):
    create_resp = await client.post("/api/sessions", json={"name": "ToDelete"})
    sid = create_resp.json()["id"]
    resp = await client.delete(f"/api/sessions/{sid}")
    assert resp.status_code == 204
    get_resp = await client.get(f"/api/sessions/{sid}")
    assert get_resp.status_code == 404


@pytest.mark.asyncio
async def test_delete_session_not_found(client):
    resp = await client.delete("/api/sessions/nonexistent")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_clone_session(client):
    create_resp = await client.post(
        "/api/sessions",
        json={"name": "Original", "data_source": "flexdata:SPY"},
    )
    sid = create_resp.json()["id"]
    resp = await client.post(f"/api/sessions/{sid}/clone")
    assert resp.status_code == 201
    clone = resp.json()
    assert clone["name"] == "Original (copy)"
    assert clone["data_source"] == "flexdata:SPY"
    assert clone["id"] != sid


@pytest.mark.asyncio
async def test_clone_session_not_found(client):
    resp = await client.post("/api/sessions/nonexistent/clone")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_validate_session_uses_top_level_session_fields(client):
    create_resp = await client.post(
        "/api/sessions",
        json={
            "name": "Validate Merge",
            "portfolio_config": {
                "name": "Validate Merge",
                "strategies": [{
                    "name": "mom",
                    "side": "long",
                    "entry_setup": "True",
                    "exit_rule": "bars_held > 1",
                    "max_positions": 1,
                    "qty_type": "percent",
                    "quantity": 1,
                }],
                "initial_capital": 100000,
                "data_source": "stale_source",
                "start_date": "2010-01-01",
                "end_date": "2010-12-31",
                "engine_options": {"old": True},
            },
            "data_source": "demo_etf",
            "start_date": "2020-01-01",
            "end_date": "2020-06-01",
            "engine_options": {"engine": "advanced_fast"},
        },
    )
    sid = create_resp.json()["id"]

    with pytest.MonkeyPatch.context() as mp:
        captured = {}

        def fake_validate(portfolio_config):
            captured.update(portfolio_config)
            return {"valid": True, "errors": [], "warnings": []}

        mp.setattr("photondesk.routes.sessions._validate_with_photontest", fake_validate)
        resp = await client.post(f"/api/sessions/{sid}/validate")

    assert resp.status_code == 200
    assert captured["data_source"] == "demo_etf"
    assert captured["start_date"] == "2020-01-01"
    assert captured["end_date"] == "2020-06-01"
    assert captured["engine_options"] == {"engine": "advanced_fast"}


@pytest.mark.asyncio
async def test_create_session_with_tags(client):
    resp = await client.post("/api/sessions", json={"name": "Tagged", "tags": ["momentum", "crypto"]})
    assert resp.status_code == 201
    data = resp.json()
    assert data["tags"] == ["momentum", "crypto"]


@pytest.mark.asyncio
async def test_update_session_tags(client):
    resp = await client.post("/api/sessions", json={"name": "S1"})
    sid = resp.json()["id"]
    resp = await client.put(f"/api/sessions/{sid}", json={"tags": ["v2"]})
    assert resp.status_code == 200
    assert resp.json()["tags"] == ["v2"]


@pytest.mark.asyncio
async def test_filter_sessions_by_tag(client):
    await client.post("/api/sessions", json={"name": "A", "tags": ["momentum"]})
    await client.post("/api/sessions", json={"name": "B", "tags": ["mean_reversion"]})
    resp = await client.get("/api/sessions?tag=momentum")
    assert resp.status_code == 200
    sessions = resp.json()
    assert len(sessions) == 1
    assert sessions[0]["name"] == "A"


@pytest.mark.asyncio
async def test_toggle_favorite(client, stores):
    ss = stores[0]
    session = ss.create(SessionCreate(name="Fav Test"))
    # Initially not favorite
    resp = await client.get(f"/api/sessions/{session.id}")
    assert resp.json()["favorite"] is False

    # Set favorite
    resp = await client.put(f"/api/sessions/{session.id}", json={"favorite": True})
    assert resp.status_code == 200
    assert resp.json()["favorite"] is True

    # Verify persistence
    resp = await client.get(f"/api/sessions/{session.id}")
    assert resp.json()["favorite"] is True


@pytest.mark.asyncio
async def test_favorites_sort_first(client, stores):
    ss = stores[0]
    s1 = ss.create(SessionCreate(name="Normal"))
    s2 = ss.create(SessionCreate(name="Starred"))
    ss.update(s2.id, SessionUpdate(favorite=True))

    resp = await client.get("/api/sessions")
    data = resp.json()
    # Starred should be first
    assert data[0]["name"] == "Starred"
    assert data[1]["name"] == "Normal"


@pytest.mark.asyncio
async def test_bulk_delete_sessions(client, stores):
    session_store = stores[0]
    from photondesk.models import SessionCreate
    s1 = session_store.create(SessionCreate(name="A"))
    s2 = session_store.create(SessionCreate(name="B"))
    s3 = session_store.create(SessionCreate(name="C"))

    resp = await client.post("/api/sessions/bulk-delete", json={"ids": [s1.id, s3.id]})
    assert resp.status_code == 200
    data = resp.json()
    assert data["deleted"] == 2

    # s2 should still exist
    remaining = session_store.list()
    assert len(remaining) == 1
    assert remaining[0].id == s2.id


@pytest.mark.asyncio
async def test_bulk_delete_empty_list(client, stores):
    resp = await client.post("/api/sessions/bulk-delete", json={"ids": []})
    assert resp.status_code == 200
    assert resp.json()["deleted"] == 0


@pytest.mark.asyncio
async def test_bulk_delete_nonexistent_ids(client, stores):
    resp = await client.post("/api/sessions/bulk-delete", json={"ids": ["nope1", "nope2"]})
    assert resp.status_code == 200
    assert resp.json()["deleted"] == 0


# --- Source sync API ---


@pytest.mark.asyncio
async def test_update_session_source_syncs_valid_pts(client):
    create = await client.post("/api/sessions", json={"name": "DSL"})
    sid = create.json()["id"]
    resp = await client.put(
        f"/api/sessions/{sid}/source",
        json={
            "source_text": "Portfolio: DSL\n    Data: demo_etf\n\nStrategy: S\n    EntrySetup: C > ma_20\n    ExitRule: C < ma_20\n",
            "source_format": "pts",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["source_sync_status"] == "synced"
    assert body["portfolio_config"]["name"] == "DSL"
    assert body["data_source"] == "demo_etf"


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["the script", "the guided form"])
async def test_what_is_taken_out_of_a_portfolio_is_out_of_the_run(client, how):
    from photondesk.routes.sessions import _build_effective_portfolio_config

    run_settings = {"data_source": "demo_etf", "start_date": "2022-01-01", "end_date": "2022-12-31", "engine_options": {"slippage_bps": 50}}
    config = {"name": "P", "strategies": [{"name": "S", "entry_setup": "C > ma_20", "exit_rule": "C < ma_20"}], **run_settings}
    session = (await client.post("/api/sessions", json={"name": "P", "portfolio_config": config, **run_settings})).json()
    text = (await client.get(f"/api/sessions/{session['id']}")).json()["source_text"]
    if how == "the script":
        kept = [line for line in text.splitlines() if "StartDate" not in line and "EndDate" not in line and "lippage" not in line]
        assert len(kept) == len(text.splitlines()) - 3
        resp = await client.put(f"/api/sessions/{session['id']}/source", json={"source_text": "\n".join(kept), "source_format": "pts"})
        assert resp.json()["source_sync_status"] == "synced"
    else:
        less = {key: value for key, value in config.items() if key not in ("start_date", "end_date", "engine_options")}
        resp = await client.put(f"/api/sessions/{session['id']}", json={
            "portfolio_config": less, "start_date": None, "end_date": None, "engine_options": None})
        assert "StartDate" not in resp.json()["source_text"]
    from photondesk.main import _session_store

    used = _build_effective_portfolio_config(_session_store.get(session["id"]))
    assert used["data_source"] == "demo_etf"
    assert {key: used.get(key) for key in ("start_date", "end_date", "engine_options")} == {
        "start_date": None, "end_date": None, "engine_options": None}


@pytest.mark.asyncio
async def test_update_session_source_persists_invalid_pts_as_draft(client):
    create = await client.post(
        "/api/sessions",
        json={
            "name": "DSL",
            "portfolio_config": {
                "name": "DSL",
                "strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "0"}],
            },
        },
    )
    sid = create.json()["id"]
    resp = await client.put(
        f"/api/sessions/{sid}/source",
        json={"source_text": "Portfolio: Broken\nStrategy:", "source_format": "pts"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["source_sync_status"] == "invalid"
    assert body["portfolio_config"]["name"] == "DSL"
    assert len(body["source_diagnostics"]) > 0


@pytest.mark.asyncio
async def test_update_session_source_keeps_session_and_portfolio_names_aligned(client):
    create = await client.post("/api/sessions", json={"name": "Old Name"})
    sid = create.json()["id"]
    resp = await client.put(
        f"/api/sessions/{sid}/source",
        json={
            "source_text": "Portfolio: New Name\n    Data: demo_etf\n\nStrategy: S\n    EntrySetup: 1\n    ExitRule: 0\n",
            "source_format": "pts",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["name"] == "New Name"
    assert body["portfolio_config"]["name"] == "New Name"


@pytest.mark.asyncio
async def test_update_session_source_not_found(client):
    resp = await client.put(
        "/api/sessions/nonexistent/source",
        json={"source_text": "Portfolio: X\n", "source_format": "pts"},
    )
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_validate_rejects_when_source_is_invalid(client):
    create = await client.post("/api/sessions", json={"name": "Invalid Source"})
    sid = create.json()["id"]
    await client.put(
        f"/api/sessions/{sid}/source",
        json={"source_text": "Portfolio: Broken\nStrategy:", "source_format": "pts"},
    )
    resp = await client.post(f"/api/sessions/{sid}/validate")
    assert resp.status_code == 200
    body = resp.json()
    assert body["valid"] is False
    assert any("fix or revert" in e["message"].lower() for e in body["errors"])


@pytest.mark.asyncio
async def test_update_session_source_json_format(client):
    create = await client.post("/api/sessions", json={"name": "JSON Test"})
    sid = create.json()["id"]
    import json
    source = json.dumps({
        "name": "JSON Test",
        "strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "0"}],
    })
    resp = await client.put(
        f"/api/sessions/{sid}/source",
        json={"source_text": source, "source_format": "json"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["portfolio_config"]["name"] == "JSON Test"


@pytest.mark.asyncio
async def test_update_session_source_invalid_json(client):
    create = await client.post("/api/sessions", json={"name": "Bad JSON"})
    sid = create.json()["id"]
    resp = await client.put(
        f"/api/sessions/{sid}/source",
        json={"source_text": "not valid json {{{", "source_format": "json"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["source_sync_status"] == "invalid"
    assert len(body["source_diagnostics"]) > 0


# --- Regenerate source ---


@pytest.mark.asyncio
async def test_regenerate_source_produces_pts_from_config(client):
    """After JSON editing, regenerate-source should produce valid PTS from portfolio_config."""
    import json as _json
    create = await client.post("/api/sessions", json={
        "name": "Regen",
        "portfolio_config": {
            "name": "Regen",
            "strategies": [{"name": "S1", "entry_setup": "C > ma_20", "exit_rule": "C < ma_20"}],
            "data_source": "demo_etf",
        },
    })
    sid = create.json()["id"]
    # Switch to JSON (simulating frontend flow)
    json_text = _json.dumps(create.json()["portfolio_config"])
    await client.put(f"/api/sessions/{sid}/source", json={
        "source_text": json_text, "source_format": "json",
    })
    # Now regenerate PTS
    resp = await client.post(f"/api/sessions/{sid}/regenerate-source")
    assert resp.status_code == 200
    body = resp.json()
    assert body["source_format"] == "pts"
    assert body["source_sync_status"] == "synced"
    assert "Portfolio:" in body["source_text"]
    assert "Strategy:" in body["source_text"]


@pytest.mark.asyncio
async def test_portfolio_without_a_pts_script_stays_runnable(client):
    """PTS cannot write strategy groups; the stored portfolio still runs, nothing is dropped."""
    groups = [{"name": "Core", "strategies": ["S1"]}]
    metadata = {"SPY": {"price_currency": "USD", "point_value": 1.0, "tick_size": 0.01}}
    create = await client.post("/api/sessions", json={
        "name": "Grouped",
        "portfolio_config": {
            "name": "Grouped",
            "strategies": [{"name": "S1", "entry_setup": "C > ma_20", "exit_rule": "C < ma_20"}],
            "data_source": "demo_etf",
            "groups": groups,
            "engine_options": {"instrument_metadata_by_symbol": metadata},
        },
    })
    sid = create.json()["id"]

    for resp in (await client.get(f"/api/sessions/{sid}"),
                 await client.post(f"/api/sessions/{sid}/regenerate-source")):
        assert resp.status_code == 200
        body = resp.json()
        assert body["source_sync_status"] == "synced"
        assert not body["source_text"]
        assert [d["level"] for d in body["source_diagnostics"]] == ["warning"]
        assert "groups" in body["source_diagnostics"][0]["message"]
        assert body["portfolio_config"]["groups"] == groups
        assert body["portfolio_config"]["engine_options"]["instrument_metadata_by_symbol"] == metadata

    validation = (await client.post(f"/api/sessions/{sid}/validate")).json()
    assert validation["valid"], validation["errors"]


@pytest.mark.asyncio
async def test_regenerate_source_not_found(client):
    resp = await client.post("/api/sessions/nonexistent/regenerate-source")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_regenerate_source_empty_config(client):
    """Regenerate on a session with no config should still return 200 with pts format."""
    create = await client.post("/api/sessions", json={"name": "Empty"})
    sid = create.json()["id"]
    resp = await client.post(f"/api/sessions/{sid}/regenerate-source")
    assert resp.status_code == 200
    body = resp.json()
    assert body["source_format"] == "pts"


# --- Guided edit after a source edit (Phase 3 leftover) ---

_GUIDED_PTS = (
    "// my notes\n"
    "Portfolio: Guided\n    Data: demo_etf\n\n"
    "Strategy: S\n    EntrySetup: C > ma_20\n    ExitRule: C < ma_20\n"
)


@pytest.mark.asyncio
async def test_guided_edit_after_source_edit_rewrites_the_stored_source(client):
    sid = (await client.post("/api/sessions", json={"name": "Guided"})).json()["id"]
    synced = (await client.put(f"/api/sessions/{sid}/source", json={
        "source_text": _GUIDED_PTS, "source_format": "pts",
    })).json()
    config = synced["portfolio_config"]
    config["strategies"][0]["entry_setup"] = "C > ma_50"
    resp = await client.put(f"/api/sessions/{sid}", json={"portfolio_config": config})
    assert resp.status_code == 200
    body = resp.json()
    assert "ma_50" in body["source_text"]
    assert "ma_20 " not in body["source_text"].split("EntrySetup")[1].splitlines()[0]
    assert body["source_sync_status"] == "synced"
    # Reading the session back gives the same, current text.
    again = (await client.get(f"/api/sessions/{sid}")).json()
    assert again["source_text"] == body["source_text"]


@pytest.mark.asyncio
async def test_unchanged_guided_save_keeps_the_source_text(client):
    sid = (await client.post("/api/sessions", json={"name": "Guided"})).json()["id"]
    synced = (await client.put(f"/api/sessions/{sid}/source", json={
        "source_text": _GUIDED_PTS, "source_format": "pts",
    })).json()
    # The flush before a run sends the same config back: comments survive.
    resp = await client.put(f"/api/sessions/{sid}", json={
        "portfolio_config": synced["portfolio_config"],
        "data_source": synced["data_source"],
    })
    assert resp.json()["source_text"] == _GUIDED_PTS
