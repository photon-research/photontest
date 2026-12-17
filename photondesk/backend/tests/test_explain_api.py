"""The trade "Why?" endpoint (X-IDEA-01) reruns a run's frozen config with a one-date trace."""

import pytest
from httpx import ASGITransport, AsyncClient

import photondesk.main as main_module
from photondesk.db import get_connection, init_db
from photondesk.main import app
from photondesk.models import SessionCreate
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore


def _config() -> dict:
    # demo_etf on 2021-01-01 closes IWM > QQQ > SPY; with one slot IWM enters on 2021-01-04.
    return {
        "name": "ExplainTest",
        "strategies": [{"name": "S1", "side": "long", "entry_setup": "C > 0", "setup_score": "C",
                        "exit_rule": "bars_held >= 1", "max_positions": 1, "qty_type": "percent",
                        "quantity": 0.5, "indicators": []}],
        "initial_capital": 100000,
        "data_source": "demo_etf",
        "start_date": "2021-01-01",
        "end_date": "2021-02-01",
        # Only the realtest selector records its candidate order, so only it gives a rank.
        "engine_options": {"selector_mode": "realtest"},
    }


@pytest.fixture()
def stores(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    session_store, run_store = SessionStore(conn), RunStore(conn)
    main_module._session_store, main_module._run_store = session_store, run_store
    yield session_store, run_store
    conn.close()
    main_module._session_store = main_module._run_store = None


@pytest.fixture()
def client():
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


@pytest.mark.asyncio
async def test_explain_route_reruns_the_frozen_run_config(client, stores):
    session_store, run_store = stores
    cfg = _config()
    session = session_store.create(SessionCreate(name="Explain", portfolio_config=cfg))
    run = run_store.create_run(session.id, cfg, cfg["data_source"])
    url = f"/api/sessions/{session.id}/runs/{run.id}/explain"

    filled = await client.post(url, json={"strategy": "S1", "symbol": "IWM", "date": "2021-01-04"})
    assert filled.status_code == 200, filled.text
    body = filled.json()
    assert body["decision"] == "filled" and body["rank"] == 1
    assert body["sizing"]["sizing_final_shares"] == pytest.approx(body["trade"]["shares"])
    assert body["exit"]["exit_rule"] == "bars_held >= 1"

    rejected = (await client.post(url, json={"strategy": "S1", "symbol": "QQQ", "date": "2021-01-04"})).json()
    assert rejected["decision"] == "rejected" and rejected["rank"] == 2
    assert rejected["score"] < rejected["cutoff_score"]

    not_a_bar = await client.post(url, json={"strategy": "S1", "symbol": "IWM", "date": "2021-01-03"})
    assert not_a_bar.status_code == 400 and "not a bar" in not_a_bar.json()["detail"]
    missing = await client.post(f"/api/sessions/{session.id}/runs/nope/explain",
                                json={"strategy": "S1", "symbol": "IWM", "date": "2021-01-04"})
    assert missing.status_code == 404
