"""Tests for the run OHLC bars endpoint (P0-3).

Runs a REAL backtest via RunManager (demo_etf) so the bars endpoint exercises the
true adapter.load_data path. Run with the ROOT venv:
  cd photondesk/backend && \
    .venv/bin/python -m pytest -q tests/test_bars_api.py
"""

import pytest
from httpx import ASGITransport, AsyncClient

import photondesk.main as main_module
from photondesk.db import get_connection, init_db
from photondesk.main import app
from photondesk.models import SessionCreate
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore
from photondesk.services.run_manager import RunManager


@pytest.fixture()
def stores(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    session_store = SessionStore(conn)
    run_store = RunStore(conn)
    run_manager = RunManager(run_store)
    main_module._session_store = session_store
    main_module._run_store = run_store
    main_module._run_manager = run_manager
    yield session_store, run_store, run_manager
    conn.close()
    main_module._session_store = None
    main_module._run_store = None
    main_module._run_manager = None


@pytest.fixture()
def client():
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


@pytest.fixture()
def seed_completed_run_with_trades(stores):
    """Run a real demo_etf backtest; return (session_id, run_id, a-traded-symbol)."""
    session_store, run_store, run_manager = stores
    portfolio_config = {
        "name": "BarsTest",
        "description": "",
        "strategies": [
            {
                "name": "RSI2",
                "side": "long",
                "entry_setup": "RSI(2) < 15",
                "exit_rule": "RSI(2) > 50",
                "max_positions": 5,
                "qty_type": "percent",
                "quantity": 0.2,
                "indicators": [],
            }
        ],
        "initial_capital": 100000,
        "data_source": "demo_etf",
        "start_date": "2020-01-01",
        "end_date": "2022-01-01",
        "engine_options": {},
    }
    session = session_store.create(SessionCreate(
        name="BarsTest",
        portfolio_config=portfolio_config,
        data_source="demo_etf",
        start_date="2020-01-01",
        end_date="2022-01-01",
    ))
    run = run_manager.execute_run(session.id, portfolio_config)
    assert run.status == "completed", f"backtest failed: {run.error_message}"
    trades = run.trades or []
    assert trades, "expected the demo backtest to produce trades"
    symbol = trades[0]["symbol"]
    return session.id, run.id, symbol


@pytest.mark.asyncio
async def test_get_run_bars(client, seed_completed_run_with_trades):
    sid, rid, sym = seed_completed_run_with_trades
    r = await client.get(f"/api/sessions/{sid}/runs/{rid}/bars?symbol={sym}")
    assert r.status_code == 200
    body = r.json()
    assert body["symbol"] == sym
    assert len(body["bars"]) > 0
    assert all(
        set(b) >= {"time", "open", "high", "low", "close"} for b in body["bars"]
    )
    first = body["bars"][0]
    assert isinstance(first["time"], str)
    assert isinstance(first["open"], (int, float))


@pytest.mark.asyncio
async def test_get_run_bars_run_not_found(client, seed_completed_run_with_trades):
    sid, _rid, sym = seed_completed_run_with_trades
    r = await client.get(f"/api/sessions/{sid}/runs/doesnotexist/bars?symbol={sym}")
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_get_run_bars_unknown_symbol_empty(client, seed_completed_run_with_trades):
    sid, rid, _sym = seed_completed_run_with_trades
    r = await client.get(f"/api/sessions/{sid}/runs/{rid}/bars?symbol=ZZZZ_NOPE")
    assert r.status_code == 200
    body = r.json()
    assert body["symbol"] == "ZZZZ_NOPE"
    assert body["bars"] == []


@pytest.mark.asyncio
async def test_get_run_bars_date_range(client, seed_completed_run_with_trades):
    sid, rid, sym = seed_completed_run_with_trades
    r = await client.get(
        f"/api/sessions/{sid}/runs/{rid}/bars"
        f"?symbol={sym}&start=2020-06-01&end=2020-06-30"
    )
    assert r.status_code == 200
    body = r.json()
    times = [b["time"] for b in body["bars"]]
    assert times, "expected bars within the requested range"
    assert all("2020-06-01" <= t <= "2020-06-30" for t in times)
