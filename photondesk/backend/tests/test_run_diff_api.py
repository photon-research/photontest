"""Tests for run diff endpoints."""

import pytest
from httpx import ASGITransport, AsyncClient

import photondesk.main as main_module
from photondesk.db import get_connection, init_db
from photondesk.main import app
from photondesk.models import SessionCreate
from photondesk.services.run_manager import RunManager
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore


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


@pytest.mark.asyncio
async def test_diff_runs_global_cross_session(client, stores):
    """Cross-session diff works via the global endpoint."""
    session_store, run_store, _ = stores
    s1 = session_store.create(SessionCreate(name="A", portfolio_config={"initial_capital": 100000}))
    s2 = session_store.create(SessionCreate(name="B", portfolio_config={"initial_capital": 200000}))
    r1 = run_store.create_run(s1.id, {"initial_capital": 100000}, "demo_etf")
    r2 = run_store.create_run(s2.id, {"initial_capital": 200000}, "demo_etf")

    resp = await client.get(f"/api/runs/{r1.id}/diff/{r2.id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["run_a_id"] == r1.id
    assert data["run_b_id"] == r2.id
    assert "metrics_diff" in data
    assert "config_diff" in data


@pytest.mark.asyncio
async def test_diff_runs_global_config_diff(client, stores):
    """Global diff surfaces config differences between runs from different sessions."""
    session_store, run_store, _ = stores
    s1 = session_store.create(SessionCreate(name="S1"))
    s2 = session_store.create(SessionCreate(name="S2"))
    r1 = run_store.create_run(s1.id, {"initial_capital": 100000}, "demo_etf")
    r2 = run_store.create_run(s2.id, {"initial_capital": 200000}, "demo_etf")

    resp = await client.get(f"/api/runs/{r1.id}/diff/{r2.id}")
    assert resp.status_code == 200
    data = resp.json()

    config_diff = data["config_diff"]
    diff_keys = {d["key"] for d in config_diff}
    assert "initial_capital" in diff_keys

    capital_diff = next(d for d in config_diff if d["key"] == "initial_capital")
    assert capital_diff["run_a"] == 100000
    assert capital_diff["run_b"] == 200000


@pytest.mark.asyncio
async def test_diff_runs_global_metrics_diff(client, stores):
    """Global diff correctly computes metric deltas."""
    session_store, run_store, _ = stores
    s1 = session_store.create(SessionCreate(name="S1"))
    s2 = session_store.create(SessionCreate(name="S2"))
    r1 = run_store.create_run(s1.id, {}, "demo_etf")
    r2 = run_store.create_run(s2.id, {}, "demo_etf")
    run_store.complete_run(
        r1.id,
        metrics={"Sharpe": 1.5, "CAGR": 0.10},
        equity_series={"dates": [], "curves": {}},
        trades=[],
        duration_ms=100,
    )
    run_store.complete_run(
        r2.id,
        metrics={"Sharpe": 1.8, "CAGR": 0.15},
        equity_series={"dates": [], "curves": {}},
        trades=[],
        duration_ms=120,
    )

    resp = await client.get(f"/api/runs/{r1.id}/diff/{r2.id}")
    assert resp.status_code == 200
    data = resp.json()

    sharpe = data["metrics_diff"]["Sharpe"]
    assert sharpe["run_a"] == 1.5
    assert sharpe["run_b"] == 1.8
    assert abs(sharpe["delta"] - 0.3) < 1e-5

    cagr = data["metrics_diff"]["CAGR"]
    assert abs(cagr["delta"] - 0.05) < 1e-5


@pytest.mark.asyncio
async def test_diff_runs_global_not_found(client, stores):
    """Global diff returns 404 for missing runs."""
    resp = await client.get("/api/runs/nonexistent_a/diff/nonexistent_b")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_diff_runs_global_run_b_not_found(client, stores):
    """Global diff returns 404 when run_b doesn't exist."""
    session_store, run_store, _ = stores
    s1 = session_store.create(SessionCreate(name="S1"))
    r1 = run_store.create_run(s1.id, {}, "demo_etf")

    resp = await client.get(f"/api/runs/{r1.id}/diff/nonexistent_b")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_diff_runs_global_same_session(client, stores):
    """Global diff also works for runs within the same session."""
    session_store, run_store, _ = stores
    s1 = session_store.create(SessionCreate(name="S1"))
    r1 = run_store.create_run(s1.id, {"initial_capital": 100000}, "demo_etf")
    r2 = run_store.create_run(s1.id, {"initial_capital": 200000}, "demo_etf")

    resp = await client.get(f"/api/runs/{r1.id}/diff/{r2.id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["run_a_number"] == 1
    assert data["run_b_number"] == 2
