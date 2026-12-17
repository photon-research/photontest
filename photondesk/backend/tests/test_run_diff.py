"""Tests for run diff endpoint."""

import pytest
from httpx import ASGITransport, AsyncClient

import photondesk.main as main_module
from photondesk.db import get_connection, init_db
from photondesk.main import app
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
def session_id(stores):
    session_store = stores[0]
    from photondesk.models import SessionCreate
    session = session_store.create(SessionCreate(name="DiffTest"))
    return session.id


@pytest.fixture()
def client():
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


@pytest.mark.asyncio
async def test_diff_returns_metrics_comparison(client, stores, session_id):
    """Two completed runs with different metrics produce correct metrics_diff."""
    run_store = stores[1]
    r1 = run_store.create_run(session_id, {"name": "A"}, "demo_etf")
    r2 = run_store.create_run(session_id, {"name": "A"}, "demo_etf")
    run_store.complete_run(
        r1.id,
        metrics={"Sharpe": 1.5, "CAGR": 0.12},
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

    resp = await client.get(
        f"/api/sessions/{session_id}/runs/{r1.id}/diff/{r2.id}"
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["run_a_id"] == r1.id
    assert data["run_b_id"] == r2.id
    assert data["run_a_number"] == 1
    assert data["run_b_number"] == 2

    sharpe = data["metrics_diff"]["Sharpe"]
    assert sharpe["run_a"] == 1.5
    assert sharpe["run_b"] == 1.8
    assert abs(sharpe["delta"] - 0.3) < 1e-5

    cagr = data["metrics_diff"]["CAGR"]
    assert cagr["run_a"] == 0.12
    assert cagr["run_b"] == 0.15
    assert abs(cagr["delta"] - 0.03) < 1e-5


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint_scope", ["session", "global"])
async def test_diff_serializes_nonfinite_metrics_as_null(
    client, stores, session_id, endpoint_scope
):
    run_store = stores[1]
    r1 = run_store.create_run(session_id, {"name": "A"}, "demo_etf")
    r2 = run_store.create_run(session_id, {"name": "A"}, "demo_etf")
    for run_id, metrics in (
        (r1.id, {"Sharpe": float("nan"), "CAGR": 0.12}),
        (r2.id, {"Sharpe": float("inf"), "CAGR": 0.15}),
    ):
        run_store.complete_run(
            run_id,
            metrics=metrics,
            equity_series={"dates": [], "curves": {}},
            trades=[],
            duration_ms=100,
        )

    if endpoint_scope == "session":
        url = f"/api/sessions/{session_id}/runs/{r1.id}/diff/{r2.id}"
    else:
        url = f"/api/runs/{r1.id}/diff/{r2.id}"
    response = await client.get(url)

    assert response.status_code == 200
    metrics_diff = response.json()["metrics_diff"]
    assert metrics_diff["Sharpe"] == {"run_a": None, "run_b": None, "delta": None}
    assert metrics_diff["CAGR"]["delta"] == pytest.approx(0.03)


@pytest.mark.asyncio
async def test_diff_returns_config_diff(client, stores, session_id):
    """Two runs with different portfolio_config produce config_diff entries."""
    run_store = stores[1]
    config_a = {"name": "StratA", "initial_capital": 100000}
    config_b = {"name": "StratB", "initial_capital": 200000}
    r1 = run_store.create_run(session_id, config_a, "demo_etf")
    r2 = run_store.create_run(session_id, config_b, "demo_etf")

    resp = await client.get(
        f"/api/sessions/{session_id}/runs/{r1.id}/diff/{r2.id}"
    )
    assert resp.status_code == 200
    data = resp.json()

    config_diff = data["config_diff"]
    diff_keys = {d["key"] for d in config_diff}
    assert "name" in diff_keys
    assert "initial_capital" in diff_keys

    name_diff = next(d for d in config_diff if d["key"] == "name")
    assert name_diff["run_a"] == "StratA"
    assert name_diff["run_b"] == "StratB"

    capital_diff = next(d for d in config_diff if d["key"] == "initial_capital")
    assert capital_diff["run_a"] == 100000
    assert capital_diff["run_b"] == 200000


@pytest.mark.asyncio
async def test_diff_404_for_missing_run(client, stores, session_id):
    """Nonexistent run_id returns 404."""
    run_store = stores[1]
    r1 = run_store.create_run(session_id, {"name": "A"}, "demo_etf")

    resp = await client.get(
        f"/api/sessions/{session_id}/runs/{r1.id}/diff/nonexistent_run"
    )
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_diff_404_for_wrong_session(client, stores, session_id):
    """Run exists but belongs to a different session — returns 404."""
    session_store = stores[0]
    run_store = stores[1]
    from photondesk.models import SessionCreate
    other_session = session_store.create(SessionCreate(name="OtherSession"))

    r1 = run_store.create_run(session_id, {"name": "A"}, "demo_etf")
    r2 = run_store.create_run(other_session.id, {"name": "B"}, "demo_etf")

    # r2 belongs to other_session, not session_id — should 404
    resp = await client.get(
        f"/api/sessions/{session_id}/runs/{r1.id}/diff/{r2.id}"
    )
    assert resp.status_code == 404
