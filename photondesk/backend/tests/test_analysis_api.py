"""Integration tests for analysis API endpoints."""

import json
import time
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

import photondesk.main as main_module
from photondesk.db import get_connection, init_db
from photondesk.main import app
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore
from photondesk.services.run_manager import RunManager
from photondesk.services.monte_carlo import MonteCarloService
from photondesk.services.task_supervisor import TaskSupervisor


@pytest.fixture()
def stores(tmp_path):
    main_module._task_supervisor = TaskSupervisor()
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    session_store = SessionStore(conn)
    run_store = RunStore(conn)
    run_manager = RunManager(run_store)
    mc_service = MonteCarloService(conn)
    main_module._session_store = session_store
    main_module._run_store = run_store
    main_module._run_manager = run_manager
    main_module._monte_carlo_service = mc_service
    yield session_store, run_store, run_manager, mc_service, conn
    conn.close()
    main_module._session_store = None
    main_module._run_store = None
    main_module._run_manager = None
    main_module._monte_carlo_service = None


@pytest.fixture()
def completed_run(stores):
    """Create a session with a completed run that has trades and equity."""
    session_store, run_store, _, _, _ = stores
    from photondesk.models import SessionCreate
    session = session_store.create(SessionCreate(
        name="Test",
        portfolio_config={
            "name": "TestPortfolio",
            "strategies": [{"name": "RSI2", "side": "long",
                           "entry_setup": "RSI(2)<15", "exit_rule": "RSI(2)>50",
                           "max_positions": 5, "qty_type": "percent", "quantity": 0.2}],
            "initial_capital": 100000,
            "data_source": "demo_etf",
            "start_date": "2020-01-01",
            "end_date": "2024-01-01",
        },
    ))
    run = run_store.create_run(session.id, session.portfolio_config, "demo_etf")
    equity = [100_000 + i * 100 for i in range(20)]
    trades = [
        {"symbol": "SPY", "side": "long", "entry_date": "2020-01-02",
         "exit_date": "2020-01-10", "entry_price": 300, "exit_price": 310,
         "pnl": 1000, "pnl_pct": 0.05, "bars_held": 5},
        {"symbol": "SPY", "side": "long", "entry_date": "2020-01-13",
         "exit_date": "2020-01-17", "entry_price": 310, "exit_price": 305,
         "pnl": -500, "pnl_pct": -0.02, "bars_held": 4},
    ]
    run_store.complete_run(
        run.id,
        metrics={"Sharpe": 1.42, "CAGR": 0.12, "MaxDD": -0.08},
        equity_series={
            "dates": [f"2020-01-{d:02d}" for d in range(2, 22)],
            "curves": {"Combined": equity},
        },
        trades=trades,
        duration_ms=1000,
    )
    return session.id, run.id


@pytest.fixture()
def client():
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


@pytest.mark.asyncio
async def test_start_mc_trade_shuffle(client, completed_run):
    session_id, run_id = completed_run
    resp = await client.post(
        f"/api/sessions/{session_id}/runs/{run_id}/monte-carlo",
        json={"method": "trade_shuffle", "n_simulations": 50, "seed": 42},
    )
    assert resp.status_code == 202
    data = resp.json()
    assert "job_id" in data
    assert data["status"] in ("running", "completed")


@pytest.mark.asyncio
async def test_a_tracker_s_trades_are_not_shuffled(client, completed_run, stores):
    session_id, run_id = completed_run
    run_store, mc_service = stores[1], stores[3]
    run = run_store.get(run_id)
    beside = {**run.trades[0], "pnl": 9000, "is_tracker": True, "account_participating": False}
    run_id = run_store.create_run(session_id, {}, "demo_etf").id
    run_store.complete_run(run_id, metrics=run.metrics, equity_series=run.equity_series, trades=[*run.trades, beside],
                           duration_ms=1)
    with patch.object(mc_service, "start_trade_shuffle") as shuffle:
        resp = await client.post(f"/api/sessions/{session_id}/runs/{run_id}/monte-carlo",
                                 json={"method": "trade_shuffle", "n_simulations": 50, "seed": 42})
        assert resp.status_code == 202
        await main_module._task_supervisor.shutdown()
    assert [trade["pnl"] for trade in shuffle.call_args.args[1]] == [1000, -500]


@pytest.mark.asyncio
async def test_start_mc_returns_bootstrap(client, completed_run):
    session_id, run_id = completed_run
    resp = await client.post(
        f"/api/sessions/{session_id}/runs/{run_id}/monte-carlo",
        json={"method": "returns_bootstrap", "n_simulations": 50, "seed": 42},
    )
    assert resp.status_code == 202
    data = resp.json()
    assert "job_id" in data


@pytest.mark.asyncio
async def test_mc_run_not_found(client, stores):
    resp = await client.post(
        "/api/sessions/noexist/runs/noexist/monte-carlo",
        json={"method": "trade_shuffle"},
    )
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_mc_run_not_completed(client, stores):
    session_store = stores[0]
    run_store = stores[1]
    from photondesk.models import SessionCreate
    session = session_store.create(SessionCreate(name="Test"))
    run = run_store.create_run(session.id, {}, "demo_etf")
    # Run is still pending
    resp = await client.post(
        f"/api/sessions/{session.id}/runs/{run.id}/monte-carlo",
        json={"method": "trade_shuffle"},
    )
    assert resp.status_code == 400
    assert "completed" in resp.json()["detail"].lower()


@pytest.mark.asyncio
async def test_mc_invalid_n_simulations(client, completed_run):
    session_id, run_id = completed_run
    resp = await client.post(
        f"/api/sessions/{session_id}/runs/{run_id}/monte-carlo",
        json={"method": "trade_shuffle", "n_simulations": 20000},
    )
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_mc_default_trade_shuffle_accepts_more_than_5000_trades(
    client, monkeypatch, completed_run
):
    from types import SimpleNamespace
    from photondesk.routes import analysis

    session_id, run_id = completed_run  # create the real owning session/run
    run = SimpleNamespace(
        id=run_id,
        session_id=session_id,
        status="completed",
        trades=[{"pnl": 1.0, "exit_date": "2026-01-01"}] * 5001,
        equity_series={"curves": {"Combined": [100_000, 100_001]}},
        portfolio_config={"initial_capital": 100_000},
        receipt=None,
        metrics={},
    )
    monkeypatch.setattr(analysis, "_get_validated_run", lambda *_: run)

    class NoopSupervisor:
        def ensure_accepting(self):
            return None

        def create_task(self, coroutine, **kwargs):
            coroutine.close()

    monkeypatch.setattr(analysis, "_get_task_supervisor", NoopSupervisor)
    # Exercise route validation without starting the 5-million-point job.

    resp = await client.post(
        f"/api/sessions/{session_id}/runs/{run_id}/monte-carlo",
        json={"method": "trade_shuffle"},
    )

    assert resp.status_code == 202
    assert resp.json()["n_simulations"] == 999

    explicit = await client.post(
        f"/api/sessions/{session_id}/runs/{run_id}/monte-carlo",
        json={"method": "trade_shuffle", "n_simulations": 1001},
    )
    assert explicit.status_code == 400
    detail = explicit.json()["detail"]
    assert "resource budget" in detail
    # Readable: says what is too big and what N still fits.
    assert detail.startswith("Too many simulations for this run: 1,001 simulations x ")
    assert detail.endswith("Set N to 999 or fewer.")


@pytest.mark.asyncio
async def test_mc_trade_shuffle_no_trades(client, stores):
    """Trade shuffle on a run with no trades returns 400."""
    session_store, run_store = stores[0], stores[1]
    from photondesk.models import SessionCreate
    session = session_store.create(SessionCreate(name="Test"))
    run = run_store.create_run(session.id, {}, "demo_etf")
    run_store.complete_run(
        run.id,
        metrics={"Sharpe": 0},
        equity_series={"dates": ["2020-01-02"], "curves": {"Combined": [100000]}},
        trades=[],
        duration_ms=100,
    )
    resp = await client.post(
        f"/api/sessions/{session.id}/runs/{run.id}/monte-carlo",
        json={"method": "trade_shuffle"},
    )
    assert resp.status_code == 400
    assert "trades" in resp.json()["detail"].lower()


@pytest.mark.asyncio
async def test_get_mc_job(client, completed_run, stores):
    """GET returns the job status and results."""
    session_id, run_id = completed_run
    mc_service = stores[3]
    # Create and run a small MC job synchronously
    mc_service.create_job("testjob", run_id, "monte_carlo", "trade_shuffle", {"n_simulations": 10, "seed": 0})
    run = stores[1].get(run_id)
    mc_service.start_trade_shuffle(
        "testjob", run.trades, 100_000, 10,
        run.metrics, seed=0,
    )
    resp = await client.get(
        f"/api/sessions/{session_id}/runs/{run_id}/monte-carlo/testjob"
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    assert "percentile_curves" in data
    # X17: response carries the run_id it was computed against (staleness marking).
    assert data["run_id"] == run_id


@pytest.mark.asyncio
async def test_get_mc_job_not_found(client, completed_run):
    session_id, run_id = completed_run
    resp = await client.get(
        f"/api/sessions/{session_id}/runs/{run_id}/monte-carlo/nonexistent"
    )
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_list_analysis_jobs(client, completed_run, stores):
    session_id, run_id = completed_run
    mc_service = stores[3]
    mc_service.create_job("j1", run_id, "monte_carlo", "trade_shuffle", {})
    mc_service.create_job("j2", run_id, "monte_carlo", "returns_bootstrap", {})
    resp = await client.get(
        f"/api/sessions/{session_id}/runs/{run_id}/analysis-jobs"
    )
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 2


@pytest.mark.asyncio
async def test_cancel_analysis_job_is_terminal(client, completed_run, stores):
    session_id, run_id = completed_run
    mc_service = stores[3]
    mc_service.create_job("cancel-me", run_id, "monte_carlo", "trade_shuffle", {})

    response = await client.delete(
        f"/api/sessions/{session_id}/runs/{run_id}/analysis-jobs/cancel-me"
    )
    assert response.status_code == 200
    assert response.json() == {"job_id": "cancel-me", "status": "cancelled"}
    assert mc_service.get_job("cancel-me")["status"] == "cancelled"

    again = await client.delete(
        f"/api/sessions/{session_id}/runs/{run_id}/analysis-jobs/cancel-me"
    )
    assert again.status_code == 409


@pytest.mark.asyncio
async def test_mc_duplicate_returns_cached(client, completed_run, stores):
    """Starting MC with same params returns cached job_id."""
    session_id, run_id = completed_run
    mc_service = stores[3]
    # Cache key now includes block_size (Task 8); the route builds it as None for trade_shuffle.
    config = {"n_simulations": 10, "seed": 42, "block_size": None}
    mc_service.create_job("cached_job", run_id, "monte_carlo", "trade_shuffle", config)
    # Mark as completed
    stores[4].execute("UPDATE analysis_jobs SET status='completed' WHERE id='cached_job'")
    stores[4].commit()
    resp = await client.post(
        f"/api/sessions/{session_id}/runs/{run_id}/monte-carlo",
        json={"method": "trade_shuffle", "n_simulations": 10, "seed": 42},
    )
    assert resp.status_code == 202
    data = resp.json()
    assert data["job_id"] == "cached_job"
    assert data["status"] == "completed"


# --- Walk-Forward API tests ---


@pytest.fixture()
def wf_stores(tmp_path):
    """Fixture that also includes WalkForwardService."""
    from photondesk.services.walk_forward import WalkForwardService
    main_module._task_supervisor = TaskSupervisor()
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    session_store = SessionStore(conn)
    run_store = RunStore(conn)
    run_manager = RunManager(run_store)
    mc_service = MonteCarloService(conn)
    wf_service = WalkForwardService(conn)
    main_module._session_store = session_store
    main_module._run_store = run_store
    main_module._run_manager = run_manager
    main_module._monte_carlo_service = mc_service
    main_module._walk_forward_service = wf_service
    yield session_store, run_store, mc_service, wf_service, conn
    conn.close()
    main_module._session_store = None
    main_module._run_store = None
    main_module._run_manager = None
    main_module._monte_carlo_service = None
    main_module._walk_forward_service = None


@pytest.fixture()
def completed_run_long(wf_stores):
    """Completed run with 500 bars of equity data."""
    session_store, run_store, _, _, _ = wf_stores
    from photondesk.models import SessionCreate
    session = session_store.create(SessionCreate(
        name="Test",
        portfolio_config={
            "name": "TestPortfolio",
            "strategies": [{"name": "RSI2", "side": "long",
                           "entry_setup": "RSI(2)<15", "exit_rule": "RSI(2)>50",
                           "max_positions": 5, "qty_type": "percent", "quantity": 0.2}],
            "initial_capital": 100000,
            "data_source": "demo_etf",
            "start_date": "2020-01-01",
            "end_date": "2024-01-01",
        },
    ))
    run = run_store.create_run(session.id, session.portfolio_config, "demo_etf")
    # Generate 500 dates and equity values
    from datetime import date, timedelta
    dates = []
    d = date(2020, 1, 2)
    while len(dates) < 500:
        if d.weekday() < 5:
            dates.append(d.isoformat())
        d += timedelta(days=1)
    equity = [100_000 + i * 50 for i in range(500)]
    run_store.complete_run(
        run.id,
        metrics={"Sharpe": 1.42, "CAGR": 0.12, "MaxDD": -0.08},
        equity_series={"dates": dates, "curves": {"Combined": equity}},
        trades=[{"symbol": "SPY", "pnl_pct": 0.01} for _ in range(20)],
        duration_ms=2000,
    )
    return session.id, run.id


@pytest.mark.asyncio
async def test_start_wf(client, completed_run_long):
    session_id, run_id = completed_run_long
    resp = await client.post(
        f"/api/sessions/{session_id}/runs/{run_id}/walk-forward",
        json={"in_sample_bars": 200, "oos_bars": 50, "step_bars": 50},
    )
    assert resp.status_code == 202
    data = resp.json()
    assert "job_id" in data
    assert data["n_windows"] >= 1


@pytest.mark.asyncio
async def test_wf_run_not_completed(client, wf_stores):
    session_store, run_store = wf_stores[0], wf_stores[1]
    from photondesk.models import SessionCreate
    session = session_store.create(SessionCreate(name="Test"))
    run = run_store.create_run(session.id, {}, "demo_etf")
    resp = await client.post(
        f"/api/sessions/{session.id}/runs/{run.id}/walk-forward",
        json={"in_sample_bars": 100, "oos_bars": 50},
    )
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_wf_too_short(client, completed_run):
    """Run with only 20 bars cannot do WF with IS=200."""
    session_id, run_id = completed_run
    resp = await client.post(
        f"/api/sessions/{session_id}/runs/{run_id}/walk-forward",
        json={"in_sample_bars": 200, "oos_bars": 50},
    )
    assert resp.status_code == 400
    assert "short" in resp.json()["detail"].lower() or "window" in resp.json()["detail"].lower()


@pytest.mark.asyncio
async def test_wf_too_many_windows(client, completed_run_long):
    """Tiny step_bars causing >50 windows returns 400."""
    session_id, run_id = completed_run_long
    resp = await client.post(
        f"/api/sessions/{session_id}/runs/{run_id}/walk-forward",
        json={"in_sample_bars": 100, "oos_bars": 10, "step_bars": 1},
    )
    assert resp.status_code == 400
    assert "too many" in resp.json()["detail"].lower()


@pytest.mark.asyncio
async def test_wf_validation_min_bars(client, completed_run_long):
    session_id, run_id = completed_run_long
    resp = await client.post(
        f"/api/sessions/{session_id}/runs/{run_id}/walk-forward",
        json={"in_sample_bars": 5, "oos_bars": 2},
    )
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_get_wf_job_not_found(client, completed_run_long):
    session_id, run_id = completed_run_long
    resp = await client.get(
        f"/api/sessions/{session_id}/runs/{run_id}/walk-forward/nonexistent"
    )
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_get_wf_job_carries_run_id(client, completed_run_long, wf_stores):
    """X17: WF GET response carries the run_id it was computed against."""
    session_id, run_id = completed_run_long
    wf_service = wf_stores[3]
    wf_service.create_job("wfjob", run_id, {"in_sample_bars": 200, "oos_bars": 50, "step_bars": 50})
    resp = await client.get(
        f"/api/sessions/{session_id}/runs/{run_id}/walk-forward/wfjob"
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["run_id"] == run_id


def test_walk_forward_cancellation_targets_walk_forward_job(
    wf_stores, completed_run_long
):
    wf_service = wf_stores[3]
    _session_id, run_id = completed_run_long
    wf_service.create_job("wf-cancel", run_id, {"in_sample_bars": 20})

    assert wf_service.cancel_job("wf-cancel") is True
    assert wf_service.get_job("wf-cancel")["status"] == "cancelled"
    assert wf_service.cancel_job("wf-cancel") is False
