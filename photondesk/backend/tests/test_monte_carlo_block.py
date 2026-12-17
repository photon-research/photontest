"""Task 8 — PhotonDesk Monte-Carlo routed through the research core.

Covers the new ``block_bootstrap`` method plus the
``risk_of_ruin`` field. The service-level test exercises ``start_block_bootstrap``
directly; the route-level tests exercise dispatch and resource bounds.
"""

import json

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

import photondesk.main as main_module
import photondesk.routes.analysis as analysis_routes
from photondesk.db import get_connection, init_db
from photondesk.main import app
from photondesk.models import SessionCreate
from photondesk.services.monte_carlo import MonteCarloService
from photondesk.services.task_supervisor import TaskSupervisor
from photondesk.services.run_manager import RunManager
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore


# ---------------------------------------------------------------------------
# Service-level: block bootstrap routes through the core
# ---------------------------------------------------------------------------
def _seed_run(conn):
    """Create a session + run so analysis_jobs FK (run_id -> runs.id) is satisfied."""
    run_store = RunStore(conn)
    session = SessionStore(conn).create(SessionCreate(name="svc"))
    run = run_store.create_run(session.id, None, "demo_etf")
    return run.id


def test_start_block_bootstrap_routes_through_core(tmp_path):
    init_db(tmp_path / "t.db")
    conn = get_connection(tmp_path / "t.db")
    mc = MonteCarloService(conn)
    rid = _seed_run(conn)
    mc.create_job("j1", rid, "monte_carlo", "block_bootstrap",
                  {"n_simulations": 200, "seed": 0, "block_size": 10})
    curve = list(np.cumprod(1 + np.random.default_rng(0).normal(0, 0.01, 300)) * 100000)
    eq = {"curves": {"Portfolio": curve},
          "dates": [f"2020-01-{i:02d}" for i in range(1, 4)]}
    mc.start_block_bootstrap("j1", eq, 100000, 200, {}, block_size=10, seed=0)
    job = mc.get_job("j1")
    assert job["status"] == "completed"
    result = json.loads(job["result_data"])
    assert "risk_of_ruin" in result
    assert "percentile_curves" in result


def test_block_bootstrap_is_deterministic_for_fixed_seed(tmp_path):
    """Same (curve, n_sims, block_size, seed) reproduces; the core owns a local RNG."""
    init_db(tmp_path / "t.db")
    conn = get_connection(tmp_path / "t.db")
    mc = MonteCarloService(conn)
    rid = _seed_run(conn)
    curve = list(np.cumprod(1 + np.random.default_rng(1).normal(0, 0.01, 200)) * 100000)
    eq = {"curves": {"Portfolio": curve}}
    mc.create_job("a", rid, "monte_carlo", "block_bootstrap", {})
    mc.create_job("b", rid, "monte_carlo", "block_bootstrap", {})
    mc.start_block_bootstrap("a", eq, 100000, 100, {}, block_size=5, seed=7)
    mc.start_block_bootstrap("b", eq, 100000, 100, {}, block_size=5, seed=7)
    ra = json.loads(mc.get_job("a")["result_data"])
    rb = json.loads(mc.get_job("b")["result_data"])
    assert ra["percentile_curves"] == rb["percentile_curves"]
    assert ra["risk_of_ruin"] == rb["risk_of_ruin"]


def test_block_bootstrap_preserves_core_contract_exactly(tmp_path):
    """The backend adapts the core result; it does not recalculate its statistics."""
    from photontest.research import monte_carlo as core

    init_db(tmp_path / "t.db")
    conn = get_connection(tmp_path / "t.db")
    mc = MonteCarloService(conn)
    rid = _seed_run(conn)
    curve = list(np.cumprod(1 + np.random.default_rng(2).normal(0, 0.01, 80)) * 100000)
    returns = np.diff(np.asarray(curve)) / np.asarray(curve)[:-1]
    expected = core.monte_carlo_returns(returns, block_size=7, n_sims=40, seed=11)

    mc.create_job("golden", rid, "monte_carlo", "block_bootstrap", {})
    mc.start_block_bootstrap("golden", {"curves": {"Portfolio": curve}}, 100000, 40, {}, 7, 11)
    actual = json.loads(mc.get_job("golden")["result_data"])

    assert actual["core_method"] == expected.method
    assert actual["risk_of_ruin"] == expected.risk_of_ruin
    assert actual["lag1_autocorr_mean"] == expected.lag1_autocorr_mean
    assert actual["percentile_curves"]["p50"] == pytest.approx(
        np.asarray(expected.equity_percentiles["p50"]) * 100000
    )
    assert actual["summary_stats"]["final_return"]["p25"] == expected.final_return_dist["p25"]
    assert actual["summary_stats"]["final_return"]["p75"] == expected.final_return_dist["p75"]
    assert actual["summary_stats"]["max_dd"]["mean"] == expected.max_dd_percentiles["mean"]
    assert actual["summary_stats"]["max_dd"]["std"] == expected.max_dd_percentiles["std"]


# ---------------------------------------------------------------------------
# Route-level fixtures
# ---------------------------------------------------------------------------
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
def client():
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


_PC = {
    "name": "TestPortfolio",
    "strategies": [{"name": "RSI2", "side": "long",
                    "entry_setup": "RSI(2)<15", "exit_rule": "RSI(2)>50",
                    "max_positions": 5, "qty_type": "percent", "quantity": 0.2}],
    "initial_capital": 100000,
    "data_source": "demo_etf",
    "start_date": "2020-01-01",
    "end_date": "2024-01-01",
}


def _complete(run_store, run_id):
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
        run_id,
        metrics={"Sharpe": 1.42, "CAGR": 0.12, "MaxDD": -0.08},
        equity_series={
            "dates": [f"2020-01-{d:02d}" for d in range(2, 22)],
            "curves": {"Combined": equity},
        },
        trades=trades,
        duration_ms=1000,
    )


@pytest.fixture()
def client_with_completed_run(client, stores):
    """A completed run with NO portfolio_config snapshot (engine cannot be re-run)."""
    session_store, run_store, _, _, _ = stores
    session = session_store.create(SessionCreate(name="NoPC"))
    run = run_store.create_run(session.id, None, "demo_etf")
    _complete(run_store, run.id)
    return client, session.id, run.id


@pytest.fixture()
def client_with_run_and_pc(client, stores):
    """A completed run that carries a portfolio_config snapshot (engine can be re-run)."""
    session_store, run_store, _, _, _ = stores
    session = session_store.create(SessionCreate(name="WithPC", portfolio_config=_PC))
    run = run_store.create_run(session.id, _PC, "demo_etf")
    _complete(run_store, run.id)
    return client, session.id, run.id


async def _poll_mc_done(client, session_id, run_id, job_id, attempts=100):
    import asyncio
    for _ in range(attempts):
        r = await client.get(
            f"/api/sessions/{session_id}/runs/{run_id}/monte-carlo/{job_id}"
        )
        detail = r.json()
        if detail.get("status") in ("completed", "failed"):
            return detail
        await asyncio.sleep(0.02)
    raise AssertionError(f"MC job {job_id} did not finish: {detail}")


# ---------------------------------------------------------------------------
# Route-level: block bootstrap dispatch
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_route_block_bootstrap_dispatches_and_completes(client_with_run_and_pc):
    client, session_id, run_id = client_with_run_and_pc
    r = await client.post(
        f"/api/sessions/{session_id}/runs/{run_id}/monte-carlo",
        json={"method": "block_bootstrap", "n_simulations": 50,
              "block_size": 5, "seed": 0},
    )
    assert r.status_code == 202
    detail = await _poll_mc_done(client, session_id, run_id, r.json()["job_id"])
    assert detail["status"] == "completed"
    assert detail["method"] == "block_bootstrap"
    assert "risk_of_ruin" in detail
    assert "percentile_curves" in detail


@pytest.mark.asyncio
async def test_route_block_size_in_cache_key(client_with_run_and_pc, stores):
    """block_size participates in the cache key: different block_size => different job."""
    client, session_id, run_id = client_with_run_and_pc
    r1 = await client.post(
        f"/api/sessions/{session_id}/runs/{run_id}/monte-carlo",
        json={"method": "block_bootstrap", "n_simulations": 30, "block_size": 5, "seed": 0},
    )
    await _poll_mc_done(client, session_id, run_id, r1.json()["job_id"])
    r2 = await client.post(
        f"/api/sessions/{session_id}/runs/{run_id}/monte-carlo",
        json={"method": "block_bootstrap", "n_simulations": 30, "block_size": 10, "seed": 0},
    )
    assert r2.json()["job_id"] != r1.json()["job_id"]


@pytest.mark.asyncio
async def test_route_uses_reproducible_default_seed(client_with_run_and_pc):
    client, session_id, run_id = client_with_run_and_pc
    payload = {"method": "block_bootstrap", "n_simulations": 30, "block_size": 5}
    first = await client.post(
        f"/api/sessions/{session_id}/runs/{run_id}/monte-carlo", json=payload
    )
    await _poll_mc_done(client, session_id, run_id, first.json()["job_id"])
    second = await client.post(
        f"/api/sessions/{session_id}/runs/{run_id}/monte-carlo", json=payload
    )
    assert second.json()["job_id"] == first.json()["job_id"]


@pytest.mark.asyncio
async def test_route_rejects_invalid_block_size_before_creating_job(client_with_run_and_pc):
    client, session_id, run_id = client_with_run_and_pc
    response = await client.post(
        f"/api/sessions/{session_id}/runs/{run_id}/monte-carlo",
        json={"method": "block_bootstrap", "n_simulations": 20, "block_size": 20, "seed": 0},
    )
    assert response.status_code == 400
    assert "between 1 and 19" in response.text


@pytest.mark.asyncio
async def test_route_rejects_irrelevant_block_size(client_with_run_and_pc):
    client, session_id, run_id = client_with_run_and_pc
    response = await client.post(
        f"/api/sessions/{session_id}/runs/{run_id}/monte-carlo",
        json={"method": "returns_bootstrap", "n_simulations": 20, "block_size": 5, "seed": 0},
    )
    assert response.status_code == 400
    assert "only valid" in response.text


@pytest.mark.asyncio
async def test_route_rejects_negative_seed(client_with_run_and_pc):
    client, session_id, run_id = client_with_run_and_pc
    response = await client.post(
        f"/api/sessions/{session_id}/runs/{run_id}/monte-carlo",
        json={"method": "block_bootstrap", "n_simulations": 20, "block_size": 5, "seed": -1},
    )
    assert response.status_code == 400
    assert "seed" in response.text.lower()


@pytest.mark.asyncio
async def test_route_enforces_sample_point_budget(client_with_run_and_pc, monkeypatch):
    client, session_id, run_id = client_with_run_and_pc
    monkeypatch.setattr(analysis_routes, "MAX_MONTE_CARLO_SAMPLE_POINTS", 100)
    response = await client.post(
        f"/api/sessions/{session_id}/runs/{run_id}/monte-carlo",
        json={"method": "block_bootstrap", "n_simulations": 20, "block_size": 5, "seed": 0},
    )
    assert response.status_code == 400
    assert "resource budget" in response.text.lower()


@pytest.mark.asyncio
async def test_get_job_is_scoped_to_its_run(client_with_run_and_pc, stores):
    client, session_id, run_id = client_with_run_and_pc
    session_store, run_store, _, mc, _ = stores
    other_session = session_store.create(SessionCreate(name="other"))
    other_run = run_store.create_run(other_session.id, None, "demo_etf")
    mc.create_job("other-job", other_run.id, "monte_carlo", "block_bootstrap", {})

    response = await client.get(
        f"/api/sessions/{session_id}/runs/{run_id}/monte-carlo/other-job"
    )
    assert response.status_code == 404
