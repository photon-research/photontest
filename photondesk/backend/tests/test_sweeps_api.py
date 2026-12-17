"""Tests for sweep API endpoints."""

from unittest.mock import patch, MagicMock, AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient

import photondesk.main as main_module
from photondesk.db import get_connection, init_db
from photondesk.main import app
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore
from photondesk.services.run_manager import RunManager
from photondesk.services.sweep_store import SweepStore
from photondesk.services.sweep_service import SweepService
from photondesk.services.task_supervisor import TaskSupervisor


PORTFOLIO_CONFIG = {
    "name": "TestPortfolio",
    "strategies": [{
        "name": "RSI2",
        "side": "long",
        "entry_setup": "RSI(2) < 15",
        "exit_rule": "RSI(2) > 50",
        "max_positions": 5,
        "qty_type": "percent",
        "quantity": 0.2,
    }],
    "initial_capital": 100000,
    "data_source": "demo_etf",
    "start_date": "2020-01-01",
    "end_date": "2024-01-01",
    "engine_options": {"commission": 0.001},
}


@pytest.fixture()
def stores(tmp_path):
    main_module._task_supervisor = TaskSupervisor()
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    session_store = SessionStore(conn)
    run_store = RunStore(conn)
    run_manager = RunManager(run_store)
    sweep_store = SweepStore(conn)
    sweep_service = SweepService(sweep_store, run_store, run_manager)

    main_module._session_store = session_store
    main_module._run_store = run_store
    main_module._run_manager = run_manager
    main_module._sweep_store = sweep_store
    main_module._sweep_service = sweep_service
    yield session_store, run_store, sweep_store, sweep_service
    conn.close()
    main_module._session_store = None
    main_module._run_store = None
    main_module._run_manager = None
    main_module._sweep_store = None
    main_module._sweep_service = None


@pytest.fixture()
def session_id(stores):
    session_store = stores[0]
    from photondesk.models import SessionCreate
    session = session_store.create(SessionCreate(
        name="Test",
        portfolio_config=PORTFOLIO_CONFIG,
        data_source="demo_etf",
        start_date="2020-01-01",
        end_date="2024-01-01",
    ))
    return session.id


@pytest.fixture()
def client():
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


@pytest.mark.asyncio
async def test_create_sweep_success(client, stores, session_id):
    """POST /api/sessions/{id}/sweeps creates sweep and returns 201."""
    resp = await client.post(f"/api/sessions/{session_id}/sweeps", json={
        "sweep_spec": {
            "params": [
                {"path": "strategies.0.max_positions", "values": [3, 5, 10]},
                {"path": "initial_capital", "values": [50000, 100000]},
            ],
            "sort_by": "Sharpe",
        }
    })
    assert resp.status_code == 201
    data = resp.json()
    assert data["status"] == "pending"
    assert data["total_runs"] == 6  # 3 x 2


@pytest.mark.asyncio
async def test_create_sweep_session_not_found(client, stores):
    resp = await client.post("/api/sessions/nonexistent/sweeps", json={
        "sweep_spec": {"params": [{"path": "x", "values": [1, 2]}]}
    })
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_create_sweep_no_portfolio_config(client, stores):
    session_store = stores[0]
    from photondesk.models import SessionCreate
    session = session_store.create(SessionCreate(name="Empty"))
    resp = await client.post(f"/api/sessions/{session.id}/sweeps", json={
        "sweep_spec": {"params": [{"path": "x", "values": [1, 2]}]}
    })
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_create_sweep_invalid_path(client, stores, session_id):
    resp = await client.post(f"/api/sessions/{session_id}/sweeps", json={
        "sweep_spec": {"params": [{"path": "nonexistent.field", "values": [1, 2]}]}
    })
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_create_sweep_exceeds_limit(client, stores, session_id):
    resp = await client.post(f"/api/sessions/{session_id}/sweeps", json={
        "sweep_spec": {
            "params": [
                {"path": "strategies.0.max_positions", "values": list(range(1, 22))},
                {"path": "initial_capital", "values": list(range(50000, 60001, 1000))},
            ],
        }
    })
    assert resp.status_code == 400
    assert "200" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_get_sweep_detail(client, stores, session_id):
    """Create a sweep then GET its detail."""
    # Create sweep
    resp = await client.post(f"/api/sessions/{session_id}/sweeps", json={
        "sweep_spec": {
            "params": [{"path": "strategies.0.max_positions", "values": [3, 5]}],
        }
    })
    sweep_id = resp.json()["id"]

    # GET detail
    resp = await client.get(f"/api/sessions/{session_id}/sweeps/{sweep_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["sweep"]["id"] == sweep_id
    assert "runs" in data


@pytest.mark.asyncio
async def test_get_sweep_not_found(client, stores, session_id):
    resp = await client.get(f"/api/sessions/{session_id}/sweeps/nonexistent")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_create_random_sweep_accepts_large_grid(client, stores, session_id):
    """Random search with a max_runs cap is accepted even when the full grid > 200."""
    resp = await client.post(f"/api/sessions/{session_id}/sweeps", json={
        "sweep_spec": {
            "params": [
                {"path": "strategies.0.max_positions", "values": list(range(1, 22))},
                {"path": "initial_capital", "values": list(range(50000, 60001, 1000))},
            ],
            "search": "random",
            "max_runs": 25,
            "seed": 9,
        }
    })
    assert resp.status_code == 201, resp.text
    assert resp.json()["total_runs"] == 25


@pytest.mark.asyncio
async def test_sweep_detail_uses_id_based_param_mapping(client, stores, session_id):
    """Params are joined to runs by their OWN stored config, not by position.

    Create runs in a DIFFERENT order from the combo-generation order; the detail
    must still report each run's actual swept value. A positional mapping would
    mislabel them.
    """
    import copy
    run_store = stores[1]
    sweep_store = stores[2]

    spec = {"params": [{"path": "strategies.0.max_positions", "values": [3, 7]}],
            "sort_by": "Sharpe", "sort_ascending": False}
    sweep = sweep_store.create(session_id=session_id, sweep_spec=spec, total_runs=2)

    # Insert the value=7 run FIRST (lower run_number), value=3 run second — the
    # reverse of the combo order [3, 7]. Positional mapping would label them
    # [3, 7] by run_number; id-based mapping reads the real config values.
    for max_pos in (7, 3):
        cfg = copy.deepcopy(PORTFOLIO_CONFIG)
        cfg["strategies"][0]["max_positions"] = max_pos
        run = run_store.create_run(session_id, cfg, "demo_etf", sweep_id=sweep.id)
        run_store.complete_run(
            run_id=run.id, metrics={"Sharpe": float(max_pos)},
            equity_series={}, trades=[], duration_ms=1, logs=[],
        )

    resp = await client.get(f"/api/sessions/{session_id}/sweeps/{sweep.id}")
    assert resp.status_code == 200
    runs = resp.json()["runs"]
    # Each run's reported max_positions must equal the value it actually ran with
    # (encoded here in its Sharpe), regardless of run/sort order.
    for r in runs:
        assert r["params"]["strategies.0.max_positions"] == int(r["metrics"]["Sharpe"])


@pytest.mark.asyncio
async def test_cancel_sweep(client, stores, session_id):
    """Create a pending sweep, then cancel it."""
    resp = await client.post(f"/api/sessions/{session_id}/sweeps", json={
        "sweep_spec": {
            "params": [{"path": "strategies.0.max_positions", "values": [3, 5]}],
        }
    })
    sweep_id = resp.json()["id"]

    # Cancel
    resp = await client.delete(f"/api/sessions/{session_id}/sweeps/{sweep_id}")
    assert resp.status_code == 200
    assert resp.json()["status"] == "cancelled"


@pytest.mark.asyncio
async def test_cancel_completed_sweep_409(client, stores, session_id):
    """Cannot cancel an already-completed sweep."""
    sweep_store = stores[2]
    sweep2 = sweep_store.create(session_id, {"params": []}, 2)
    sweep_store.update_status(sweep2.id, "completed")
    resp = await client.delete(f"/api/sessions/{session_id}/sweeps/{sweep2.id}")
    assert resp.status_code == 409


@pytest.mark.asyncio
async def test_list_sweeps(client, stores, session_id):
    """List sweeps for a session."""
    # Create two sweeps
    await client.post(f"/api/sessions/{session_id}/sweeps", json={
        "sweep_spec": {"params": [{"path": "strategies.0.max_positions", "values": [3, 5]}]}
    })
    await client.post(f"/api/sessions/{session_id}/sweeps", json={
        "sweep_spec": {"params": [{"path": "initial_capital", "values": [50000, 100000]}]}
    })

    resp = await client.get(f"/api/sessions/{session_id}/sweeps")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 2


@pytest.mark.asyncio
async def test_create_sweep_with_range(client, stores, session_id):
    """Sweep with range parameter."""
    resp = await client.post(f"/api/sessions/{session_id}/sweeps", json={
        "sweep_spec": {
            "params": [{
                "path": "strategies.0.quantity",
                "range": {"min": 0.1, "max": 0.5, "step": 0.1},
            }],
        }
    })
    assert resp.status_code == 201
    assert resp.json()["total_runs"] == 5
