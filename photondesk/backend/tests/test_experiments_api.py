"""Tests for the experiments API endpoints (Task 11) — cross-run leaderboard + diff (§4.f, §7).

These drive the real route over an ``ExperimentStore`` seeded THROUGH the core
``record_experiment`` so the persisted row shape (content-addressed dedupe + §5.1 IS/OOS-grouped
metrics + DSR/PBO) is exercised end-to-end, not mocked. The store is wired onto the module-level
``photondesk.main._experiment_store`` global the route's lazy getter reads (mirrors the sweeps/
optimize API test fixtures). Skips cleanly where the research core is not importable (photontest is
optional in the lean backend venv, see photondesk/CLAUDE.md).
"""

import importlib.util as iu

import pytest
from httpx import ASGITransport, AsyncClient

import photondesk.main as main_module
from photondesk.db import get_connection, init_db
from photondesk.main import app
from photondesk.services.experiment_store import ExperimentStore


def _research_core_present() -> bool:
    try:
        return iu.find_spec("photontest.research") is not None
    except ModuleNotFoundError:
        return False


pytestmark = pytest.mark.skipif(
    not _research_core_present(),
    reason="research core not importable in this env (photontest optional)",
)


@pytest.fixture()
def client_with_experiments(tmp_path):
    """Seed two distinct experiments via the core ``record_experiment`` and expose an AsyncClient
    bound to the app with the store wired onto the module global the route reads."""
    from photontest.research.experiment_registry import record_experiment

    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    store = ExperimentStore(conn)

    a_id = record_experiment(
        store,
        strategy_hash="hA",
        config={"rsi_len": 2, "exit": 50},
        is_metrics={"sharpe": 1.20, "cagr": 0.18},
        oos_metrics={"sharpe": 0.95, "cagr": 0.12},
        data_fingerprint="d1",
        objective="sharpe",
        dsr=0.80,
        pbo=0.15,
        n_trials=40,
    )
    b_id = record_experiment(
        store,
        strategy_hash="hB",
        config={"rsi_len": 3, "exit": 50},
        is_metrics={"sharpe": 1.05, "cagr": 0.16},
        oos_metrics={"sharpe": 0.70, "cagr": 0.09},
        data_fingerprint="d1",
        objective="sharpe",
        dsr=0.60,
        pbo=0.30,
        n_trials=40,
    )

    main_module._experiment_store = store
    transport = ASGITransport(app=app)
    client = AsyncClient(transport=transport, base_url="http://test")
    yield client, a_id, b_id
    conn.close()
    main_module._experiment_store = None


@pytest.mark.asyncio
async def test_leaderboard_and_diff(client_with_experiments):
    client, a_id, b_id = client_with_experiments
    r = await client.get("/api/experiments?sort_by=dsr")
    assert r.status_code == 200
    rows = r.json()
    assert rows[0]["metrics"]["sharpe"]["oos"] is not None   # IS/OOS pairs present
    # dsr desc: A (0.80) ranks ahead of B (0.60)
    assert rows[0]["id"] == a_id
    assert rows[0]["dsr"] == 0.80
    d = await client.get(f"/api/experiments/diff?a={a_id}&b={b_id}")
    assert d.status_code == 200
    assert "config" in d.json() and "metrics" in d.json()


@pytest.mark.asyncio
async def test_diff_missing_id_404(client_with_experiments):
    client, a_id, _b_id = client_with_experiments
    d = await client.get(f"/api/experiments/diff?a={a_id}&b=nonexistent")
    assert d.status_code == 404
