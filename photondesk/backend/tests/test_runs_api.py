"""Tests for run API endpoints."""

import json
from pathlib import Path
from unittest.mock import patch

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
    # Inject stores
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
    session = session_store.create(SessionCreate(
        name="Test",
        portfolio_config={
            "name": "TestPortfolio",
            "description": "",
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
            "engine_options": {},
        },
        data_source="demo_etf",
        start_date="2020-01-01",
        end_date="2024-01-01",
    ))
    return session.id


@pytest.fixture()
def client():
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


MOCK_METRICS = {"Sharpe": 1.42, "CAGR": 0.12, "MaxDD": -0.08}


@pytest.mark.asyncio
async def test_start_run_success(client, stores, session_id):
    """POST /api/sessions/{id}/run submits async backtest and returns immediately."""
    resp = await client.post(f"/api/sessions/{session_id}/run")
    assert resp.status_code == 201
    data = resp.json()
    # Async submit returns immediately with pending/queued status
    assert data["status"] in ("pending", "queued")
    assert data["run_number"] == 1
    assert data["session_id"] == session_id


@pytest.mark.asyncio
async def test_start_run_session_not_found(client, stores):
    resp = await client.post("/api/sessions/nonexistent/run")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_start_run_no_config(client, stores):
    """Session without portfolio_config returns 400."""
    session_store = stores[0]
    from photondesk.models import SessionCreate
    session = session_store.create(SessionCreate(name="Empty"))
    resp = await client.post(f"/api/sessions/{session.id}/run")
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_start_run_merges_top_level_session_fields(client, stores):
    session_store, _, run_manager = stores
    from photondesk.models import SessionCreate

    session = session_store.create(SessionCreate(
        name="Merged",
        portfolio_config={
            "name": "Merged",
            "strategies": [{
                "name": "RSI2",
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
        data_source="demo_etf",
        start_date="2020-01-01",
        end_date="2020-06-01",
        engine_options={"engine": "advanced_fast"},
    ))

    with patch.object(run_manager, "submit_run", autospec=True) as submit_run:
        submit_run.return_value = {
            "id": "run1",
            "session_id": session.id,
            "run_number": 1,
            "portfolio_config": {},
            "data_source": "demo_etf",
            "status": "pending",
            "created_at": "2026-01-01T00:00:00Z",
            "error_message": None,
            "metrics": None,
            "equity_series": None,
            "trades": None,
            "duration_ms": None,
        }
        resp = await client.post(f"/api/sessions/{session.id}/run")

    assert resp.status_code == 201
    called_session_id, called_config = submit_run.await_args.args
    assert called_session_id == session.id
    assert called_config["data_source"] == "demo_etf"
    assert called_config["start_date"] == "2020-01-01"
    assert called_config["end_date"] == "2020-06-01"
    assert called_config["engine_options"] == {"engine": "advanced_fast"}


@pytest.mark.asyncio
async def test_list_runs_empty(client, stores, session_id):
    resp = await client.get(f"/api/sessions/{session_id}/runs")
    assert resp.status_code == 200
    assert resp.json() == []


@pytest.mark.asyncio
async def test_list_runs(client, stores, session_id):
    run_store = stores[1]
    run_store.create_run(session_id, {"name": "A"}, "demo_etf")
    run_store.create_run(session_id, {"name": "B"}, "demo_etf")
    resp = await client.get(f"/api/sessions/{session_id}/runs")
    assert resp.status_code == 200
    runs = resp.json()
    assert len(runs) == 2
    assert runs[0]["run_number"] == 1
    assert runs[1]["run_number"] == 2


@pytest.mark.asyncio
async def test_get_run(client, stores, session_id):
    run_store = stores[1]
    created = run_store.create_run(session_id, {"name": "A"}, "demo_etf")
    resp = await client.get(f"/api/sessions/{session_id}/runs/{created.id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == created.id
    assert data["run_number"] == 1


@pytest.mark.asyncio
async def test_get_run_not_found(client, stores, session_id):
    resp = await client.get(f"/api/sessions/{session_id}/runs/nonexistent")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_extended_metrics_success(client, stores, session_id):
    """GET /api/sessions/{id}/runs/{run_id}/extended-metrics returns computed metrics."""
    run_store = stores[1]
    run = run_store.create_run(session_id, {"name": "A"}, "demo_etf")
    # Canonical engine WIRE units (§2.4.c): CAGR decimal (0.15), MaxDD PERCENT
    # (-12.0 == 12% drawdown), PctWins DECIMAL fraction (0.55). The previous
    # fixture masked the units bug by storing MaxDD as a decimal (-0.12) and
    # PctWins as a percent (55.0), which only matched the (wrong) old math.
    metrics = {"CAGR": 0.15, "TotalReturnPct": 6.0, "Sharpe": 1.2, "MaxDD": -12.0, "PctWins": 0.55, "ProfitFactor": 1.8}
    equity_series = {
        "dates": ["2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01"],
        "curves": {"Portfolio": [100000, 103000, 101000, 106000]},
    }
    trades = [
        {"symbol": "SPY", "side": "long", "entry_date": "2020-01-05", "exit_date": "2020-01-15",
         "entry_price": 100, "exit_price": 105, "pnl": 500, "pnl_pct": 0.05, "bars_held": 10},
        {"symbol": "QQQ", "side": "long", "entry_date": "2020-02-01", "exit_date": "2020-02-10",
         "entry_price": 200, "exit_price": 195, "pnl": -250, "pnl_pct": -0.025, "bars_held": 7},
        {"symbol": "IWM", "side": "long", "entry_date": "2020-03-01", "exit_date": "2020-03-12",
         "entry_price": 150, "exit_price": 160, "pnl": 666, "pnl_pct": 0.067, "bars_held": 9},
    ]
    run_store.complete_run(run.id, metrics, equity_series, trades, 1200)

    resp = await client.get(f"/api/sessions/{session_id}/runs/{run.id}/extended-metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert set(data) == {
        "recovery_factor",
        "max_consecutive_wins",
        "max_consecutive_losses",
    }
    # Recovery factor is the 6% total return divided by the 12% drawdown.
    assert abs(data["recovery_factor"] - 0.5) < 0.01


@pytest.mark.asyncio
async def test_extended_metrics_run_not_found(client, stores, session_id):
    resp = await client.get(f"/api/sessions/{session_id}/runs/nonexistent/extended-metrics")
    assert resp.status_code == 404


def _make_session(session_store, name):
    from photondesk.models import SessionCreate
    return session_store.create(SessionCreate(
        name=name,
        portfolio_config={"name": name, "strategies": []},
        data_source="demo_etf",
    ))


def _seed_completed_run(run_store, session_id, metrics, *, logs=None):
    run = run_store.create_run(session_id, {"name": "cfg"}, "demo_etf")
    run_store.complete_run(
        run.id,
        metrics,
        {"dates": ["2020-01-01"], "curves": {"Portfolio": [100000]}},
        [],
        1000,
        logs=logs,
    )
    return run


@pytest.mark.asyncio
async def test_list_recent_runs_cross_session(client, stores):
    """GET /api/runs returns runs across sessions newest-first with metrics + session_name."""
    session_store, run_store, _ = stores
    s_a = _make_session(session_store, "Alpha")
    s_b = _make_session(session_store, "Beta")

    _seed_completed_run(run_store, s_a.id, {
        "Sharpe": 1.0, "CAGR": 0.10, "MaxDD": -0.20, "Trades": 12,
        "PctWins": 55.0, "ProfitFactor": 1.5,
    })
    _seed_completed_run(run_store, s_b.id, {
        "Sharpe": 2.0, "CAGR": 0.30, "MaxDD": -0.10, "Trades": 8,
        "PctWins": 60.0, "ProfitFactor": 2.2,
    })

    resp = await client.get("/api/runs")
    assert resp.status_code == 200
    body = resp.json()
    # X12 contract: {items, total} envelope, not a bare list.
    assert set(body.keys()) == {"items", "total"}
    rows = body["items"]
    assert body["total"] == 2
    assert len(rows) == 2
    # Newest-first: Beta's run was created after Alpha's
    assert rows[0]["session_name"] == "Beta"
    assert rows[1]["session_name"] == "Alpha"
    # Metrics parsed via canonical keys
    beta = rows[0]
    assert beta["sharpe"] == 2.0
    assert beta["cagr"] == 0.30
    assert beta["max_dd"] == -0.10
    assert beta["trades"] == 8
    assert beta["win_rate"] == 60.0
    assert beta["profit_factor"] == 2.2
    # cagr_mdd = CAGR*100/abs(MaxDD) = 30 / 0.10 = 300
    assert abs(beta["cagr_mdd"] - 300.0) < 1e-6


@pytest.mark.asyncio
async def test_list_recent_runs_sort_by_sharpe(client, stores):
    """sort=sharpe&order=desc orders by Sharpe descending (acceptance criterion)."""
    session_store, run_store, _ = stores
    s_a = _make_session(session_store, "Alpha")
    s_b = _make_session(session_store, "Beta")

    _seed_completed_run(run_store, s_a.id, {"Sharpe": 0.5})
    _seed_completed_run(run_store, s_b.id, {"Sharpe": 3.0})
    _seed_completed_run(run_store, s_a.id, {"Sharpe": 1.7})

    resp = await client.get("/api/runs?sort=sharpe&order=desc")
    assert resp.status_code == 200
    sharpes = [r["sharpe"] for r in resp.json()["items"]]
    assert sharpes == [3.0, 1.7, 0.5]

    resp_asc = await client.get("/api/runs?sort=sharpe&order=asc")
    assert [r["sharpe"] for r in resp_asc.json()["items"]] == [0.5, 1.7, 3.0]


@pytest.mark.asyncio
async def test_list_recent_runs_filters(client, stores):
    """q, status, session_id and limit filters narrow the result set."""
    session_store, run_store, _ = stores
    s_a = _make_session(session_store, "Alpha")
    s_b = _make_session(session_store, "Beta")

    _seed_completed_run(run_store, s_a.id, {"Sharpe": 1.0})
    _seed_completed_run(run_store, s_b.id, {"Sharpe": 2.0})
    # A failed run on session A
    failed = run_store.create_run(s_a.id, {"name": "x"}, "demo_etf")
    run_store.fail_run(failed.id, "boom", 50)

    # session_id filter
    resp = await client.get(f"/api/runs?session_id={s_b.id}")
    rows = resp.json()["items"]
    assert len(rows) == 1
    assert rows[0]["session_name"] == "Beta"

    # q filter (matches session name)
    resp = await client.get("/api/runs?q=Alph")
    rows = resp.json()["items"]
    assert all(r["session_name"] == "Alpha" for r in rows)
    assert len(rows) == 2  # one completed + one failed

    # status filter
    resp = await client.get("/api/runs?status=failed")
    rows = resp.json()["items"]
    assert len(rows) == 1
    assert rows[0]["status"] == "failed"

    resp = await client.get("/api/runs?status=completed")
    assert len(resp.json()["items"]) == 2

    # limit
    resp = await client.get("/api/runs?limit=1")
    assert len(resp.json()["items"]) == 1


@pytest.mark.asyncio
async def test_list_recent_runs_total_reflects_filtered_set_not_page(client, stores):
    """X12: total is the full filtered count even when the page is truncated."""
    session_store, run_store, _ = stores
    s_a = _make_session(session_store, "Alpha")
    s_b = _make_session(session_store, "Beta")
    for _ in range(3):
        _seed_completed_run(run_store, s_a.id, {"Sharpe": 1.0})
    for _ in range(2):
        _seed_completed_run(run_store, s_b.id, {"Sharpe": 1.0})

    # A single-row page: items is capped by limit, total counts everything.
    resp = await client.get("/api/runs?limit=1")
    body = resp.json()
    assert len(body["items"]) == 1
    assert body["total"] == 5

    # total tracks the filter, not the unfiltered table.
    resp = await client.get("/api/runs?q=Alph&limit=1")
    body = resp.json()
    assert len(body["items"]) == 1
    assert body["total"] == 3


@pytest.mark.asyncio
async def test_list_recent_runs_warning_count(client, stores):
    """warning_count reflects warning/error log entries."""
    session_store, run_store, _ = stores
    s_a = _make_session(session_store, "Alpha")
    _seed_completed_run(run_store, s_a.id, {"Sharpe": 1.0}, logs=[
        {"level": "info", "message": "ok"},
        {"level": "warning", "message": "careful"},
        {"level": "error", "message": "bad"},
    ])
    resp = await client.get("/api/runs")
    assert resp.json()["items"][0]["warning_count"] == 2


@pytest.mark.asyncio
async def test_reclaim_runs_supports_dry_run_then_delete(client, stores, session_id):
    run_store = stores[1]
    first = _seed_completed_run(run_store, session_id, {"Sharpe": 1.0})
    second = _seed_completed_run(run_store, session_id, {"Sharpe": 2.0})
    preview = await client.post("/api/runs/reclaim?keep_latest=1&dry_run=true")
    assert preview.status_code == 200
    assert preview.json()["reclaimable_runs"] == 1
    assert run_store.get(first.id) is not None
    reclaimed = await client.post("/api/runs/reclaim?keep_latest=1")
    assert reclaimed.status_code == 200
    assert reclaimed.json()["reclaimed_runs"] == 1
    assert run_store.get(first.id) is None
    assert run_store.get(second.id) is not None


@pytest.mark.asyncio
async def test_cancel_run_flips_status_and_emits_event(client, stores, session_id):
    """POST cancel flips a running run to 'cancelled' and publishes a WS event."""
    from photondesk.services import run_manager as rm

    run_store = stores[1]
    run = run_store.create_run(session_id, {"name": "A"}, "demo_etf")
    # Simulate an in-flight run.
    run_store._conn.execute(
        "UPDATE runs SET status = 'running' WHERE id = ?", (run.id,)
    )
    run_store._conn.commit()

    events: list[dict] = []
    with patch.object(rm, "_publish_run_event", side_effect=lambda rid, evt: events.append(evt)):
        resp = await client.post(f"/api/sessions/{session_id}/runs/{run.id}/cancel")

    assert resp.status_code == 200
    assert resp.json()["status"] == "cancelled"
    assert run_store.get(run.id).status == "cancelled"
    assert any(e.get("type") == "cancelled" and e.get("run_id") == run.id for e in events)
    # Cancel registry flips so a still-running thread can stop at the next boundary.
    assert rm.is_run_cancelled(run.id) is True


@pytest.mark.asyncio
async def test_cancel_run_not_found(client, stores, session_id):
    resp = await client.post(f"/api/sessions/{session_id}/runs/nonexistent/cancel")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_cancel_run_terminal_returns_409(client, stores, session_id):
    """Cancelling an already-completed run is rejected."""
    run_store = stores[1]
    run = _seed_completed_run(run_store, session_id, {"Sharpe": 1.0})
    resp = await client.post(f"/api/sessions/{session_id}/runs/{run.id}/cancel")
    assert resp.status_code == 409


@pytest.mark.asyncio
async def test_extended_metrics_no_trades(client, stores, session_id):
    """Run with no trades returns zeroed extended metrics."""
    run_store = stores[1]
    run = run_store.create_run(session_id, {"name": "Empty"}, "demo_etf")
    metrics = {"CAGR": 0.0, "Sharpe": 0.0, "MaxDD": 0.0, "PctWins": 0.0}
    equity_series = {"dates": ["2020-01-01"], "curves": {"Portfolio": [100000]}}
    run_store.complete_run(run.id, metrics, equity_series, [], 100)

    resp = await client.get(f"/api/sessions/{session_id}/runs/{run.id}/extended-metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert data == {
        "recovery_factor": 0.0,
        "max_consecutive_wins": 0,
        "max_consecutive_losses": 0,
    }


# --- L14: promote/shortlist a RUN (favorite + tags) ---


@pytest.mark.asyncio
async def test_promote_run_sets_favorite_and_tags(client, stores, session_id):
    """PATCH /runs/{id}/promote flips favorite + replaces tags, returns the run."""
    run_store = stores[1]
    run = _seed_completed_run(run_store, session_id, {"Sharpe": 1.0})
    resp = await client.patch(
        f"/api/sessions/{session_id}/runs/{run.id}/promote",
        json={"favorite": True, "tags": ["promising", "keep"]},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["favorite"] is True
    assert data["tags"] == ["promising", "keep"]
    # Persisted: re-fetch reflects it.
    again = await client.get(f"/api/sessions/{session_id}/runs/{run.id}")
    assert again.json()["favorite"] is True
    assert again.json()["tags"] == ["promising", "keep"]


@pytest.mark.asyncio
async def test_promote_run_favorite_only_preserves_tags(client, stores, session_id):
    """Omitting tags leaves the existing tags untouched (partial update)."""
    run_store = stores[1]
    run = _seed_completed_run(run_store, session_id, {"Sharpe": 1.0})
    run_store.set_run_tags(run.id, ["existing"])
    resp = await client.patch(
        f"/api/sessions/{session_id}/runs/{run.id}/promote",
        json={"favorite": True},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["favorite"] is True
    assert data["tags"] == ["existing"]


@pytest.mark.asyncio
async def test_promote_run_not_found(client, stores, session_id):
    resp = await client.patch(
        f"/api/sessions/{session_id}/runs/nonexistent/promote",
        json={"favorite": True},
    )
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_promote_run_wrong_session(client, stores, session_id):
    """A run id that exists but under another session is treated as not found."""
    session_store, run_store, _ = stores
    other = _make_session(session_store, "Other")
    run = run_store.create_run(other.id, {"name": "A"}, "demo_etf")
    resp = await client.patch(
        f"/api/sessions/{session_id}/runs/{run.id}/promote",
        json={"favorite": True},
    )
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_list_recent_runs_favorite_filter(client, stores):
    """X14 shortlist: /api/runs?favorite=true returns only favorited runs."""
    session_store, run_store, _ = stores
    s_a = _make_session(session_store, "Alpha")
    fav = _seed_completed_run(run_store, s_a.id, {"Sharpe": 2.0})
    _seed_completed_run(run_store, s_a.id, {"Sharpe": 1.0})
    run_store.set_run_favorite(fav.id, True)

    resp = await client.get("/api/runs?favorite=true")
    body = resp.json()
    assert [r["id"] for r in body["items"]] == [fav.id]
    assert body["total"] == 1

    # Without the filter both runs show.
    resp = await client.get("/api/runs")
    assert resp.json()["total"] == 2


@pytest.mark.asyncio
async def test_execution_preview_reads_the_stored_receipt_artifact(client, stores, session_id):
    run_store = stores[1]
    run = run_store.create_run(session_id, {"name": "Preview"}, "demo_etf")
    preview = {
        "schema_version": "photontest.run-preview.v1",
        "stage": "data_bound",
        "manifest_id": "manifest-1",
        "manifest_sha256": "digest-1",
        "fields": {"engine": "photon_v3"},
        "semantic_field_provenance": {"timeframe": "loader_fact"},
        "data_trust": {"pit_status": "verified"},
        "data_identity": {"provider": "fixture"},
    }
    run_store.complete_run(run.id, {}, {}, [], 1, receipt={"data": {"execution_preview": preview}})

    response = await client.get(f"/api/sessions/{session_id}/runs/{run.id}/execution-preview")

    assert response.status_code == 200
    assert response.json() == preview


@pytest.mark.asyncio
async def test_execution_preview_is_null_when_receipt_has_no_preview(client, stores, session_id):
    # RTS runs seal no preview; the results page asks on every load, so this is not an error.
    run_store = stores[1]
    run = run_store.create_run(session_id, {"name": "No Preview"}, "demo_etf")
    run_store.complete_run(run.id, {}, {}, [], 1, receipt={"data": {}})

    response = await client.get(f"/api/sessions/{session_id}/runs/{run.id}/execution-preview")

    assert response.status_code == 200
    assert response.json() is None
    missing = await client.get(f"/api/sessions/{session_id}/runs/nope/execution-preview")
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_reconciliation_artifact_endpoint_reads_fixture(client):
    path = Path(__file__).parent / "fixtures" / "phase_d" / "reconciliation.json"

    response = await client.get("/api/realtest/reconciliation-artifact", params={"path": str(path)})

    assert response.status_code == 200
    assert response.json()["case_id"] == "phase-d-fixture"
    assert response.json()["mismatch_buckets"]["formula_or_runtime_mismatch"] == 1


@pytest.mark.asyncio
async def test_ratchet_artifact_endpoint_reads_fixture(client):
    path = Path(__file__).parent / "fixtures" / "phase_d" / "ratchet.json"

    response = await client.get("/api/realtest/ratchet-artifact", params={"path": str(path)})

    assert response.status_code == 200
    assert response.json()["schema"] == "recon_ratchet_baseline/4"
    assert response.json()["counts"]["match_rate"] == 0.75


@pytest.mark.asyncio
async def test_artifact_endpoint_rejects_paths_outside_configured_roots(client, tmp_path):
    path = tmp_path / "outside.json"
    path.write_text("{}", encoding="utf-8")

    response = await client.get("/api/realtest/ratchet-artifact", params={"path": str(path)})

    assert response.status_code == 403
