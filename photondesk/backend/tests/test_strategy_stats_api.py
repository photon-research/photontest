"""Strategy drill-down: saved per-strategy engine output and its endpoints."""

import pandas as pd
import pytest
from httpx import ASGITransport, AsyncClient

import photondesk.main as main_module
from photondesk.db import get_connection, init_db
from photondesk.main import app
from photondesk.models import SessionCreate
from photondesk.services.run_manager import RunManager
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore
from photondesk.services.strategy_stats import (
    _calculate,
    strategy_curve_key,
    strategy_exposure,
    strategy_window,
)


@pytest.fixture()
def stores(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    session_store = SessionStore(conn)
    run_store = RunStore(conn)
    main_module._session_store = session_store
    main_module._run_store = run_store
    main_module._run_manager = RunManager(run_store)
    yield session_store, run_store
    conn.close()
    main_module._session_store = None
    main_module._run_store = None
    main_module._run_manager = None


@pytest.fixture()
def client():
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


def _dates() -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2020-01-01", "2021-12-31")]


def _curve(n: int, start: float, growth: float) -> list[float]:
    out = [start]
    for i in range(1, n):
        out.append(out[-1] * (1 + growth + (0.001 if i % 4 == 0 else -0.0005)))
    return out


def _two_strategy_run(session_store, run_store, *, save_strategy_data=True):
    """A stored two-strategy run; the book is the sum of the strategy curves."""
    session = session_store.create(SessionCreate(name="Two", portfolio_config={}))
    run = run_store.create_run(session.id, {}, "demo_etf")
    dates = _dates()
    a = _curve(len(dates), 50000.0, 0.0005)
    b = _curve(len(dates), 50000.0, 0.0002)
    book = [x + y for x, y in zip(a, b)]
    trades = [
        {"strategy_name": "A", "entry_date_idx": 5, "exit_date_idx": 30, "pnl": 900.0,
         "bars_held": 25, "shares": 10, "entry_price": 1000.0},
        {"strategy_name": "A", "entry_date_idx": 180, "exit_date_idx": 200, "pnl": -200.0,
         "bars_held": 20, "shares": 10, "entry_price": 1000.0},
        {"strategy_name": "B", "entry_date_idx": 100, "exit_date_idx": 250, "pnl": 400.0,
         "bars_held": 150, "shares": 20, "entry_price": 500.0},
    ]
    strategy_data = None
    if save_strategy_data:
        strategy_data = {
            "strategy_metrics": [
                {"name": "A", "NetProfit": a[-1] - 50000.0, "Initial Capital": 50000.0, "Trades": 2},
                {"name": "B", "NetProfit": b[-1] - 50000.0, "Initial Capital": 50000.0, "Trades": 1},
            ],
            "strategy_metric_states": [
                {"name": "B", "states": {"ProfitFactor": {"status": "positive_infinity"}}},
            ],
            "exposure": None,
            "positions_count": {strategy_curve_key("A"): [1] * len(dates)},
        }
    run_store.complete_run(
        run.id,
        metrics={"Initial Capital": 100000.0, "NetProfit": book[-1] - 100000.0},
        equity_series={
            "dates": dates,
            "curves": {"Combined": book, strategy_curve_key("A"): a, strategy_curve_key("B"): b},
            "drawdowns": {},
            "trading_days_per_year": 252,
            "timeframe": "1d",
            "is_intraday": False,
        },
        trades=trades,
        duration_ms=1,
        strategy_data=strategy_data,
    )
    return run_store.get(run.id), a, b, book


def test_store_round_trips_strategy_data(stores):
    session_store, run_store = stores
    run, *_ = _two_strategy_run(session_store, run_store)
    data = run_store.get_strategy_data(run.id)
    assert [m["name"] for m in data["strategy_metrics"]] == ["A", "B"]
    assert data["positions_count"][strategy_curve_key("A")][0] == 1
    assert data["exposure"] is None
    # Older runs and unknown ids return empty fields, not errors.
    assert run_store.get_strategy_data("nope") == {
        "strategy_metrics": None, "strategy_metric_states": None, "exposure": None, "positions_count": None,
        "pnl_attribution": None, "refused_entries": None,
    }


@pytest.mark.asyncio
async def test_pnl_attribution_endpoint_serves_the_saved_breakdown(client, stores):
    session_store, run_store = stores
    run, *_ = _two_strategy_run(session_store, run_store)
    off = (await client.get(f"/api/runs/{run.id}/pnl-attribution")).json()
    assert off == {"run_id": run.id, "pnl_attribution": None, "refused_entries": None}
    attribution = {"dates": ["2021-01-04"], "portfolio_pnl": [5.0], "by_strategy": {"A": [4.0]},
                   "by_side": {"long": [4.0], "short": [0.0]}, "by_stats_group": {}, "account_residual": [1.0]}
    session = session_store.create(SessionCreate(name="Attr", portfolio_config={}))
    other = run_store.create_run(session.id, {}, "demo_etf")
    run_store.complete_run(
        other.id, metrics={}, equity_series={"dates": ["2021-01-04"], "curves": {"Combined": [5.0]}},
        trades=[], duration_ms=1,
        strategy_data={"pnl_attribution": attribution, "refused_entries": [{"date": "2021-01-04"}] * 3},
    )
    body = (await client.get(f"/api/runs/{other.id}/pnl-attribution")).json()
    assert body == {"run_id": other.id, "pnl_attribution": attribution, "refused_entries": 3}
    assert (await client.get("/api/runs/nope/pnl-attribution")).status_code == 404


@pytest.mark.asyncio
async def test_strategy_metrics_endpoint_serves_each_strategy(client, stores):
    """The MCP get_rts_run(part="strategies") reads this for Desk runs."""
    session_store, run_store = stores
    run, *_ = _two_strategy_run(session_store, run_store)
    body = (await client.get(f"/api/runs/{run.id}/strategy-metrics")).json()
    assert body["run_id"] == run.id and [m["name"] for m in body["strategies"]] == ["A", "B"]
    assert (await client.get("/api/runs/nope/strategy-metrics")).status_code == 404


@pytest.mark.asyncio
async def test_refused_entries_endpoint_pages_the_recorded_list(client, stores):
    session_store, run_store = stores
    run, *_ = _two_strategy_run(session_store, run_store)
    off = (await client.get(f"/api/runs/{run.id}/refused-entries")).json()
    assert off == {"run_id": run.id, "total": None, "offset": 0, "rows": []}
    session = session_store.create(SessionCreate(name="Refused", portfolio_config={}))
    other = run_store.create_run(session.id, {}, "demo_etf")
    refused = [{"date": f"2021-01-{i + 1:02d}", "strategy": "A", "symbol": "SPY", "reason_code": 3,
                "cap_name": "MaxPositions", "cap_owner_type": "strategy", "cap_owner": "A"} for i in range(5)]
    run_store.complete_run(
        other.id, metrics={}, equity_series={"dates": ["2021-01-04"], "curves": {"Combined": [5.0]}},
        trades=[], duration_ms=1, strategy_data={"refused_entries": refused},
    )
    page = (await client.get(f"/api/runs/{other.id}/refused-entries?offset=2&limit=2")).json()
    assert page == {"run_id": other.id, "total": 5, "offset": 2, "rows": refused[2:4]}
    last = (await client.get(f"/api/runs/{other.id}/refused-entries?offset=4&limit=2")).json()
    assert last["rows"] == refused[4:]
    assert (await client.get(f"/api/runs/{other.id}/refused-entries?limit=0")).status_code == 422
    assert (await client.get("/api/runs/nope/refused-entries")).status_code == 404


@pytest.mark.asyncio
async def test_full_period_returns_saved_engine_values(client, stores):
    run, a, b, book = _two_strategy_run(*stores)
    resp = await client.post("/api/stats", json={"run_ids": [run.id], "period": "full", "scope": "strategies"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["strategies_saved"] == {run.id: True}
    rows = body["rows"]
    assert [(r["strategy"], r["is_portfolio"]) for r in rows] == [(None, True), ("A", False), ("B", False)]
    portfolio, row_a, row_b = rows
    assert row_a["source"] == "engine"
    # The saved dict, exactly, with the name moved out of the metrics.
    assert row_a["metrics"] == {"NetProfit": a[-1] - 50000.0, "Initial Capital": 50000.0, "Trades": 2}
    assert row_b["metric_states"] == {"ProfitFactor": {"status": "positive_infinity"}}
    assert portfolio["metrics"]["NetProfit"] == pytest.approx(book[-1] - 100000.0)
    assert row_a["contribution"] + row_b["contribution"] == pytest.approx(100.0)
    assert -1.0 <= row_a["corr_to_book"] <= 1.0


@pytest.mark.asyncio
async def test_is_oos_windows_recompute_and_partition_profit(client, stores):
    run, a, *_ = _two_strategy_run(*stores)
    split = "2021-01-01"
    rows = {}
    for period in ("is", "oos"):
        resp = await client.post("/api/stats", json={
            "run_ids": [run.id], "period": period, "split_date": split, "scope": "strategies",
        })
        assert resp.status_code == 200
        rows[period] = {r["strategy"]: r for r in resp.json()["rows"]}
    is_a, oos_a = rows["is"]["A"], rows["oos"]["A"]
    assert is_a["source"] == oos_a["source"] == "window"
    assert is_a["metrics"]["NetProfit"] + oos_a["metrics"]["NetProfit"] == pytest.approx(a[-1] - 50000.0)
    # Only strategy A's own trades count, by exit bar.
    assert is_a["metrics"]["Trades"] == 2 and oos_a["metrics"]["Trades"] == 0
    assert rows["is"]["B"]["metrics"]["Trades"] == 1


@pytest.mark.asyncio
async def test_old_runs_have_no_strategy_rows(client, stores):
    run, *_ = _two_strategy_run(*stores, save_strategy_data=False)
    resp = await client.post("/api/stats", json={"run_ids": [run.id], "period": "year", "scope": "strategies"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["strategies_saved"] == {run.id: False}
    assert all(r["is_portfolio"] for r in body["rows"])
    assert [r["period"] for r in body["rows"]] == ["2020", "2021"]
    # Curves are stored for old runs, so the charts still have exposure.
    resp = await client.get(f"/api/runs/{run.id}/strategy-exposure")
    assert resp.status_code == 200
    assert set(resp.json()["series"]) == {"A", "B"}


@pytest.mark.asyncio
async def test_runs_scope_is_unchanged(client, stores):
    run, *_ = _two_strategy_run(*stores)
    resp = await client.post("/api/stats", json={"run_ids": [run.id], "period": "full"})
    rows = resp.json()["rows"]
    assert len(rows) == 1 and "strategy" not in rows[0]


@pytest.mark.asyncio
async def test_strategy_periods_open_at_the_strategy_capital(client, stores):
    run, a, *_ = _two_strategy_run(*stores)
    resp = await client.get(f"/api/runs/{run.id}/periods?freq=Y")
    curve = resp.json()["curves"][strategy_curve_key("A")]
    index = pd.to_datetime(_dates())
    end_2020 = a[max(i for i, d in enumerate(index) if d.year == 2020)]
    assert curve[0] == pytest.approx((end_2020 / 50000.0 - 1) * 100, abs=1e-6)


def _golden_run_with_store():
    """The real two-strategy demo_etf golden backtest, keeping its store open."""
    import tempfile
    from pathlib import Path

    from tests.golden.shape import GOLDEN_CONFIG

    tmp = Path(tempfile.mkdtemp()) / "golden.db"
    init_db(tmp)
    conn = get_connection(tmp)
    conn.execute(
        "INSERT INTO sessions (id, name, workspace_id, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
        ("golden", "Golden", 0, "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"),
    )
    conn.commit()
    store = RunStore(conn)
    run = RunManager(store).execute_run("golden", GOLDEN_CONFIG)
    return conn, store, run


def test_golden_run_saves_engine_strategy_metrics_and_window_path_reproduces_them():
    """Golden: saved values are the engine's; the window path recomputes them exactly."""
    conn, store, run = _golden_run_with_store()
    try:
        assert run.status == "completed", run.error_message
        data = store.get_strategy_data(run.id)
        saved = {m["name"]: m for m in data["strategy_metrics"]}
        assert set(saved) == {"RSI2", "RSI5"}
        # The engine's position counts are saved too (here only the book's).
        assert "Combined" in data["positions_count"]

        window = strategy_window(run, data)
        assert [s["source"] for s in window["strategies"]] == ["engine", "engine"]
        # The portfolio row equals the run's Summary metrics.
        for key, value in (run.metrics or {}).items():
            got = window["portfolio"]["metrics"].get(key)
            if value is None or got is None:
                assert value == got, key
            else:
                assert got == pytest.approx(value, rel=1e-9, abs=1e-9), key

        series = run.equity_series
        dates = series["dates"]
        exposure = strategy_exposure(run, data)["series"]
        total = 0.0
        for name, engine in saved.items():
            key = strategy_curve_key(name)
            recomputed, _ = _calculate(run, data, name, series["curves"][key], series, dates, 0, len(dates) - 1)
            for metric, value in engine.items():
                if metric == "name":
                    continue
                got = recomputed.get(metric)
                if value is None or got is None or isinstance(value, str):
                    assert got == value, (name, metric)
                else:
                    assert got == pytest.approx(value, rel=1e-9, abs=1e-9), (name, metric)
            values = exposure[name]
            assert sum(values) / len(values) == pytest.approx(engine["AvgExposure"], rel=1e-6)
            total += engine["NetProfit"]
        # Strategy profits add up to the book's, apart from unattributed residual.
        assert total == pytest.approx(run.metrics["NetProfit"], rel=1e-6)
    finally:
        conn.close()
