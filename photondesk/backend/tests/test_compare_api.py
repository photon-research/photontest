"""Comparison workbench API: metric registry, period stats, periods, run labels."""

import math

import pandas as pd
import pytest
from httpx import ASGITransport, AsyncClient

import photondesk.main as main_module
from photondesk.db import get_connection, init_db
from photondesk.main import app
from photondesk.models import SessionCreate
from photondesk.services.run_manager import RunManager
from photondesk.services.run_stats import compute_window_metrics, exposure_series
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore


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


def _business_days(start: str, end: str) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(start, end)]


def _completed_run(session_store, run_store, *, config=None, growth=0.0004, name="S"):
    """A stored run with a smooth equity curve over 2020-2022 and two trades."""
    session = session_store.create(SessionCreate(name=name, portfolio_config=config or {}))
    run = run_store.create_run(session.id, config or {}, "demo_etf")
    dates = _business_days("2020-01-01", "2022-12-31")
    equity = [100000.0]
    for i in range(1, len(dates)):
        wobble = 0.002 if i % 7 == 0 else -0.001 if i % 5 == 0 else 0.0
        equity.append(equity[-1] * (1 + growth + wobble))
    trades = [
        {"entry_date_idx": 10, "exit_date_idx": 40, "pnl": 1200.0, "bars_held": 30,
         "symbol": "A", "shares": 100, "entry_price": 500.0},
        {"entry_date_idx": 400, "exit_date_idx": 430, "pnl": -500.0, "bars_held": 30,
         "symbol": "B", "shares": 50, "entry_price": 400.0},
    ]
    run_store.complete_run(
        run.id,
        metrics={"Initial Capital": 100000, "Sharpe": 1.0},
        equity_series={
            "dates": dates,
            "curves": {"Combined": equity},
            "drawdowns": {},
            "trading_days_per_year": 252,
            "timeframe": "1d",
            "is_intraday": False,
        },
        trades=trades,
        duration_ms=1,
    )
    return run_store.get(run.id), dates, equity


@pytest.mark.asyncio
async def test_registry_lists_engine_metric_keys_in_order(client, stores):
    resp = await client.get("/api/metrics/registry")
    assert resp.status_code == 200
    data = resp.json()
    keys = [m["key"] for m in data["metrics"]]
    assert keys[:3] == ["NetProfit", "TotalReturnPct", "CAGR"]
    by_key = {m["key"]: m for m in data["metrics"]}
    assert by_key["MaxDD"]["good_direction"] == "lower"
    assert by_key["MaxDD"]["unit"] == "pct"
    assert by_key["CAGR"]["unit"] == "fraction"
    assert set(m["group"] for m in data["metrics"]) <= set(data["groups"])


@pytest.mark.asyncio
async def test_full_period_matches_independent_calculation(client, stores):
    run, dates, equity = _completed_run(*stores)
    resp = await client.post("/api/stats", json={"run_ids": [run.id], "period": "full"})
    assert resp.status_code == 200
    row = resp.json()["rows"][0]
    assert row["bars"] == len(dates)
    m = row["metrics"]
    assert m["NetProfit"] == pytest.approx(equity[-1] - 100000.0)
    peak, worst = equity[0], 0.0
    for value in equity:
        peak = max(peak, value)
        worst = min(worst, (value - peak) / peak * 100)
    assert m["MaxDD"] == pytest.approx(-worst)
    assert m["Trades"] == 2


@pytest.mark.asyncio
async def test_is_oos_split_partitions_net_profit_and_trades(client, stores):
    run, dates, equity = _completed_run(*stores)
    split = "2022-01-01"
    is_resp = await client.post("/api/stats", json={"run_ids": [run.id], "period": "is", "split_date": split})
    oos_resp = await client.post("/api/stats", json={"run_ids": [run.id], "period": "oos", "split_date": split})
    is_row, oos_row = is_resp.json()["rows"][0], oos_resp.json()["rows"][0]
    assert is_row["end"] < split <= oos_row["start"]
    total = equity[-1] - 100000.0
    # Profits add up because OOS opens at the IS closing equity.
    assert is_row["metrics"]["NetProfit"] + oos_row["metrics"]["NetProfit"] == pytest.approx(total)
    assert is_row["metrics"]["Trades"] == 2 and oos_row["metrics"]["Trades"] == 0
    assert is_row["bars"] + oos_row["bars"] == len(dates)


@pytest.mark.asyncio
async def test_year_rows_compound_to_the_full_return(client, stores):
    run, _, equity = _completed_run(*stores)
    resp = await client.post("/api/stats", json={"run_ids": [run.id], "period": "year"})
    rows = resp.json()["rows"]
    assert [r["period"] for r in rows] == ["2020", "2021", "2022"]
    growth = math.prod(1 + r["metrics"]["TotalReturnPct"] / 100 for r in rows)
    assert growth == pytest.approx(equity[-1] / 100000.0)


@pytest.mark.asyncio
async def test_stats_rejects_missing_split_and_unknown_runs(client, stores):
    run, _, _ = _completed_run(*stores)
    resp = await client.post("/api/stats", json={"run_ids": [run.id], "period": "oos"})
    assert resp.status_code == 422
    resp = await client.post("/api/stats", json={"run_ids": ["nope"], "period": "full"})
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_changed_vs_baseline_lists_config_differences(client, stores):
    session_store, run_store = stores
    base, _, _ = _completed_run(session_store, run_store, config={"max_positions": 5, "name": "A"})
    other, _, _ = _completed_run(session_store, run_store, config={"max_positions": 3, "name": "A"})
    resp = await client.post(
        "/api/stats",
        json={"run_ids": [base.id, other.id], "period": "full", "baseline_run_id": base.id},
    )
    rows = {r["run_id"]: r for r in resp.json()["rows"]}
    assert rows[base.id]["changed"] == []
    assert rows[other.id]["changed"] == [{"key": "max_positions", "from": 5, "to": 3}]


@pytest.mark.asyncio
async def test_changed_vs_baseline_counts_the_lines_of_a_script(client, stores):
    """A script's run has no settings of its own to compare: its text says what changed."""
    text = "Settings:\n    AccountSize: 1\nStrategy: A\n    Side: Long\n"
    texts = [text, text.replace(": 1", ": 2").replace("Long", "Short"), text + "// a note\n", text]
    runs = []
    for source in texts:
        run, _, _ = _completed_run(*stores)
        stores[1]._conn.execute("UPDATE runs SET source_text = ?, source_format = 'rts' WHERE id = ?", (source, run.id))
        runs.append(run.id)
    resp = await client.post("/api/stats", json={"run_ids": runs, "period": "full", "baseline_run_id": runs[0]})
    rows = {r["run_id"]: [change["to"] for change in r["changed"]] for r in resp.json()["rows"]}
    assert [rows[run] for run in runs] == [[], ["2 lines differ"], ["1 line differs"], []]


@pytest.mark.asyncio
async def test_periods_endpoint_returns_non_cumulative_returns(client, stores):
    run, _, equity = _completed_run(*stores)
    resp = await client.get(f"/api/runs/{run.id}/periods?freq=Y")
    assert resp.status_code == 200
    data = resp.json()
    assert data["periods"] == ["2020", "2021", "2022"]
    yearly = data["curves"]["Combined"]
    assert math.prod(1 + v / 100 for v in yearly) == pytest.approx(equity[-1] / 100000.0)
    monthly = (await client.get(f"/api/runs/{run.id}/periods?freq=M")).json()
    assert len(monthly["periods"]) == 36
    assert (await client.get(f"/api/runs/{run.id}/periods?freq=W")).status_code == 422


@pytest.mark.asyncio
async def test_exposure_endpoint_mean_matches_avg_exposure(client, stores):
    run, dates, _ = _completed_run(*stores)
    data = (await client.get(f"/api/runs/{run.id}/exposure")).json()
    assert len(data["exposure"]) == len(dates)
    assert max(data["exposure"]) > 0
    stats = (await client.post("/api/stats", json={"run_ids": [run.id]})).json()["rows"][0]["metrics"]
    assert sum(data["exposure"]) / len(dates) == pytest.approx(stats["AvgExposure"])


@pytest.mark.asyncio
async def test_stored_book_exposure_survives_full_and_empty_trade_windows(client, stores):
    run, dates, _ = _completed_run(*stores)
    series = dict(run.equity_series)
    values = [0.8 if date >= "2022-01-01" else 0.4 for date in dates]
    series["exposure"] = {"Combined": values}
    stored = stores[1].create_run(run.session_id, {}, "demo_etf")
    stores[1].complete_run(stored.id, metrics=run.metrics, equity_series=series,
                           trades=run.trades, duration_ms=1)
    run = stores[1].get(stored.id)
    full = (await client.post("/api/stats", json={"run_ids": [run.id]})).json()["rows"][0]
    oos = (await client.post("/api/stats", json={"run_ids": [run.id], "period": "oos",
                                              "split_date": "2022-01-01"})).json()["rows"][0]
    assert full["metrics"]["AvgExposure"] == pytest.approx(sum(values) / len(values) * 100)
    assert oos["metrics"]["AvgExposure"] == pytest.approx(80.)
    exposed = (await client.get(f"/api/runs/{run.id}/exposure")).json()["exposure"]
    assert exposed == [v * 100 for v in values]


@pytest.mark.asyncio
async def test_intraday_window_stats_cross_daylight_saving_time(client, stores):
    """Stored minute dates carry -05:00 and -04:00 offsets; windows still use the engine path."""
    from photontest.metrics.calculator import MetricsCalculator

    session_store, run_store = stores
    session = session_store.create(SessionCreate(name="Intraday", portfolio_config={}))
    run = run_store.create_run(session.id, {}, "demo_etf")
    stamps = [
        pd.Timestamp(f"{day} {clock}", tz="America/New_York")
        for day in ("2024-03-07", "2024-03-08", "2024-03-11", "2024-03-12")
        for clock in ("09:30", "12:00", "15:59")
    ]
    equity = [100000.0 * (1 + 0.001 * i + (0.002 if i % 4 == 1 else 0.0)) for i in range(len(stamps))]
    exposure = [0.0, 0.5, 0.0] * 4
    policy = {"kind": "calendar_day", "market": "equity", "timezone": "America/New_York",
              "boundary_time": "00:00"}
    run_store.complete_run(
        run.id,
        metrics={"Initial Capital": 100000},
        equity_series={
            "dates": [s.isoformat() for s in stamps],
            "curves": {"Combined": equity},
            "drawdowns": {},
            "exposure": {"Combined": exposure},
            "trading_days_per_year": 252,
            "bars_per_session": 3,
            "timeframe": "1m",
            "is_intraday": True,
            "session_policy": policy,
        },
        trades=[],
        duration_ms=1,
    )

    resp = await client.post("/api/stats", json={
        "run_ids": [run.id], "period": "custom", "start": "2024-03-08", "end": "2024-03-12"})
    assert resp.status_code == 200
    metrics = resp.json()["rows"][0]["metrics"]
    engine = MetricsCalculator({
        "equity_curve": equity[2:], "initial_capital": equity[2], "final_equity": equity[-1],
        "trades": [], "is_intraday": True, "bar_dates": stamps[2:], "session_policy": policy,
        "bars_per_session": 3, "trading_days_per_year": 252,
    }).calculate_all()
    assert metrics["Sharpe"] == pytest.approx(engine["Sharpe"])
    assert metrics["MaxDD"] == pytest.approx(engine["MaxDD"])
    # Exposure counts window bars only: three sessions of (0, 50%, 0).
    assert metrics["AvgExposure"] == pytest.approx(50 / 3)


@pytest.mark.asyncio
async def test_intraday_economic_session_runs_forward_stored_session_labels(client, stores):
    """A2-04: a non-midnight session boundary needs the stored labels, not only the policy."""
    from photontest.metrics.calculator import MetricsCalculator, calendar_periods_per_year

    session_store, run_store = stores
    session = session_store.create(SessionCreate(name="Futures", portfolio_config={}))
    run = run_store.create_run(session.id, {}, "demo_etf")
    stamps = [
        pd.Timestamp(f"{day} {clock}", tz="America/New_York")
        for day in ("2024-03-05", "2024-03-06", "2024-03-07", "2024-03-10")
        for clock in ("18:00", "23:00")
    ]
    # Each 18:00 bar opens the next economic session, which closes at 23:00; Sunday's opens
    # Monday's (the engine's CME_Equity session ids for these bars).
    labels = [20240306, 20240306, 20240307, 20240307, 20240308, 20240308, 20240311, 20240311]
    equity = [100000.0 * (1 + 0.001 * i + (0.002 if i % 3 == 1 else 0.0)) for i in range(len(stamps))]
    policy = {"kind": "economic_session", "market": "futures", "timezone": "America/New_York",
              "boundary_time": "18:00"}
    run_store.complete_run(
        run.id,
        metrics={"Initial Capital": 100000},
        equity_series={
            "dates": [s.isoformat() for s in stamps],
            "curves": {"Combined": equity},
            "drawdowns": {},
            "exposure": {"Combined": [0.0, 0.5] * 4},
            "trading_days_per_year": 252,
            "bars_per_session": 2,
            "timeframe": "5h",
            "is_intraday": True,
            "session_policy": policy,
            "session_labels": labels,
        },
        trades=[],
        duration_ms=1,
    )

    resp = await client.post("/api/stats", json={
        "run_ids": [run.id], "period": "custom", "start": "2024-03-06", "end": "2024-03-10"})
    assert resp.status_code == 200
    metrics = resp.json()["rows"][0]["metrics"]
    # The run's periods per year: a Sunday-evening open alone is not 24/7 data.
    periods_per_year = calendar_periods_per_year(stamps, 252, labels)
    assert periods_per_year == 252 and calendar_periods_per_year(stamps, 252) == 252
    engine = MetricsCalculator({
        "equity_curve": equity[1:], "initial_capital": equity[1], "final_equity": equity[-1],
        "trades": [], "is_intraday": True, "bar_dates": stamps[1:], "session_policy": policy,
        "session_labels": labels[1:], "bars_per_session": 2, "trading_days_per_year": 252,
    }, periods_per_year=periods_per_year).calculate_all()
    assert metrics["Sharpe"] == pytest.approx(engine["Sharpe"])
    assert metrics["MaxDD"] == pytest.approx(engine["MaxDD"])
    assert (await client.get(f"/api/runs/{run.id}/exposure")).status_code == 200


@pytest.mark.asyncio
async def test_seven_day_run_windows_annualize_like_the_run(client, stores):
    """D2: a daily run that trades on weekends annualizes on 365 periods in every Desk window, as
    the run path (calculate_metrics_safe over the run's bar dates) does; a weekday-only window
    of it does not switch to 252."""
    from photontest.app_services.adapters.photontest_adapter import calculate_metrics_safe
    from photontest.metrics.calculator import MetricsCalculator

    session_store, run_store = stores
    session = session_store.create(SessionCreate(name="Crypto", portfolio_config={}))
    run = run_store.create_run(session.id, {}, "demo_etf")
    days = pd.date_range("2024-01-01", periods=60, freq="D")
    equity = [100000.0]
    for i in range(1, len(days)):
        equity.append(equity[-1] * (1.001 + (0.004 if i % 3 == 0 else -0.002 if i % 4 == 0 else 0.0)))
    run_store.complete_run(
        run.id, metrics={"Initial Capital": 100000},
        equity_series={"dates": [d.strftime("%Y-%m-%d") for d in days], "curves": {"Combined": equity},
                       "drawdowns": {}, "trading_days_per_year": 252},
        trades=[], duration_ms=1)

    full = (await client.post("/api/stats", json={"run_ids": [run.id]})).json()["rows"][0]["metrics"]
    stored = calculate_metrics_safe({"equity_curve": equity, "initial_capital": 100000.0,
                                     "final_equity": equity[-1], "trades": [], "bar_dates": list(days),
                                     "trading_days_per_year": 252}, initial_capital=100000.0)
    assert full["Sharpe"] == pytest.approx(stored["Sharpe"], rel=1e-9)

    # Monday 2024-01-08 to Friday 2024-01-12: the previous bar (Sunday) is the opening capital.
    week = (await client.post("/api/stats", json={
        "run_ids": [run.id], "period": "custom", "start": "2024-01-08", "end": "2024-01-12"})).json()
    window = MetricsCalculator({"equity_curve": equity[6:12], "initial_capital": equity[6],
                                "final_equity": equity[11], "trades": [], "trading_days_per_year": 252},
                               periods_per_year=365).calculate_all()
    assert week["rows"][0]["metrics"]["Sharpe"] == pytest.approx(window["Sharpe"], rel=1e-9)


@pytest.mark.asyncio
async def test_legacy_mar_run_shows_the_overview_value_in_compare(client, stores):
    """A run saved before the 2026-08 engine fix stored MAR = ROR / |MaxDD| (100x too
    small). Overview rescales it (`normalizeDisplayMetrics`: x100, Calmar = MAR);
    the workbench recomputes with the current engine and must give the same number."""
    run, _, _ = _completed_run(*stores)
    fresh = compute_window_metrics(run)["metrics"]
    ror, max_dd = fresh["ROR"], fresh["MaxDD"]
    legacy = {**run.metrics, "ROR": ror, "MaxDD": max_dd, "MAR": ror / abs(max_dd), "Calmar": 0.0018}
    stored = stores[1].create_run(run.session_id, {}, "demo_etf")
    stores[1].complete_run(stored.id, metrics=legacy, equity_series=run.equity_series,
                           trades=run.trades, duration_ms=1)
    overview_mar = legacy["MAR"] * 100
    row = (await client.post("/api/stats", json={"run_ids": [stored.id]})).json()["rows"][0]
    assert row["metrics"]["MAR"] == pytest.approx(overview_mar, rel=1e-9)
    assert row["metrics"]["Calmar"] == pytest.approx(overview_mar, rel=1e-9)


@pytest.mark.asyncio
async def test_patch_run_label_and_notes(client, stores):
    run, _, _ = _completed_run(*stores)
    resp = await client.patch(f"/api/runs/{run.id}", json={"label": " ma 30/50 ", "notes": "faster MA"})
    assert resp.status_code == 200
    assert resp.json() == {"id": run.id, "label": "ma 30/50", "notes": "faster MA"}
    # Omitted fields stay unchanged; the label shows in summaries.
    await client.patch(f"/api/runs/{run.id}", json={"notes": "n2"})
    stored = stores[1].get(run.id)
    assert (stored.label, stored.notes) == ("ma 30/50", "n2")
    assert stores[1].list_runs(run.session_id)[0].label == "ma 30/50"
    assert (await client.patch("/api/runs/nope", json={"label": "x"})).status_code == 404


def test_full_window_reproduces_engine_metrics_on_the_golden_run():
    """Golden: the slice-and-recompute path equals the engine's run-time metrics."""
    from tests.golden.shape import run_golden_backtest

    run = run_golden_backtest()
    assert run.status == "completed", run.error_message
    window = compute_window_metrics(run)
    exposure = exposure_series(run)["exposure"]
    # Persisted exposure terms come from float32 engine weights; averaging the
    # JSON floats in Python can differ by their single-precision rounding.
    assert sum(exposure) / len(exposure) == pytest.approx(run.metrics["AvgExposure"], rel=1e-7)
    stored = run.metrics or {}
    for key, value in stored.items():
        recomputed = window["metrics"].get(key)
        if value is None or recomputed is None:
            assert value == recomputed, key
        else:
            precision = 1e-7 if key == "AvgExposure" else 1e-9
            assert recomputed == pytest.approx(value, rel=precision, abs=1e-9), key
