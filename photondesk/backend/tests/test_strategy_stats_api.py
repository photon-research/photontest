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
@pytest.mark.parametrize("window", [{"period": "full"}, {"period": "oos", "split_date": "2021-01-01"}])
@pytest.mark.parametrize("named", [True, False], ids=["named in its metrics", "stored before that"])
async def test_a_tracker_adds_nothing_to_the_account(client, stores, window, named):
    session_store, run_store = stores
    plain, a, b, book = _two_strategy_run(session_store, run_store)
    beside = [2 * x for x in a]
    beside_trade = {"strategy_name": "Part", "entry_date_idx": 300, "exit_date_idx": 310, "pnl": 5000.0, "bars_held": 10,
                    "shares": 10, "entry_price": 1000.0, "is_tracker": True, "account_participating": False}
    run = run_store.create_run(plain.session_id, {}, "demo_etf")
    data = run_store.get_strategy_data(plain.id)
    data["strategy_metrics"].append({"name": "Part", "NetProfit": beside[-1] - beside[0], "Initial Capital": beside[0],
                                     **({"is_tracker": True} if named else {})})
    series = {**plain.equity_series, "curves": {**plain.equity_series["curves"], strategy_curve_key("Part"): beside}}
    run_store.complete_run(run.id, metrics=plain.metrics, equity_series=series, trades=[*plain.trades, beside_trade],
                           duration_ms=1, strategy_data=data)

    async def rows(run_id):
        answer = await client.post("/api/stats", json={"run_ids": [run_id], "scope": "strategies", **window})
        return {("Account" if row["is_portfolio"] else row["strategy"]): row for row in answer.json()["rows"]}

    before, after = await rows(plain.id), await rows(run.id)
    part = after.pop("Part")
    assert (part["is_tracker"], part["contribution"]) == (True, None) and part["metrics"]["NetProfit"] > 0
    assert "is_tracker" not in part["metrics"]
    assert after["Account"]["metrics"] == before["Account"]["metrics"]
    assert {name: row["contribution"] for name, row in after.items()} == {
        name: row["contribution"] for name, row in before.items()}


def _run_with_leftover_cash(session_store, run_store, older):
    """Two strategies in a book that also paid 300 of interest, spread over 2021. An ``older`` run stored that money as
    one more strategy."""
    session = session_store.create(SessionCreate(name="Cash", portfolio_config={}))
    run = run_store.create_run(session.id, {}, "demo_etf")
    dates = _dates()
    a, b = _curve(len(dates), 50000.0, 0.0005), _curve(len(dates), 50000.0, 0.0002)
    first = next(i for i, day in enumerate(dates) if day >= "2021")
    cash = [-300.0 * max(0, i - first + 1) / (len(dates) - first) for i in range(len(dates))]
    key = strategy_curve_key("UNALLOCATED_CASH")
    curves = {"Combined": [sum(x) for x in zip(a, b, cash)], strategy_curve_key("A"): a, strategy_curve_key("B"): b,
              **({key: cash} if older else {})}
    run_store.complete_run(
        run.id, metrics={"Initial Capital": 100000.0, "NetProfit": curves["Combined"][-1] - 100000.0},
        equity_series={"dates": dates, "curves": curves, "drawdowns": {name: [0.0] * len(dates) for name in curves},
                       "trading_days_per_year": 252, "timeframe": "1d", "is_intraday": False},
        trades=[], duration_ms=1,
        strategy_data={"strategy_metrics": [
            {"name": "A", "NetProfit": a[-1] - 50000.0, "Initial Capital": 50000.0},
            {"name": "B", "NetProfit": b[-1] - 50000.0, "Initial Capital": 50000.0},
            {"name": "UNALLOCATED_CASH", "NetProfit": -300.0, **({"MaxDD": 3e17, "Sharpe": 0.2} if older else {})}],
            **({} if older else {"leftover_cash": cash})},
    )
    return run.id, key


@pytest.mark.asyncio
@pytest.mark.parametrize("older", [True, False])
@pytest.mark.parametrize("window, profit", [({"period": "full"}, -300.0),
                                            ({"period": "custom", "start": "2020-01-01", "end": "2020-12-31"}, 0.0),
                                            ({"period": "custom", "start": "2021-01-01", "end": "2021-12-31"}, -300.0)])
async def test_leftover_cash_is_one_money_line(client, stores, window, profit, older):
    run_id, key = _run_with_leftover_cash(*stores, older)
    run = stores[1].get(run_id)
    assert key not in run.equity_series["curves"] and "drawdowns" not in run.equity_series
    rows = (await client.post("/api/stats", json={"run_ids": [run_id], "scope": "strategies", **window})).json()["rows"]
    assert [row["strategy"] for row in rows] == [None, "A", "B", None]
    cash = rows[-1]
    assert not cash["is_portfolio"] and cash["corr_to_book"] is None
    assert set(cash["metrics"]) == {"NetProfit"} and cash["metrics"]["NetProfit"] == pytest.approx(profit, abs=1e-6)
    assert sum(row["contribution"] for row in rows[1:]) == pytest.approx(100.0, abs=1e-4)
    for path in ("strategy-metrics", "strategy-exposure", "periods"):
        assert "UNALLOCATED_CASH" not in (await client.get(f"/api/runs/{run_id}/{path}")).text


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


@pytest.mark.asyncio
async def test_percentages_follow_the_money_the_strategy_sizes_from(client, stores):
    """A sizes from the account, so its windows, years and correlation read its account curve; an older run has none."""
    session_store, run_store = stores
    older, a, _, book = _two_strategy_run(session_store, run_store)
    account = [100000.0 * (1 + (x / 50000.0 - 1) / 2) for x in a]
    series = {**older.equity_series, "strategy_percent": {
        strategy_curve_key("A"): {"equity_curve_percent": account, "percent_start": 100000.0, "percent_base": "account"},
        strategy_curve_key("B"): {"percent_base": "allocation"}}}
    session = session_store.create(SessionCreate(name="New", portfolio_config={}))
    run = run_store.create_run(session.id, {}, "demo_etf")
    run_store.complete_run(run.id, metrics=older.metrics, equity_series=series, trades=older.trades, duration_ms=1,
                           strategy_data=run_store.get_strategy_data(older.id))
    first = next(i for i, day in enumerate(series["dates"]) if day >= "2021")
    body = {"run_ids": [older.id, run.id], "scope": "strategies", "period": "custom", "start": "2021-01-01"}
    rows = {(row["run_id"], row["strategy"]): row for row in (await client.post("/api/stats", json=body)).json()["rows"]}
    old, new = rows[older.id, "A"], rows[run.id, "A"]
    assert new["metrics"]["TotalReturnPct"] == pytest.approx((account[-1] / account[first - 1] - 1) * 100)
    assert old["metrics"]["TotalReturnPct"] == pytest.approx((a[-1] / a[first - 1] - 1) * 100)
    assert new["metrics"]["NetProfit"] == old["metrics"]["NetProfit"] == pytest.approx(a[-1] - a[first - 1])
    assert rows[run.id, "B"]["metrics"] == rows[older.id, "B"]["metrics"]
    years = (await client.get(f"/api/runs/{run.id}/periods?freq=Y")).json()["curves"][strategy_curve_key("A")]
    assert years == pytest.approx([(account[first - 1] / 100000.0 - 1) * 100, (account[-1] / account[first - 1] - 1) * 100])


def test_script_run_windows_keep_the_saved_script_percentages(tmp_path):
    """The whole window of a stored script run gives each strategy its saved numbers, a tracker included."""
    from types import SimpleNamespace

    from photondesk.services.run_manager import _equity_series_from_result_model
    from photontest.app_services.worker.worker_main import _rts_result_model
    from photontest.realtest_execution import run_rts

    dates = pd.bdate_range("2021-01-01", periods=300)
    close = [100 + 8 * ((i % 40) / 40) + i * 0.02 for i in range(len(dates))]
    pd.DataFrame({"Date": dates, "Symbol": "AAA", "Open": close, "High": close, "Low": close, "Close": close,
                  "Volume": 1e6}).to_csv(tmp_path / "bars.csv", index=False)
    text = "Settings:\n    AccountSize: 100000\n" + "".join(
        f"Strategy: {name}\n    Side: Long\n    QtyType: Percent\n    Quantity: 50\n    EntrySetup: C > MA(C, {n})\n"
        f"    ExitRule: C < MA(C, {n})\n{extra}" for name, n, extra in
        (("Fast", 5, ""), ("Slow", 20, ""), ("Copy", 5, "    Tracker: True\n")))
    raw = run_rts("book.rts", mode="test", source_text=text, data=str(tmp_path / "bars.csv"),
                  engine_options={"core": "rust_only"}).results
    model = _rts_result_model("run", "book.rts", raw)
    series = _equity_series_from_result_model(model)
    run = SimpleNamespace(id="script", trades=model.trades, equity_series=series, metrics=model.portfolio_metrics)
    data = {"strategy_metrics": model.strategy_metrics, "exposure": model.exposure, "positions_count": None}
    for saved in model.strategy_metrics:
        curve = series["curves"][strategy_curve_key(saved["name"])]
        whole, _ = _calculate(run, data, saved["name"], curve, series, series["dates"], 0, len(dates) - 1)
        for key in ("NetProfit", "TotalReturnPct", "CAGR", "MaxDD", "Sharpe", "AvgExposure"):
            assert whole[key] == pytest.approx(saved[key]), (saved["name"], key)
        half = [_calculate(run, data, saved["name"], curve, series, series["dates"], *w)[0] for w in ((0, 149), (150, 299))]
        growth = (1 + half[0]["TotalReturnPct"] / 100) * (1 + half[1]["TotalReturnPct"] / 100)
        assert growth == pytest.approx(1 + saved["TotalReturnPct"] / 100)
        assert sum(part["NetProfit"] for part in half) == pytest.approx(saved["NetProfit"])

    # one strategy that sizes from half its own equity: the run's own windows keep its percentages too
    from photondesk.services.run_stats import compute_window_metrics

    solo = text[:text.index("Strategy: Slow")] + "    Allocation: S.Equity / 2\n"
    raw = run_rts("book.rts", mode="test", source_text=solo, data=str(tmp_path / "bars.csv"),
                  engine_options={"core": "rust_only"}).results
    model = _rts_result_model("run", "book.rts", raw)
    run = SimpleNamespace(id="solo", trades=model.trades, equity_series=_equity_series_from_result_model(model),
                          metrics=model.portfolio_metrics)
    whole = compute_window_metrics(run)["metrics"]
    for key in ("NetProfit", "TotalReturnPct", "CAGR", "MaxDD"):
        assert whole[key] == pytest.approx(model.portfolio_metrics[key]), key


@pytest.mark.asyncio
async def test_a_script_that_does_not_compound_adds_its_returns_up_in_every_window(client, stores):
    """50,000 in year one and 10,000 in year two on a fixed 100,000 are 50% and 10%, for the book and the strategy."""
    session_store, run_store = stores
    dates = ["2020-06-30", "2020-12-31", "2021-06-30", "2021-12-31"]
    profit = [20000.0, 30000.0, 4000.0, 6000.0]
    accounting = {"realtest_compounded": False, "realtest_drawdown_compounded": False, "realtest_start_equity": 100000.0,
                  "realtest_first_entry_date": dates[0], "realtest_period_profit": profit,
                  "realtest_period_allocation": [100000.0] * 4}
    curve = [120000.0, 150000.0, 154000.0, 160000.0]
    key = strategy_curve_key("A")
    session = session_store.create(SessionCreate(name="Fixed", portfolio_config={}))
    run = run_store.create_run(session.id, {}, "demo_etf")
    run_store.complete_run(
        run.id, metrics={"Initial Capital": 100000.0, "NetProfit": 60000.0}, trades=[], duration_ms=1,
        equity_series={"dates": dates, "curves": {"Combined": curve, key: curve}, "trading_days_per_year": 252,
                       "timeframe": "1d", "is_intraday": False, "realtest_accounting": accounting, "strategy_percent": {
                           key: {**accounting, "equity_curve_percent": curve, "percent_start": 100000.0,
                                 "percent_base": "allocation"}}},
        strategy_data={"strategy_metrics": [{"name": "A", "NetProfit": 60000.0, "Initial Capital": 100000.0}]})
    years = (await client.get(f"/api/runs/{run.id}/periods?freq=Y")).json()["curves"]
    assert years["Combined"] == years[key] == pytest.approx([50.0, 10.0])
    body = {"run_ids": [run.id], "scope": "strategies", "period": "custom", "start": "2021-01-01"}
    for row in (await client.post("/api/stats", json=body)).json()["rows"]:
        assert row["metrics"]["TotalReturnPct"] == pytest.approx(10.0), row["strategy"]
        assert row["metrics"]["NetProfit"] == pytest.approx(10000.0)


@pytest.mark.asyncio
async def test_agents_are_told_what_the_percentages_are_of(client, stores):
    session_store, run_store = stores
    older, *_ = _two_strategy_run(session_store, run_store)
    answer = (await client.get(f"/api/runs/{older.id}/strategy-metrics")).json()
    assert answer["percentages"] == "older run: percentages were measured the earlier way"
    assert "percent_base" not in answer["strategies"][0]
    run = run_store.create_run(older.session_id, {}, "demo_etf")
    bases = {strategy_curve_key("A"): {"percent_base": "account"}, strategy_curve_key("B"): {"percent_base": "allocation"}}
    run_store.complete_run(run.id, metrics=older.metrics, equity_series={**older.equity_series, "strategy_percent": bases},
                           trades=[], duration_ms=1, strategy_data=run_store.get_strategy_data(older.id))
    answer = (await client.get(f"/api/runs/{run.id}/strategy-metrics")).json()
    assert [row["percent_base"] for row in answer["strategies"]] == ["account", "allocation"]
    assert answer["percentages"] == "percentages are of the account, or of a strategy's own allocation"


def _script_run(stores, profit, *, allocation=None, equity=None, compounded=False, dd=False, metrics=None, name="A", **data):
    """A stored one-strategy script run on 100,000 with these bar profits, half a year apart."""
    dates = ["2020-06-30", "2020-12-31", "2021-06-30", "2021-12-31"]
    curve = equity or [100000.0 + sum(profit[:i + 1]) for i in range(4)]
    accounting = {"realtest_compounded": compounded, "realtest_drawdown_compounded": dd, "realtest_start_equity": 100000.0,
                  "realtest_first_entry_date": dates[0], "realtest_period_profit": profit,
                  "realtest_period_allocation": allocation or [100000.0] * 4}
    key = strategy_curve_key("A")
    session = stores[0].create(SessionCreate(name="Script", portfolio_config={}))
    run = stores[1].create_run(session.id, {}, "demo_etf")
    stores[1].complete_run(
        run.id, metrics={"Initial Capital": 100000.0, "NetProfit": sum(profit)}, trades=[], duration_ms=1,
        equity_series={"dates": dates, "curves": {"Combined": curve, key: curve}, "trading_days_per_year": 252,
                       "timeframe": "1d", "is_intraday": False, "realtest_accounting": accounting,
                       "strategy_percent": {key: {**accounting, "percent_base": "allocation"}}},
        strategy_data={"strategy_metrics": metrics or [{"name": name, "NetProfit": sum(profit), "Initial Capital": 100000.0,
                                                        "Final Equity": curve[-1]}], **data})
    return run.id


@pytest.mark.asyncio
async def test_a_deposit_into_a_strategy_is_no_loss_of_idle_cash(client, stores):
    """10,000 put into the strategy, no trading: neither the book, the strategy nor the idle cash earned or lost."""
    run_id = _script_run(stores, [0.0] * 4, equity=[100000.0, 110000.0, 110000.0, 110000.0], leftover_cash=[0.0] * 4,
                         metrics=[{"name": "A", "NetProfit": 0.0, "Initial Capital": 100000.0, "Final Equity": 110000.0}])
    for window in ({"period": "full"}, {"period": "custom", "start": "2020-07-01"}, {"period": "custom", "start": "2021-01-01"}):
        rows = (await client.post("/api/stats", json={"run_ids": [run_id], "scope": "strategies", **window})).json()["rows"]
        assert [row["metrics"]["NetProfit"] for row in rows] == pytest.approx([0.0] * 3), window


@pytest.mark.asyncio
async def test_a_period_without_a_base_is_empty_not_an_error(client, stores):
    run_id = _script_run(stores, [-100000.0, 5000.0, 0.0, 0.0], allocation=[100000.0, 0.0, 5000.0, 5000.0], compounded=True)
    answer = await client.get(f"/api/runs/{run_id}/periods?freq=Y")
    assert answer.status_code == 200 and answer.json()["curves"][strategy_curve_key("A")] == [None, None]


@pytest.mark.asyncio
async def test_a_growing_allocation_does_not_change_the_base_of_a_script_that_does_not_compound(client, stores):
    """``Compounded: False`` with ``Allocation: Combined(S.Equity)``: 10,000 in year two is 10% of the start everywhere."""
    run_id = _script_run(stores, [20000.0, 30000.0, 4000.0, 6000.0], allocation=[100000.0, 120000.0, 150000.0, 154000.0], dd=True)
    body = {"run_ids": [run_id], "scope": "strategies", "period": "custom", "start": "2021-01-01"}
    for row in (await client.post("/api/stats", json=body)).json()["rows"]:
        assert row["metrics"]["TotalReturnPct"] == pytest.approx(10.0), row["strategy"]
    years = (await client.get(f"/api/runs/{run_id}/periods?freq=Y")).json()["curves"]
    assert years["Combined"] == years[strategy_curve_key("A")] == pytest.approx([50.0, 10.0])
    # the drawdown still falls from the level the run had reached, not from the start
    falling = _script_run(stores, [20000.0, 30000.0, -15000.0, 0.0], allocation=[100000.0, 120000.0, 150000.0, 135000.0], dd=True)
    rows = (await client.post("/api/stats", json={**body, "run_ids": [falling]})).json()["rows"]
    assert rows[0]["metrics"]["MaxDD"] == pytest.approx(10.0)


@pytest.mark.asyncio
async def test_the_monthly_table_gets_the_recorded_returns(client, stores):
    run_id = _script_run(stores, [20000.0, 30000.0, 4000.0, 6000.0])
    series = stores[1].get(run_id).equity_series
    assert series["returns"]["Combined"] == series["returns"][strategy_curve_key("A")] == pytest.approx([0.2, 0.3, 0.04, 0.06])
    assert sorted(series["added"]) == ["Combined", strategy_curve_key("A")] and not series["cash_flows"]


@pytest.mark.asyncio
async def test_an_older_run_saved_under_its_file_name_keeps_its_strategy_windows(client, stores):
    run_id = _script_run(stores, [20000.0, 30000.0, 4000.0, 6000.0], name="Book")
    body = {"run_ids": [run_id], "scope": "strategies", "period": "custom", "start": "2021-01-01"}
    rows = (await client.post("/api/stats", json=body)).json()["rows"]
    assert rows[1]["strategy"] == "A" and rows[1]["metrics"]["NetProfit"] == pytest.approx(10000.0)
    answer = (await client.get(f"/api/runs/{run_id}/strategy-metrics")).json()
    assert answer["strategies"][0]["name"] == "A" and answer["percentages"] == "percentages are of its allocation"


@pytest.mark.parametrize("dates, year", [(pd.date_range("2020-01-03", periods=120, freq="W-FRI"), 52), (pd.date_range("2020-01-01", periods=120), 365),
                                         (pd.bdate_range("2020-01-01", periods=120), 252)], ids=["weeks", "every day", "weekdays"])
def test_a_strategy_counts_the_year_as_its_account_does(stores, dates, year):
    session_store, run_store = stores
    run = run_store.create_run(session_store.create(SessionCreate(name="One", portfolio_config={})).id, {}, "demo_etf")
    curve = _curve(120, 100000.0, 0.0005)
    run_store.complete_run(run.id, metrics={"Initial Capital": 100000.0}, trades=[], duration_ms=1, equity_series={
        "dates": [f"{day:%Y-%m-%d}" for day in dates], "curves": {"Combined": curve, strategy_curve_key("A"): curve}, "drawdowns": {},
        "trading_days_per_year": 252, "timeframe": "1d", "is_intraday": False}, strategy_data={"strategy_metrics": [{"name": "A"}]})
    window = strategy_window(run_store.get(run.id), run_store.get_strategy_data(run.id), f"{dates[1]:%Y-%m-%d}")
    returns = pd.Series(curve).pct_change().dropna()
    from types import SimpleNamespace

    from photondesk.services.run_manager import _equity_series_from_result_model
    model = SimpleNamespace(equity_dates=[f"{day:%Y-%m-%d}" for day in dates], equity_curves={"Combined": curve},
                            temporal_contract={"timeframe": "1d", "is_intraday": False, "trading_days_per_year": 252})
    assert _equity_series_from_result_model(model)["trading_days_per_year"] == year  # the page's rolling Sharpe
    assert window["strategies"][0]["metrics"]["Sharpe"] == pytest.approx(returns.mean() / returns.std() * year ** 0.5, rel=2e-2)
