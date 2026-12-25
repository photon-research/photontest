"""Review batch P1-15a: PhotonDesk walk-forward and Monte Carlo (DUX-00, DBE-03, DBE-13,
DBE-21, DBE-12, DBE-08)."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
from photontest.app_services.adapters import photontest_adapter as real_adapter

from photondesk.db import get_connection, init_db
from photondesk.services.walk_forward import WalkForwardService


@pytest.fixture()
def conn(tmp_path):
    init_db(tmp_path / "t.db")
    conn = get_connection(tmp_path / "t.db")
    now = "2026-01-01T00:00:00Z"
    conn.execute(
        "INSERT INTO sessions (id, name, created_at, updated_at) VALUES ('s1', 'T', ?, ?)",
        (now, now),
    )
    conn.execute(
        "INSERT INTO runs (id, session_id, run_number, status, created_at) "
        "VALUES ('r1', 's1', 1, 'completed', ?)",
        (now,),
    )
    conn.commit()
    yield conn
    conn.close()


def _config(start: str, end: str) -> dict:
    return {
        "name": "WF",
        "strategies": [{
            "name": "RSI2", "side": "long",
            "entry_setup": "RSI(2) < 15", "exit_rule": "RSI(2) > 50",
            "max_positions": 5, "qty_type": "percent", "quantity": 0.2, "indicators": [],
        }],
        "initial_capital": 100000,
        "data_source": "demo_etf",
        "start_date": start,
        "end_date": end,
        "engine_options": {},
    }


def _fake_adapter(dates: list[str], curve, trades_for_window):
    """Adapter double whose functions keep the real signatures (create_autospec)."""

    class FakePortfolioConfig(SimpleNamespace):
        def to_json(self):
            return "{}"

    def convert(run_id, spec, results, metrics, emit_progress=None):
        lo = dates.index(spec.engine_options.get("analysis_start", spec.start_date))
        hi = dates.index(spec.end_date)
        return SimpleNamespace(
            equity_dates=dates[lo:hi + 1],
            equity_curves={"Combined": [curve(i) for i in range(lo, hi + 1)]},
            trades=trades_for_window(hi - lo + 1),
        )

    return SimpleNamespace(
        PortfolioConfig=SimpleNamespace(from_dict=lambda p: FakePortfolioConfig(
            name=p["name"], data_source=p["data_source"], start_date=p["start_date"],
            end_date=p["end_date"], initial_capital=p["initial_capital"],
        )),
        RunSpec=lambda **kw: SimpleNamespace(**kw),
        load_data=lambda spec: object(),
        load_timeframe_sources=lambda spec: {},
        run_backtest=lambda spec, data, portfolio_config=None: {},
        calculate_metrics_safe=create_autospec(
            real_adapter.calculate_metrics_safe, return_value={"Sharpe": 1.0, "MaxDD": 5.0, "Trades": 99}
        ),
        convert_to_result_model=create_autospec(real_adapter.convert_to_result_model, side_effect=convert),
    )


def _run_fixed(service, dates, equity_series_extra=None, **bars):
    service.create_job("wf", "r1", {})
    return service.run_walk_forward(
        job_id="wf",
        run_id="r1",
        portfolio_config={**_config(dates[0], dates[-1]), "warmup_bars": 60},
        equity_series={"dates": dates, "curves": {"Combined": [100000.0] * len(dates)},
                       **(equity_series_extra or {})},
        full_metrics={"Sharpe": 1.0, "CAGR": 0.1, "MaxDD": 10.0},
        **(bars or {"in_sample_bars": 100, "oos_bars": 50, "step_bars": 50}),
    )


def test_rolling_wfo_windows_complete(conn):
    """DUX-00: the real adapter runs every fixed-parameter OOS window (all used to error)."""
    adapter = __import__("photondesk.services.run_manager", fromlist=["_import_adapter"])._import_adapter()
    config = _config("2020-01-01", "2021-06-30")
    pc = adapter.PortfolioConfig.from_dict(config)
    spec = adapter.RunSpec(
        portfolio_name=pc.name, data_source=pc.data_source, start_date=pc.start_date,
        end_date=pc.end_date, initial_capital=pc.initial_capital,
        engine_options={"use_portfolio_config": True, "portfolio_config_json": pc.to_json()},
    )
    raw = adapter.run_backtest(spec, adapter.load_data(spec), portfolio_config=pc)
    metrics = adapter.calculate_metrics_safe(raw, initial_capital=pc.initial_capital)
    full = adapter.convert_to_result_model("full", spec, raw, metrics)

    service = WalkForwardService(conn)
    service.create_job("wf", "r1", {})
    result = service.run_walk_forward(
        job_id="wf", run_id="r1", portfolio_config=config,
        equity_series={"dates": full.equity_dates, "curves": full.equity_curves},
        full_metrics=full.portfolio_metrics,
        in_sample_bars=150, oos_bars=50, step_bars=50,
    )

    assert result is not None, service.get_job("wf")["error_message"]
    assert len(result["windows"]) >= 3
    assert [w["status"] for w in result["windows"]] == ["completed"] * len(result["windows"]), [
        w.get("error") for w in result["windows"]
    ]
    assert result["status"] == "completed"
    assert sum(w["oos_trades"] for w in result["windows"]) > 0


def test_fixed_wfo_counts_oos_trades(conn, monkeypatch):
    """DBE-03: a window counts the trades that exit inside its OOS bars, not a metric key."""
    dates = [d.isoformat() for d in (datetime(2020, 1, 1) + timedelta(days=i) for i in range(200))]
    dates = [d[:10] for d in dates]

    def trades(n_bars):
        # 60 warmup bars precede the OOS slice: exits at 10 (warmup) and None (open) do not count.
        return [
            {"pnl": 1.0, "entry_date_idx": 0, "exit_date_idx": 10},
            {"pnl": 1.0, "entry_date_idx": 5, "exit_date_idx": 60},
            {"pnl": 1.0, "entry_date_idx": 61, "exit_date_idx": n_bars - 1},
            {"pnl": None, "entry_date_idx": 62, "exit_date_idx": None},
            {"pnl": 1.0, "exit_date_idx": 65, "account_participating": False},
        ]

    adapter = _fake_adapter(dates, lambda i: 100000.0 + i, trades)
    monkeypatch.setattr("photondesk.services.run_manager._import_adapter", lambda: adapter)

    result = _run_fixed(WalkForwardService(conn), dates)

    assert [w["oos_trades"] for w in result["windows"]] == [2, 2]
    assert result["wf_metrics"]["n_trades"] == 4


def test_fixed_wfo_hourly_annualisation(conn, monkeypatch):
    """DBE-13: hourly runs use session metrics and slice OOS by bar, not by day."""
    start = datetime(2021, 1, 1, tzinfo=timezone.utc)
    dates = [(start + timedelta(hours=i)).isoformat() for i in range(260)]
    growth = 1.0001
    adapter = _fake_adapter(dates, lambda i: 100000.0 * growth ** i, lambda n: [])
    monkeypatch.setattr("photondesk.services.run_manager._import_adapter", lambda: adapter)

    result = _run_fixed(
        WalkForwardService(conn), dates,
        {"timeframe": "1h", "is_intraday": True, "bars_per_session": 24, "trading_days_per_year": 365,
         "session_labels": [date[:10] for date in dates],
         "session_policy": {"kind": "calendar_day", "timezone": "UTC"}},
    )

    assert result["status"] == "completed"
    # OOS starts mid-day (bar 100 is 04:00): no warmup bar of that day leaks in.
    assert result["oos_equity"]["dates"][:50] == dates[100:150]
    values = result["oos_equity"]["values"]
    daily = list(dict(zip([d[:10] for d in result["oos_equity"]["dates"]], values)).values())
    expected = (daily[-1] / 100000.0) ** (365 / len(daily)) - 1.0  # from the money before the first bar
    assert result["wf_metrics"]["cagr"] == round(expected, 4)


def test_monte_carlo_on_rts_run_completes(conn):
    """DBE-12: an RTS Test run has no receipt; Monte Carlo completes and skips the leaderboard."""
    from photondesk.services.experiment_store import ExperimentStore
    from photondesk.services.monte_carlo import MonteCarloService
    from photondesk.services.run_store import RunStore

    experiments = ExperimentStore(conn)
    service = MonteCarloService(conn, run_store=RunStore(conn), experiment_store=experiments)
    service.create_job("mc", "r1", "monte_carlo", "trade_shuffle", {})
    trades = [{"pnl": p, "exit_date": f"2020-01-{i + 2:02d}"} for i, p in enumerate([100.0, -50.0, 80.0, 20.0])]

    service.start_trade_shuffle("mc", trades, 100000.0, 50, {}, seed=1)

    job = service.get_job("mc")
    assert job["status"] == "completed", job["error_message"]
    assert experiments.all() == []


@pytest.mark.asyncio
async def test_failed_optimization_has_reason(conn, monkeypatch):
    """DBE-08: a failed optimization and a failed true WFO keep their reason."""
    from photondesk.models import OptimizeParam, OptimizeSpec, WalkForwardOptimizeRequest
    from photondesk.routes import optimize as routes
    from photondesk.services.optimization_store import OptimizationStore
    from photondesk.services.optimizer_service import OptimizationService
    from photondesk.services.run_manager import RunManager
    from photondesk.services.run_store import RunStore

    store = OptimizationStore(conn)
    run_store = RunStore(conn)
    service = OptimizationService(store, run_store, RunManager(run_store), max_workers=1)
    spec = OptimizeSpec(
        params=[OptimizeParam(path="engine.slippage_bps", values=[0, 10])],
        objective="sharpe", method="grid", overfit_gate=False, n_workers=1, max_trials=2,
    )
    opt = service.create("s1", _config("2020-01-01", "2021-01-01"), spec)

    def boom(*args, **kwargs):
        raise RuntimeError("data source unavailable")

    monkeypatch.setattr(service, "_run_core", boom)
    await service.execute(opt.id, "s1", _config("2020-01-01", "2021-01-01"), spec)
    failed = store.get(opt.id)
    assert failed.status == "failed"
    assert failed.error_message == "data source unavailable"

    wfo_body = WalkForwardOptimizeRequest(params=[OptimizeParam(path="engine.slippage_bps", values=[0])])
    wfo = store.create("s1", {"method": "wfo"}, total_trials=3)
    monkeypatch.setattr(routes, "_get_optimization_store", lambda: store)
    monkeypatch.setattr(
        routes, "_get_walk_forward_service",
        lambda: SimpleNamespace(run_walk_forward_optimize_sync=boom),
    )
    await routes._execute_walk_forward_optimization(wfo.id, {}, wfo_body)
    failed = store.get(wfo.id)
    assert failed.status == "failed"
    assert failed.error_message == "data source unavailable"


def test_existing_v6_database_gains_optimization_error_column(tmp_path):
    path = tmp_path / "v6.db"
    init_db(path)
    old = get_connection(path)
    old.execute("ALTER TABLE optimizations DROP COLUMN error_message")
    old.execute("PRAGMA user_version=6")
    old.commit()
    old.close()

    init_db(path)
    migrated = get_connection(path)
    try:
        columns = {row[1] for row in migrated.execute("PRAGMA table_info(optimizations)")}
        assert "error_message" in columns
    finally:
        migrated.close()


def test_intraday_wfo_metrics_use_reporting_sessions():
    from photondesk.services.walk_forward import _compute_wf_metrics
    from photontest.metrics.curve_metrics import curve_metrics

    # Mid-session losses recover at the close; full-run risk metrics see daily closes.
    dates = [f"2024-01-{day:02d}T{hour}:00:00+00:00" for day in range(1, 7) for hour in (10, 11)]
    closes = [100.0, 102.0, 101.0, 104.0, 103.0, 106.0]
    values = [value for close in closes for value in (close * 0.8, close)]
    series = {"is_intraday": True, "bars_per_session": 2, "trading_days_per_year": 252,
              "session_labels": [f"2024-01-{day:02d}" for day in range(1, 7) for _ in range(2)],
              "session_policy": {"kind": "calendar_day", "timezone": "UTC"}}
    expected = curve_metrics([100.0, *closes])  # the money before the first bar, then each close
    actual = _compute_wf_metrics(values, 100.0, equity_series=series, dates=dates)
    assert actual["sharpe"] == round(expected.sharpe, 4)
    assert actual["max_dd"] == round(expected.max_dd_signed_fraction, 4)
    assert actual["n_observations"] == 6
