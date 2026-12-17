from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.app_services.adapters import photontest_adapter as adapter
from photontest.metrics.benchmark import build_benchmark_comparison


def _daily(values: list[float], *, periods_per_year: int = 252) -> dict:
    dates = pd.date_range("2025-01-06", periods=len(values), freq="D")
    return {
        "equity_curve": values,
        "bar_dates": list(dates),
        "dates": [value.strftime("%Y-%m-%d") for value in dates],
        "is_intraday": False,
        "timeframe": "1d",
        "trading_days_per_year": periods_per_year,
    }


def test_b01_common_reporting_sessions_keep_partial_edges_and_use_overnight_keys() -> None:
    bar_dates = pd.to_datetime(
        [
            "2025-01-05 19:00Z",  # partial first session
            "2025-01-06 18:00Z",
            "2025-01-06 19:00Z",
            "2025-01-07 18:00Z",
            "2025-01-07 19:00Z",
            "2025-01-08 18:00Z",
            "2025-01-08 19:00Z",
            "2025-01-09 18:00Z",  # partial final session
        ]
    )
    strategy = {
        "equity_curve": [99.0, 100.0, 101.0, 101.0, 103.0, 103.0, 106.0, 999.0],
        "bar_dates": list(bar_dates),
        "is_intraday": True,
        "timeframe": "1h",
        "bars_per_session": 2,
        "trading_days_per_year": 365,
        "session_labels": [
            20250105,
            20250106,
            20250106,
            20250107,
            20250107,
            20250108,
            20250108,
            20250109,
        ],
        "session_policy": {
            "kind": "economic_session",
            "timezone": "UTC",
            "boundary_time": "18:00",
        },
    }
    reference = {
        **_daily([10.0, 10.1, 10.2, 10.3], periods_per_year=365),
        "bar_dates": list(pd.date_range("2025-01-05", periods=4, freq="D", tz="UTC")),
    }

    payload = build_benchmark_comparison(
        strategy,
        reference,
        benchmark_id="fixture:overnight",
        benchmark_label="Benchmark: overnight",
    )

    assert payload["status"] == "available"
    assert payload["periods_per_year"] == 365
    assert payload["interval"] == {
        "start": "2025-01-05",
        "end": "2025-01-08",
        "observations": 4,
    }
    assert payload["alignment_basis"] == "common_reporting_sessions"
    assert payload["strategy"]["TotalReturnPct"] == pytest.approx(
        (106.0 / 99.0 - 1.0) * 100.0
    )


def test_b02_external_projection_never_backfills_a_future_close(monkeypatch) -> None:
    dates = [
        "2025-01-06T09:00:00+00:00",
        "2025-01-06T10:00:00+00:00",
        "2025-01-07T09:00:00+00:00",
        "2025-01-07T10:00:00+00:00",
    ]
    downloaded = pd.DataFrame(
        {"Close": [100.0, 110.0]},
        index=pd.DatetimeIndex(["2025-01-06", "2025-01-07"], name="Date"),
    )

    class FakeYF:
        @staticmethod
        def download(*args, **kwargs):
            return downloaded

    monkeypatch.setitem(__import__("sys").modules, "yfinance", FakeYF)

    benchmark = adapter.compute_benchmark_equity(
        "yfinance:SPY",
        dates,
        100_000.0,
        session_labels=[20250106, 20250106, 20250107, 20250107],
        is_intraday=True,
        bars_per_session=2,
        session_policy={"kind": "calendar_day", "timezone": "UTC"},
    )

    assert benchmark is not None
    assert np.isnan(benchmark["equity"][0])
    assert benchmark["equity"][1:] == pytest.approx(
        [100_000.0, 100_000.0, 110_000.0]
    )


def test_b03_tracker_and_external_producers_share_identical_comparison_math() -> None:
    strategy = _daily([100.0, 101.0, 103.0, 102.0, 106.0])
    same_reference = _daily([50.0, 51.0, 50.0, 53.0, 55.0])

    tracker = build_benchmark_comparison(
        strategy,
        same_reference,
        benchmark_id="tracker:buy_hold",
        benchmark_label="Tracker: buy_hold",
    )
    external = build_benchmark_comparison(
        strategy,
        same_reference,
        benchmark_id="yfinance:SPY",
        benchmark_label="Benchmark: SPY",
    )

    assert tracker["benchmark"] == external["benchmark"]
    assert tracker["relative"] == external["relative"]
    assert tracker["interval"] == external["interval"]


@pytest.mark.parametrize("periods_per_year", [252, 365])
def test_b04_backend_payload_uses_declared_reporting_year(periods_per_year: int) -> None:
    payload = build_benchmark_comparison(
        _daily([100.0, 101.0, 99.0, 103.0], periods_per_year=periods_per_year),
        _daily([100.0, 100.5, 101.5, 102.0], periods_per_year=periods_per_year),
        benchmark_id="fixture:BM",
        benchmark_label="Benchmark: BM",
    )

    assert payload["status"] == "available"
    assert payload["periods_per_year"] == periods_per_year
    assert payload["benchmark"]["Volatility"] > 0


def test_b04_managed_intraday_metrics_keep_session_metadata() -> None:
    metrics = adapter.calculate_metrics_safe(
        {
            "equity_curve": [100.0, 101.0, 101.0, 103.0, 103.0, 106.0],
            "initial_capital": 100.0,
            "final_equity": 106.0,
            "trades": [],
            "position_history": [0, 0, 0, 0, 0, 0],
            "bar_dates": list(
                pd.date_range("2025-01-06 18:00Z", periods=6, freq="h")
            ),
            "is_intraday": True,
            "timeframe": "1h",
            "bars_per_session": 2,
            "trading_days_per_year": 365,
            "session_labels": [
                20250106,
                20250106,
                20250107,
                20250107,
                20250108,
                20250108,
            ],
            "session_policy": {
                "kind": "economic_session",
                "timezone": "UTC",
                "boundary_time": "18:00",
            },
        },
        initial_capital=100.0,
    )

    assert metrics["Periods"] == 3


def test_b05_missing_intraday_metadata_is_explicitly_unavailable() -> None:
    payload = build_benchmark_comparison(
        {
            "equity_curve": [100.0, 101.0, 102.0],
            "bar_dates": pd.to_datetime(
                ["2025-01-06 09:00Z", "2025-01-06 10:00Z", "2025-01-07 09:00Z"]
            ),
            "is_intraday": True,
            "timeframe": "1h",
            "trading_days_per_year": 252,
        },
        _daily([10.0, 11.0, 12.0]),
        benchmark_id="fixture:BM",
        benchmark_label="Benchmark: BM",
    )

    assert payload["status"] == "unavailable"
    assert "session_labels" in payload["diagnostic"]


def test_b05_unavailable_provider_returns_specific_diagnostic() -> None:
    payload = adapter.compute_benchmark_equity(
        "unsupported:BM",
        ["2025-01-06", "2025-01-07", "2025-01-08"],
    )

    assert payload is not None
    assert payload["status"] == "unavailable"
    assert payload["diagnostic"] == "unsupported benchmark provider: unsupported"


def test_b06_account_statistics_use_portfolio_trades_and_keep_tracker_diagnostics(monkeypatch) -> None:
    real_trade = {"symbol": "REAL", "pnl": -20.0}
    tracker_trade = {"symbol": "TRACK", "pnl": 20.0}

    def fake_run(*args, **kwargs):
        return [
            {
                "strategy_name": "Real",
                "equity_curve": [100_000.0, 99_980.0],
                "equity_curve_alloc": [100_000.0, 99_980.0],
                "trades": [dict(real_trade)],
                "position_history": [0, 0],
            },
            {
                "strategy_name": "Tracker",
                "is_tracker": True,
                "equity_curve": [100_000.0, 100_020.0],
                "equity_curve_alloc": [100_000.0, 100_020.0],
                "trades": [dict(tracker_trade)],
                "position_history": [0, 0],
            },
            {
                "strategy_name": "PORTFOLIO",
                "equity_curve": [100_000.0, 99_980.0],
                "final_equity": 99_980.0,
                "trades": [{**real_trade, "strategy": "Real"}],
                "position_history": [0, 0],
            },
        ]

    monkeypatch.setattr("photontest.engine_advanced_fast.run_backtest_advanced_fast", fake_run)
    monkeypatch.setattr(adapter, "_validate_realized_account_contract", lambda *args: "fixture")
    data = pd.DataFrame(
        {"O": [100.0, 100.0], "H": [100.0, 100.0], "L": [100.0, 100.0], "C": [100.0, 100.0], "V": [1.0, 1.0]},
        index=pd.MultiIndex.from_product(
            [pd.to_datetime(["2025-01-06", "2025-01-07"]), ["REAL"]],
            names=["date", "symbol"],
        ),
    )
    from photontest.app_services.domain.models import RunSpec
    from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig

    config = PortfolioConfig(
        name="P",
        strategies=[
            StrategyConfig(name="Real", entry_setup="1", exit_rule="0"),
            StrategyConfig(name="Tracker", entry_setup="1", exit_rule="0", is_tracker=True),
        ],
    )
    result = adapter.run_backtest(
        RunSpec("P", "synthetic", "2025-01-06", "2025-01-07", initial_capital=100_000.0),
        data,
        portfolio_config=config,
    )

    assert result["account_trades"] == [{**real_trade, "strategy": "Real", "account_participating": True, "is_tracker": False}]
    assert {trade["symbol"] for trade in result["trades"]} == {"REAL", "TRACK"}
    tracker = next(trade for trade in result["trades"] if trade["symbol"] == "TRACK")
    assert tracker["is_tracker"] is True
    assert tracker["account_participating"] is False

    metrics = adapter.calculate_metrics_safe(result, initial_capital=100_000.0)
    assert metrics["Trades"] == 1
    assert metrics["PctWins"] == 0.0


def test_interior_reference_gap_is_not_annualized_as_one_reporting_session():
    strategy = _daily([100., 101., 102., 103., 104.])
    reference = _daily([100., 102., 103., 104.])
    reference["bar_dates"] = [strategy["bar_dates"][index] for index in (0, 2, 3, 4)]
    payload = build_benchmark_comparison(strategy, reference,
                                         benchmark_id="fixture:gap", benchmark_label="Gap")
    assert payload["status"] == "unavailable"
    assert "missing reporting sessions" in payload["diagnostic"]
