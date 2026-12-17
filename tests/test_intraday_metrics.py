"""
Tests for intraday metrics aggregation.

Verifies:
- Sharpe/MaxDD computed on daily returns (not bar-level)
- MaxDD_bars >= MaxDD (bar-level worst case)
- Trade metrics use per-trade data (not daily aggregation)
- Aggregation on daily data is a no-op
- daily_dates and equity_curve_bars present after aggregation
"""
import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast
from photontest.metrics import calculate_metrics
from photontest.metrics.intraday_aggregation import aggregate_results_to_daily


def _make_1h_df(n_days: int = 10, seed: int = 42):
    trading_days = pd.bdate_range("2024-01-02", periods=n_days)
    hours = pd.timedelta_range("9:30:00", periods=7, freq="1h")
    timestamps = sorted(day + h for day in trading_days for h in hours)
    rng = np.random.default_rng(seed)
    closes = 100.0 + rng.standard_normal(len(timestamps)).cumsum() * 0.3
    rows = [(t, "AAA", c - 0.05, c + 0.05, c - 0.1, c, 500)
            for t, c in zip(timestamps, closes)]
    return (pd.DataFrame(rows, columns=["date","symbol","O","H","L","C","V"])
            .set_index(["date","symbol"]).sort_index())


def _make_daily_df(n_days: int = 20, seed: int = 42):
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    rng = np.random.default_rng(seed)
    closes = 100.0 + rng.standard_normal(n_days).cumsum() * 0.5
    rows = [(d, "AAA", c - 0.1, c + 0.1, c - 0.2, c, 1000)
            for d, c in zip(dates, closes)]
    return (pd.DataFrame(rows, columns=["date","symbol","O","H","L","C","V"])
            .set_index(["date","symbol"]).sort_index())


def test_intraday_aggregation_equity_curve_has_daily_length():
    df = _make_1h_df(n_days=5)
    strat = AdvancedStrategy(name="s", side="long", entry_setup="C > C[1]",
                              exit_rule="bars_held >= 3", max_positions=1,
                              qty_type="percent", quantity=0.3)
    res = run_backtest_advanced_fast(strat, df, initial_capital=10000.0,
                                     options={"timeframe": "1h"})
    agg = aggregate_results_to_daily(res)
    # After aggregation, equity curve should have n_days values (not n_bars)
    assert len(agg["equity_curve"]) == 5
    assert len(agg["daily_dates"]) == 5


def test_intraday_aggregation_bar_curve_preserved():
    df = _make_1h_df(n_days=5)
    strat = AdvancedStrategy(name="s", side="long", entry_setup="C > C[1]",
                              exit_rule="bars_held >= 3", max_positions=1,
                              qty_type="percent", quantity=0.3)
    res = run_backtest_advanced_fast(strat, df, initial_capital=10000.0,
                                     options={"timeframe": "1h"})
    agg = aggregate_results_to_daily(res)
    assert "equity_curve_bars" in agg
    assert len(agg["equity_curve_bars"]) == 5 * 7  # bar-level preserved


def test_maxdd_bars_ge_maxdd():
    """Bar-level max drawdown must be >= daily max drawdown."""
    df = _make_1h_df(n_days=10)
    strat = AdvancedStrategy(name="s", side="long", entry_setup="C > C[1]",
                              exit_rule="bars_held >= 5", max_positions=1,
                              qty_type="percent", quantity=0.5)
    res = run_backtest_advanced_fast(strat, df, initial_capital=10000.0,
                                     options={"timeframe": "1h"})
    agg = aggregate_results_to_daily(res)
    metrics = calculate_metrics(res)  # MetricsCalculator calls aggregation internally
    maxdd_daily = float(metrics.get("MaxDD", 0.0))
    maxdd_bars = float(agg.get("MaxDD_bars", 0.0))
    assert maxdd_bars >= maxdd_daily - 1e-6, (
        f"MaxDD_bars={maxdd_bars:.4f} should be >= MaxDD={maxdd_daily:.4f}"
    )


def test_metrics_calculator_uses_daily_periods_for_intraday():
    """After aggregation, periods_per_year used for Sharpe should be 252 (daily)."""
    df = _make_1h_df(n_days=20)
    strat = AdvancedStrategy(name="s", side="long", entry_setup="C > C[1]",
                              exit_rule="bars_held >= 7", max_positions=1,
                              qty_type="percent", quantity=0.3)
    res = run_backtest_advanced_fast(strat, df, initial_capital=10000.0,
                                     options={"timeframe": "1h"})
    from photontest.metrics.calculator import MetricsCalculator
    calc = MetricsCalculator(res)
    # After aggregation, periods_per_year should be trading_days_per_year=252, not 252*7=1764
    assert calc.periods_per_year == 252


def test_daily_aggregation_is_noop():
    """aggregate_results_to_daily on already-daily data returns same values."""
    df = _make_daily_df(n_days=10)
    strat = AdvancedStrategy(name="s", side="long", entry_setup="C > C[1]",
                              exit_rule="bars_held >= 3", max_positions=1,
                              qty_type="percent", quantity=0.3)
    res = run_backtest_advanced_fast(strat, df, initial_capital=10000.0)
    agg = aggregate_results_to_daily(res)
    # For daily data, aggregation should be a no-op (or identity)
    np.testing.assert_allclose(
        np.array(agg["equity_curve"], dtype=float),
        np.array(res["equity_curve"], dtype=float),
        rtol=1e-10,
        err_msg="Aggregation on daily data changed equity curve",
    )


def test_intraday_trades_preserved_not_aggregated():
    """Trade list must not be aggregated — each trade stays as a separate entry."""
    df = _make_1h_df(n_days=5)
    strat = AdvancedStrategy(name="s", side="long", entry_setup="C > 0",
                              exit_rule="bars_held >= 2", max_positions=1,
                              qty_type="percent", quantity=0.3)
    res = run_backtest_advanced_fast(strat, df, initial_capital=10000.0,
                                     options={"timeframe": "1h"})
    agg = aggregate_results_to_daily(res)
    # Trades must be identical in both (not aggregated to daily)
    assert len(agg.get("trades") or []) == len(res.get("trades") or [])


def test_aggregate_results_no_mutation():
    """aggregate_results_to_daily must return a NEW dict, not mutate input."""
    df = _make_1h_df(n_days=3)
    strat = AdvancedStrategy(name="s", side="long", entry_setup="C > C[1]",
                              exit_rule="bars_held >= 2", max_positions=1,
                              qty_type="percent", quantity=0.3)
    res = run_backtest_advanced_fast(strat, df, initial_capital=10000.0,
                                     options={"timeframe": "1h"})
    original_eq = list(res["equity_curve"])
    _ = aggregate_results_to_daily(res)
    assert list(res["equity_curve"]) == original_eq, "aggregate_results_to_daily mutated input"


def test_trade_expectancy_uses_trade_list_after_intraday_aggregation():
    """
    Intraday daily-aggregation must not alter trade-level metrics.
    Expectancy should be computed from individual trades as-is.
    """
    # Two trading days, four bars total (intraday shape marker)
    bar_dates = pd.to_datetime([
        "2024-01-02 09:30:00",
        "2024-01-02 15:30:00",
        "2024-01-03 09:30:00",
        "2024-01-03 15:30:00",
    ])
    # 3 trades, same capital_used=1000 each => expectancy = mean([5, -2, 3]) = 2.0 (%)
    trades = [
        {"pnl": 50.0, "entry_price": 100.0, "shares": 10.0, "bars_held": 1},
        {"pnl": -20.0, "entry_price": 100.0, "shares": 10.0, "bars_held": 1},
        {"pnl": 30.0, "entry_price": 100.0, "shares": 10.0, "bars_held": 1},
    ]
    res = {
        "strategy_name": "s",
        "equity_curve": [10000.0, 10020.0, 10010.0, 10060.0],
        "initial_capital": 10000.0,
        "final_equity": 10060.0,
        "trades": trades,
        "is_intraday": True,
        "timeframe": "1h",
        "trading_days_per_year": 252,
        "bars_per_session": 2,
        "bar_dates": bar_dates,
        "session_policy": {
            "kind": "calendar_day",
            "timezone": "naive",
            "boundary_time": "00:00",
        },
    }
    metrics = calculate_metrics(res)
    np.testing.assert_allclose(metrics.get("Expectancy", np.nan), 2.0, rtol=1e-10)
    assert metrics.get("Exits", 0) == 3


def test_aggregate_results_empty_bar_dates_is_noop():
    res = {
        "equity_curve": [10000.0, 10010.0],
        "bar_dates": [],
        "is_intraday": True,
        "trades": [],
    }
    out = aggregate_results_to_daily(res)
    # Early-exit should keep values unchanged but still return a copy.
    assert out is not res
    assert out["equity_curve"] == res["equity_curve"]


def test_aggregate_results_idempotent_on_already_aggregated_input():
    res = {
        "equity_curve": [10000.0, 10050.0, 10030.0],
        "equity_curve_bars": [10000.0, 10020.0, 10050.0, 10030.0],
        "daily_dates": [pd.Timestamp("2024-01-02").date(), pd.Timestamp("2024-01-03").date(), pd.Timestamp("2024-01-04").date()],
        "bar_dates": pd.to_datetime([
            "2024-01-02 09:30:00",
            "2024-01-02 15:30:00",
            "2024-01-03 09:30:00",
            "2024-01-03 15:30:00",
        ]),
        "is_intraday": True,
        "trades": [],
    }
    out = aggregate_results_to_daily(res)
    assert out["equity_curve"] == res["equity_curve"]
    assert out["daily_dates"] == res["daily_dates"]


def _session_result(
    dates: list[str], labels: list[object], equity: list[float]
) -> dict[str, object]:
    return {
        "equity_curve": equity,
        "bar_dates": pd.to_datetime(dates, utc=True),
        "session_labels": labels,
        "session_policy": {
            "kind": "economic_session",
            "timezone": "UTC",
            "boundary_time": "18:00",
        },
        "is_intraday": True,
        "trades": [],
    }


def test_aggregation_uses_economic_session_labels_across_midnight() -> None:
    result = _session_result(
        [
            "2024-01-02 18:00", "2024-01-02 23:00", "2024-01-03 01:00",
            "2024-01-03 18:00", "2024-01-03 23:00", "2024-01-04 01:00",
        ],
        [20240102, 20240102, 20240102, 20240103, 20240103, 20240103],
        [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
    )

    aggregated = aggregate_results_to_daily(result)

    assert aggregated["daily_dates"] == [20240102, 20240103]
    assert aggregated["equity_curve"] == [102.0, 105.0]
    assert aggregated["session_policy"] == result["session_policy"]


def test_aggregation_keeps_last_available_completed_bar_per_session() -> None:
    result = _session_result(
        ["2024-01-02 18:00", "2024-01-02 23:00", "2024-01-03 18:00"],
        [20240102, 20240102, 20240103],
        [100.0, 101.0, 102.0],
    )

    aggregated = aggregate_results_to_daily(result)

    assert aggregated["equity_curve"] == [101.0, 102.0]


def test_single_session_aggregation_does_not_treat_intrabar_moves_as_daily() -> None:
    result = _session_result(
        ["2024-01-02 18:00", "2024-01-02 20:00", "2024-01-02 22:00"],
        [20240102, 20240102, 20240102],
        [100.0, 110.0, 90.0],
    )

    aggregated = aggregate_results_to_daily(result)

    assert aggregated["daily_dates"] == [20240102]
    assert aggregated["equity_curve"] == [90.0]
    assert aggregated["equity_curve_bars"] == [100.0, 110.0, 90.0]
    assert aggregated["MaxDD_bars"] == pytest.approx(18.1818181818)

    from photontest.metrics.calculator import MetricsCalculator

    calculator = MetricsCalculator(result)
    assert calculator.periods == 1
    assert calculator.returns.tolist() == [0.0]
    assert calculator.max_dd_pct == 0.0


@pytest.mark.parametrize(
    ("dates", "labels", "message"),
    [
        (["2024-01-02 18:00", "2024-01-02 19:00"], [20240102], "aligned"),
        (["2024-01-02 18:00", "2024-01-02 19:00"], [20240102, None], "null"),
        (["2024-01-02 18:00", "2024-01-02 18:00"], [20240102, 20240103], "conflicting"),
    ],
)
def test_aggregation_rejects_invalid_session_labels(
    dates: list[str], labels: list[object], message: str
) -> None:
    result = _session_result(dates, labels, [100.0, 101.0])

    with pytest.raises(ValueError, match=message):
        aggregate_results_to_daily(result)


def test_aggregation_rejects_ambiguous_multi_calendar_portfolio() -> None:
    result = _session_result(
        ["2024-01-02 18:00", "2024-01-03 18:00"],
        [20240102, 20240103],
        [100.0, 101.0],
    )
    result["symbol_session_policies"] = {
        "ES": {"timezone": "America/Chicago", "boundary_time": "17:00"},
        "BTCUSD": {"timezone": "UTC", "boundary_time": "00:00"},
    }
    result.pop("portfolio_session_policy", None)

    with pytest.raises(ValueError, match="portfolio session policy"):
        aggregate_results_to_daily(result)


def test_aggregation_rejects_naive_dates_for_timezone_bound_sessions() -> None:
    result = _session_result(
        ["2024-01-02 18:00", "2024-01-03 18:00"],
        [20240102, 20240103],
        [100.0, 101.0],
    )
    result["bar_dates"] = pd.to_datetime(
        ["2024-01-02 18:00", "2024-01-03 18:00"]
    )

    with pytest.raises(ValueError, match="timezone-naive"):
        aggregate_results_to_daily(result)


def test_aggregation_rejects_wrong_timezone_for_session_policy() -> None:
    result = _session_result(
        ["2024-01-02 18:00", "2024-01-03 18:00"],
        [20240102, 20240103],
        [100.0, 101.0],
    )
    result["session_policy"] = {
        "kind": "economic_session",
        "timezone": "America/Chicago",
        "boundary_time": "18:00",
    }

    with pytest.raises(ValueError, match="timezone does not match"):
        aggregate_results_to_daily(result)


def test_aggregation_rejects_noncontiguous_session_labels() -> None:
    result = _session_result(
        ["2024-01-02 18:00", "2024-01-03 18:00", "2024-01-04 18:00"],
        [20240102, 20240103, 20240102],
        [100.0, 101.0, 102.0],
    )

    with pytest.raises(ValueError, match="contiguous sessions"):
        aggregate_results_to_daily(result)


def test_legacy_intraday_artifact_without_session_contract_rejects() -> None:
    result = {
        "equity_curve": [100.0, 101.0, 102.0],
        "bar_dates": pd.to_datetime(
            ["2024-01-02 23:00", "2024-01-03 01:00", "2024-01-03 23:00"],
            utc=True,
        ),
        "is_intraday": True,
        "market": "futures",
    }

    with pytest.raises(ValueError, match="missing session_labels"):
        aggregate_results_to_daily(result)


def test_explicit_calendar_day_policy_allows_legacy_fallback() -> None:
    result = {
        "equity_curve": [100.0, 101.0, 102.0],
        "bar_dates": pd.to_datetime(
            ["2024-01-02 12:00", "2024-01-02 23:00", "2024-01-03 23:00"],
            utc=True,
        ),
        "is_intraday": True,
        "session_policy": {
            "kind": "calendar_day",
            "timezone": "UTC",
            "boundary_time": "00:00",
        },
    }

    aggregated = aggregate_results_to_daily(result)

    assert aggregated["equity_curve"] == [101.0, 102.0]
