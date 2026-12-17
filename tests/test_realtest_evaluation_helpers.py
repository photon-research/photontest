import numpy as np
import pandas as pd
from pathlib import Path

from photontest.realtest_evaluation import (
    _results_from_equity,
    compute_realtest_stats_from_equity_df,
    compute_photontest_stats_from_results,
    build_equity_from_trades,
    compute_stats_from_trades,
    compute_realtest_portfolio_stats_from_tradelist,
    compute_photontest_portfolio_stats_from_tradelist,
    compute_equity_stats_with_exposure,
    derive_trading_period_from_trades,
)


def test_results_from_equity_basic():
    series = pd.Series([100.0, 110.0, 121.0])
    res = _results_from_equity(series, name="TEST")
    assert res["strategy_name"] == "TEST"
    assert res["initial_capital"] == 100.0
    assert res["final_equity"] == 121.0
    assert isinstance(res["equity_curve"], list)
    assert res["equity_curve"][0] == 100.0


def test_compute_realtest_stats_from_equity_df_roundtrip():
    # Simple synthetic equity paths for two systems and Combined
    idx = pd.date_range("2020-01-01", periods=4, freq="D")
    df = pd.DataFrame(
        {
            "SystemA": [1.0, 1.1, 1.2, 1.3],
            "SystemB": [1.0, 0.9, 0.95, 1.05],
            "Combined": [1.0, 1.0, 1.05, 1.15],
        },
        index=idx,
    )
    stats = compute_realtest_stats_from_equity_df(df, periods_per_year=365)
    # We should get one row per column
    assert set(stats.index) == {"SystemA", "SystemB", "Combined"}
    # ROR should be finite and positive for SystemA
    assert float(stats.loc["SystemA", "ROR"]) > 0.0


def test_compute_photontest_stats_from_results_uses_rtstats_when_available():
    # Two equity curves: raw and rtstats; we expect rtstats to be used.
    raw_eq = [100.0, 105.0, 110.0]
    rt_eq = [100.0, 120.0, 140.0]
    res = {
        "strategy_name": "TEST",
        "equity_curve": raw_eq,
        "equity_curve_rtstats": rt_eq,
        "initial_capital": 100.0,
        "final_equity": 110.0,
        "trades": [],
    }
    stats_df = compute_photontest_stats_from_results([res], periods_per_year=365)
    # Because rtstats curve grows faster, ROR should reflect that
    ror = float(stats_df.loc["TEST", "ROR"])
    assert ror > 0.3  # rough lower bound for this synthetic curve


def test_build_equity_from_trades_and_stats():
    # Synthetic trades: realise +10, -5, +15 on successive dates
    dates = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-05"])
    trades = pd.DataFrame(
        {
            "entry_date": dates,
            "exit_date": dates,
            "pnl": [10.0, -5.0, 15.0],
        }
    )
    initial_capital = 100.0
    equity = build_equity_from_trades(trades, initial_capital=initial_capital)
    # Equity should start at initial capital and then step by cumulative pnl
    assert list(equity.values) == [100.0, 110.0, 105.0, 120.0]

    stats = compute_stats_from_trades(
        trades,
        initial_capital=initial_capital,
        periods_per_year=365,
        name="TEST",
    )
    # Net profit must equal total pnl
    assert abs(stats["NetProfit"] - 20.0) < 1e-9


def test_compute_portfolio_stats_from_tradelists_roundtrip(tmp_path):
    # Build a tiny RealTest-like tradelist CSV
    df_rt = pd.DataFrame(
        {
            "Strategy": ["S1", "S2"],
            "Symbol": ["AAA", "BBB"],
            "Side": ["Long", "Short"],
            "DateIn": ["2020-01-01", "2020-01-02"],
            "TimeIn": ["open", "open"],
            "QtyIn": [1, 1],
            "PriceIn": [100.0, 100.0],
            "DateOut": ["2020-01-03", "2020-01-04"],
            "TimeOut": ["open", "open"],
            "QtyOut": [1, 1],
            "PriceOut": [110.0, 90.0],
            "Reason": ["exit", "exit"],
            "Bars": [2, 2],
            "PctGain": ["10%", "-10%"],
            "Profit": [10.0, -10.0],
            "PctMFE": [0.0, 0.0],
            "PctMAE": [0.0, 0.0],
            "Fraction": [1.0, 1.0],
            "Size": [100.0, 100.0],
            "Dividends": [0.0, 0.0],
        }
    )
    path = tmp_path / "rt_trades.csv"
    df_rt.to_csv(path, index=False)

    stats_rt = compute_realtest_portfolio_stats_from_tradelist(
        path,
        initial_capital=100.0,
        periods_per_year=252,
    )
    # Net profit should be sum of Profit
    assert abs(stats_rt["NetProfit"] - 0.0) < 1e-9

    # Now create equivalent PT-style results and ensure we get the same
    # NetProfit via the PT helper.
    pt_results = [
        {
            "strategy_name": "S1",
            "trades": [
                {
                    "symbol": "AAA",
                    "side": "long",
                    "entry_date": 0,
                    "exit_date": 1,
                    "pnl": 10.0,
                }
            ],
        },
        {
            "strategy_name": "S2",
            "trades": [
                {
                    "symbol": "BBB",
                    "side": "short",
                    "entry_date": 1,
                    "exit_date": 2,
                    "pnl": -10.0,
                }
            ],
        },
    ]
    stats_pt = compute_photontest_portfolio_stats_from_tradelist(
        pt_results,
        initial_capital=100.0,
        periods_per_year=252,
    )
    assert abs(stats_pt["NetProfit"] - stats_rt["NetProfit"]) < 1e-9


def test_compute_equity_stats_with_exposure_effective_ppy():
    # Simple equity that grows 2x over 4 periods
    import numpy as np

    eq = np.array([100.0, 110.0, 120.0, 200.0])
    # Exposure: only last 2 periods are active
    exposure = np.array([0.0, 0.0, 100.0, 100.0])

    out = compute_equity_stats_with_exposure(eq, exposure, name="TEST", base_periods_per_year=4)
    cal = out["calendar"]
    eff = out["effective"]

    # Calendar-based: years = 4/4 = 1 → ROR ≈ (200/100 - 1) = 1.0
    assert abs(cal["ROR"] - 1.0) < 1e-6
    # Effective-based: active_days = 2 → ppy_eff = 4*4/2 = 8
    # years_eff = 4/8 = 0.5. For periods<1 year, BasicMetrics uses a
    # simple annualization: total_return / years = 1 / 0.5 = 2.0.
    assert eff["ROR"] > 1.9 and eff["ROR"] < 2.1


def test_derive_trading_period_from_trades_df_and_path(tmp_path):
    df = pd.DataFrame(
        {
            "Strategy": ["S1", "S1", "S2"],
            "Symbol": ["AAA", "BBB", "CCC"],
            "Side": ["Long", "Long", "Short"],
            "DateIn": ["2020-01-02", "2020-01-05", "2020-01-10"],
            "DateOut": ["2020-01-03", "2020-01-06", "2020-01-15"],
            "Profit": [10.0, -5.0, 20.0],
        }
    )

    # From DataFrame
    start_df, end_df = derive_trading_period_from_trades(df)
    assert str(start_df.date()) == "2020-01-02"
    assert str(end_df.date()) == "2020-01-15"

    # From CSV path
    path = tmp_path / "rt_trades_period.csv"
    df.to_csv(path, index=False)
    start_path, end_path = derive_trading_period_from_trades(path)
    assert start_path == start_df
    assert end_path == end_df
