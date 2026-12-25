"""Review batch P1-13: app-services statistics match the engine and RealTest files import."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.app_services.domain.models import ResultModel
from photontest.app_services.services.analytics import (
    calculate_monthly_returns,
    calculate_trade_statistics,
)
from photontest.app_services.services.monte_carlo import (
    calculate_sensitivity_analysis,
    run_trade_shuffle_monte_carlo,
)
from photontest.app_services.services.regime_analysis import run_regime_analysis
from photontest.app_services.services.trade_import import (
    build_equity_curve,
    calculate_metrics,
    load_trade_csv,
)


def _result(dates, equity, trades=()) -> ResultModel:
    equity = [float(v) for v in equity]
    peak = np.maximum.accumulate(equity)
    return ResultModel(
        run_id="r", portfolio_metrics={}, strategy_metrics=[],
        equity_curves={"Combined": equity}, equity_dates=[str(d) for d in dates],
        drawdowns={"Combined": list((np.asarray(equity) - peak) / peak)}, trades=list(trades),
    )


def test_weekly_exit_tradelist_sharpe_matches_business_day_grid() -> None:
    # APP-01: equity points only on exit dates must not be annualised as daily steps.
    exits = pd.date_range("2024-01-05", periods=30, freq="W-FRI")
    pnls = [500.0 if i % 3 else -300.0 for i in range(len(exits))]
    trades = [{"exit_date": d.strftime("%Y-%m-%d"), "pnl": p} for d, p in zip(exits, pnls)]
    dates, equity, _ = build_equity_curve(trades, 100000.0)
    sharpe = calculate_metrics(trades, equity, 100000.0)["Sharpe Ratio"]

    grid = pd.Series(equity, index=pd.to_datetime(dates))
    daily = grid.reindex(grid.index.union(pd.bdate_range(grid.index[0], grid.index[-1]))).ffill()
    daily = daily[daily.index.day_of_week < 5]
    returns = daily.pct_change().dropna().to_numpy()
    expected = returns.mean() / returns.std() * np.sqrt(252)
    exit_only = 100000.0 + np.r_[0.0, np.cumsum(pnls)]
    naive = np.diff(exit_only) / exit_only[:-1]
    assert sharpe == pytest.approx(expected)
    assert sharpe < naive.mean() / naive.std() * np.sqrt(252) / 2


REALTEST_CSV = (
    "Trade,Strategy,Symbol,Side,DateIn,TimeIn,QtyIn,PriceIn,DateOut,TimeOut,QtyOut,PriceOut,Reason,"
    "Bars,PctGain,Profit,PctMFE,PctMAE,Fraction,Size,Dividends\n"
    "1,Fader,AAAUSDT,Short,5/6/23,open,1000.5,4.0,5/8/23,intraday,1000.5,2.0,exit limit,2,50.00%,"
    "$2001.00,50.00%,-3.27%,2.00%,$4002,$0.00\n"
    "2,Fader,BBBUSDT,Short,2/23/22,open,200,5.5,2/25/22,open,200,6.0,exit rule,2,-9.09%,"
    "($100.00),11.12%,-30.61%,2.00%,$1100,$0.00\n"
    "3,Fader,CCCUSDT,Skip Short,11/23/23,open,163045649.17,0.0045,,,,,max positions,0,,$0.00,"
    "0.00%,-0.00%,0.00%,$0.00,$0.00\n"
)


def test_realtest_tradelist_imports_prices_and_shares(tmp_path) -> None:
    # APP-03 / APP-18: RealTest's own header (Size is a dollar string, prices are PriceIn/PriceOut).
    path = tmp_path / "trades.csv"
    path.write_text(REALTEST_CSV)
    imported = load_trade_csv(str(path))
    assert imported.format_detected == "realtest"
    trades = {t["symbol"]: t for t in imported.trades}
    assert set(trades) == {"AAAUSDT", "BBBUSDT"}  # the skipped setup has no exit
    assert trades["AAAUSDT"]["entry_price"] == 4.0
    assert trades["AAAUSDT"]["exit_price"] == 2.0
    assert trades["AAAUSDT"]["shares"] == 1000.5
    assert trades["AAAUSDT"]["pnl"] == 2001.0
    assert trades["BBBUSDT"]["pnl"] == -100.0
    assert trades["BBBUSDT"]["bars_held"] == 2


def _tracker_book() -> ResultModel:
    trades = [
        {"strategy": "real", "exit_date": "2024-01-03", "pnl": 600.0, "account_participating": True},
        {"strategy": "real", "exit_date": "2024-01-04", "pnl": 400.0, "account_participating": True},
        {"strategy": "trk", "exit_date": "2024-01-04", "pnl": 50000.0, "is_tracker": True,
         "account_participating": False},
    ]
    return _result(["2024-01-02", "2024-01-03", "2024-01-04"], [100000, 100600, 101000], trades)


def test_tracker_trades_excluded_from_monte_carlo() -> None:
    # APP-04: a tracker's trades are not account PnL.
    result = _tracker_book()
    mc = run_trade_shuffle_monte_carlo(result, n_simulations=20, initial_capital=100000.0, seed=1)
    assert mc.original_final == pytest.approx(101000.0)
    sensitivity = calculate_sensitivity_analysis(result, initial_capital=100000.0)
    assert sensitivity.original_pnl == pytest.approx(1000.0)
    stats = calculate_trade_statistics(result.trades)
    assert stats["total_trades"] == 2


def test_intraday_monthly_returns_present() -> None:
    # APP-06: ISO timestamps group into days; returns compound per day.
    stamps = pd.DatetimeIndex([day + pd.Timedelta(hours=h)
                               for day in pd.bdate_range("2024-01-02", periods=21) for h in range(10, 17)])
    equity = 100000.0 * np.cumprod(np.r_[1.0, np.full(len(stamps) - 1, 1.0001)])
    result = _result([s.isoformat() for s in stamps], equity)
    monthly = calculate_monthly_returns(result)
    assert monthly["2024"]["Jan"] == pytest.approx(equity[-1] / equity[0] - 1)
    assert set(monthly["2024"]) == {"Jan"}


def test_on_pure_chance_no_regime_earns_anything() -> None:
    """The account is the market itself, without any drift. A label that saw the day's own move would find losses in every bear day."""
    from photontest.app_services.services.regime_analysis import analyze_regime_performance, detect_volatility_regimes

    dates, earned = pd.bdate_range("2020-01-01", periods=500), {}
    for seed in range(150):
        moves = 0.01 * (1 - np.random.default_rng(seed).exponential(size=500))  # rare large falls, so a stormy day is a bad one
        prices, result = 100 * np.cumprod(1 + moves), _result(dates, 1e6 + 1e5 * np.cumsum(moves))
        stormy = analyze_regime_performance(result, detect_volatility_regimes(result.equity_dates, list(prices)))
        for row in [*run_regime_analysis(result, benchmark_prices=list(prices)).performance, *stormy]:
            earned.setdefault(row.regime.value, []).append(row.pnl)
    assert set(earned) == {"bull", "bear", "sideways", "high_vol", "low_vol"}
    for regime, values in earned.items():
        assert abs(np.mean(values)) < 3 * np.std(values, ddof=1) / len(values) ** 0.5, regime


def test_regime_without_benchmark_unavailable() -> None:
    # APP-05: the strategy's own equity cannot label market regimes.
    dates = pd.bdate_range("2024-01-01", periods=120).strftime("%Y-%m-%d")
    result = _result(dates, 100000.0 + np.arange(120) * 10.0)
    with pytest.raises(ValueError, match="benchmark"):
        run_regime_analysis(result)
    assert run_regime_analysis(result, benchmark_prices=list(100.0 + np.arange(120))).periods


def test_rts_result_without_capital_refuses() -> None:
    # APP-16: no silent 100,000 starting capital.
    from photontest.app_services.worker.worker_main import _rts_result_model

    raw = [{"strategy_name": "PORTFOLIO", "bar_dates": ["2024-01-02"], "equity_curve": [1.0]}]
    with pytest.raises(ValueError, match="capital"):
        _rts_result_model("r", "/tmp/x.rts", raw)
