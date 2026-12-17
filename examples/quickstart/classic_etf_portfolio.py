"""Run the Classic ETF Portfolio in Python and compare it with the RTS quickstart."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from examples.strategy_library._data import clock, close_panel
from photontest import quickstart
from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest

LOOKBACKS = (21, 63, 126, 252)


def target_weights(data: pd.DataFrame) -> pd.DataFrame:
    """Return weights at eligible month-end closes on complete daily NYSE data."""
    prices = close_panel(data, quickstart.SYMBOLS)
    ranked = prices.loc[:, list(quickstart.RANKED)]
    scores = sum(ranked / ranked.shift(days) - 1 for days in LOOKBACKS) / len(LOOKBACKS)
    decisions = scores.loc[clock(prices.index)].dropna()

    weights = pd.DataFrame(np.nan, index=prices.index, columns=quickstart.SYMBOLS)
    for date, row in decisions.iterrows():
        picks = row[row > 0].nlargest(3)
        weights.loc[date] = 0.0
        weights.loc[date, picks.index] = 0.4 / 3
        weights.loc[date, "SHY"] = (3 - len(picks)) * 0.4 / 3
    return weights


def run(data: pd.DataFrame, *, leverage: float = 1.0) -> dict[str, Any]:
    """Run all six parts together on Rust. Leverage scales each part's size."""
    if not np.isfinite(leverage) or leverage <= 0:
        raise ValueError("leverage must be a positive finite number")
    weights = target_weights(data)
    prepared = data.copy()
    prepared["rotation_weight"] = (weights * leverage).stack(future_stack=True).reindex(data.index)

    closes = data["C"].unstack("symbol").reindex(weights.index)
    momentum = closes[["SPY", "TLT"]].pct_change(63)
    spy_wins = momentum["SPY"] >= momentum["TLT"]
    switch_weights = pd.DataFrame({"SPY": spy_wins, "TLT": ~spy_wins}, index=weights.index)
    switch_weights = (switch_weights * (0.10 * leverage)).where(weights["SHY"].notna(), axis=0)
    prepared["spy_or_tlt_weight"] = switch_weights.stack(future_stack=True).reindex(prepared.index)

    strategies = [
        AdvancedStrategy(
            name="Rotation", side="long", symbols=list(quickstart.SYMBOLS),
            entry_setup="rotation_weight > 0", exit_rule="EndOfMonth",
            entry_time="next_open", exit_time="next_open",
            max_positions=3, qty_type="percent", quantity_expr="rotation_weight",
        ),
        AdvancedStrategy(
            name="SpyOrTlt", side="long", symbols=["SPY", "TLT"],
            entry_setup="spy_or_tlt_weight > 0", exit_rule="EndOfMonth",
            entry_time="next_open", exit_time="next_open",
            max_positions=1, qty_type="percent", quantity_expr="spy_or_tlt_weight",
        ),
        AdvancedStrategy(
            name="BondGoldTrend", side="long", symbols=["TLT", "GLD"],
            entry_setup="C[252] > 0 and C > MA(C, 200)", exit_rule="not (C > MA(C, 200))",
            entry_time="next_open", exit_time="next_open",
            max_positions=2, qty_type="percent", quantity=0.075 * leverage,
        ),
        AdvancedStrategy(
            name="QqqDip", side="long", symbols=["QQQ"],
            entry_setup="C[252] > 0 and C < Highest(H, 10) - 3 * MA(H - L, 25)",
            exit_rule="C > H[1] or BarsHeld >= 10",
            entry_time="this_close", exit_time="this_close",
            max_positions=1, qty_type="percent", quantity=0.20 * leverage,
        ),
        AdvancedStrategy(
            name="WeakClose", side="long", symbols=["SPY", "QQQ"],
            entry_setup="C[252] > 0 and (C - L) / Max(H - L, 0.0001) < 0.2",
            exit_rule="BarsHeld >= 1", entry_time="this_close", exit_time="this_close",
            max_positions=2, qty_type="percent", quantity=0.10 * leverage,
        ),
        AdvancedStrategy(
            name="TltMonthEnd", side="long", symbols=["TLT"],
            entry_setup="C[252] > 0 and TradingDaysLeftInMonth = 5", exit_rule="EndOfMonth",
            entry_time="this_close", exit_time="this_close",
            max_positions=1, qty_type="percent", quantity=0.20 * leverage,
        ),
    ]
    for strategy in strategies:
        strategy.slippage = "0.0001 * FillPrice"
        strategy.price_round = 0.0
    options = {
        "core": "rust_only",
        "calendar": "NYSE",
        "allocator_mode": "realtest",
        "rt_selection_mode": "turns",
        "shared_cash": True,
        "use_combined_equity": True,
        "allow_multi_strategy_same_symbol": True,
        "allow_negative_free_cash": True,
        "stats_groups": {
            "Combined": {"strategies": [strategy.name for strategy in strategies], "max_same_symbol": 4},
        },
        "account_model": "usd_margin_equities",
        "account_type": "margin",
        "account_interest_model": "balances_v1",
        "margin_interest_rate_annual": 0.05,
        "instrument_metadata_by_symbol": {
            symbol: {"price_currency": "USD", "point_value": 1.0} for symbol in quickstart.SYMBOLS
        },
        "fee_model": "commission",
        "slippage_bps": 0.0,  # The strategy's slippage formula sets the full price adjustment.
        "qty_round_step": 1.0,
        "liquidate_on_end": True,
    }
    results = run_backtest(strategies, prepared, initial_capital=100_000, options=options)
    account = results[-1]
    assert account["core_path"] == "rust"
    return account


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=quickstart.data_path(), help="Path to the Parquet price file")
    parser.add_argument("--leverage", type=float, default=1.0, help="Scale every part in both versions (default: 1)")
    args = parser.parse_args()
    path = args.data.expanduser().resolve()
    if not path.is_file():
        print("Run photontest quickstart first to download the prices, or supply an existing file with --data.")
        return 1

    data = pd.read_parquet(path)
    result = run(data, leverage=args.leverage)
    python_equity = pd.Series(result["equity_curve"], index=pd.DatetimeIndex(result["bar_dates"]))
    python_gross = pd.Series(result["gross_exposure_frac"], index=python_equity.index)
    python_trade_bars = [int(trade["entry_date"]) for trade in result["trades"]]
    rts_equity, rts_trades, rts_core, _, rts_exposure = quickstart._run(path, {"Leverage": args.leverage})
    assert rts_core == "rust"
    rts_trade_bars = [int(trade["entry_date"]) for trade in rts_trades]

    dates = data.index.get_level_values("date")
    print(f"Prices: {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}. Leverage: {args.leverage:g}x.")
    print(f"{'Version':<10} {'First trade':<12} {'Annual return':>13} {'Sharpe':>8} {'Worst drop':>12}"
          f" {'Average gross':>14} {'Peak gross':>12} {'Core':>6}")
    annual_returns = []
    for name, equity, gross, trade_bars, core in (
        ("Python", python_equity, python_gross, python_trade_bars, result["core_path"]),
        ("RTS", rts_equity, rts_exposure["gross"], rts_trade_bars, rts_core),
    ):
        if not trade_bars:
            raise RuntimeError(f"{name} made no trades on these prices")
        first_trade = min(trade_bars)
        # Include the previous close so that the first day's return counts.
        start = equity.index[max(0, first_trade - 1)]
        stats = quickstart._stats(equity.loc[start:])
        annual_returns.append(stats["annual_return"])
        gross = gross.loc[start:]
        print(f"{name:<10} {equity.index[first_trade]:%Y-%m-%d}   {stats['annual_return']:>13.2%}"
              f" {stats['sharpe']:>8.2f} {stats['max_drawdown']:>12.2%}"
              f" {gross.mean():>13.2f}x {gross.max():>11.2f}x {core:>6}")
    gap = 100 * (annual_returns[0] - annual_returns[1])
    print(f"Python minus RTS annual return: {gap:+.2f} percentage points.")
    print("Python computes monthly picks in the price table. RTS computes the same picks in the script.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
