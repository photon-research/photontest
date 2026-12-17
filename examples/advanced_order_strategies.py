"""Deterministic entry-limit, entry-stop and protective-exit mechanics.

Rules: observe the synthetic close of 100; submit for the next bar; buy 10
shares (or sell short); use a five-point target/stop; otherwise exit after
three held bars. The fixture deliberately crosses each order level.
Features: EntryLimit, EntryStop, ExitLimit, ExitStop, combined and short orders.
Synthetic teaching data, 1 bp/side slippage; no market-performance claim.
Adapt the signals and data after inspecting the checked fill prices/reasons.
"""
from __future__ import annotations

import pandas as pd

from photontest import AdvancedStrategy, run_backtest_advanced_fast


def _strategy(name, *, side="long", **orders):
    return AdvancedStrategy(
        name=name, side=side, entry_setup="C == 100", exit_rule="bars_held >= 3",
        qty_type="shares", quantity=10, slippage="0.0001 * fill_price",
        **orders,
    )


def create_limit_entry_strategy():
    return _strategy("limit_entry", entry_limit="C - 1")


def create_breakout_stop_strategy():
    return _strategy("breakout_stop", entry_stop="C + 1")


def create_profit_target_strategy():
    return _strategy("profit_target", exit_limit="fill_price + 5")


def create_stop_loss_strategy():
    return _strategy("stop_loss", exit_stop="fill_price - 5")


def create_complete_order_strategy():
    return _strategy("complete_orders", entry_limit="C - 1",
                     exit_limit="fill_price + 5", exit_stop="fill_price - 5")


def create_short_with_orders():
    return _strategy("short_orders", side="short", entry_limit="C + 1",
                     exit_limit="fill_price - 5", exit_stop="fill_price + 5")


def build_demo_data(*, falling=False):
    """One close decision followed by unambiguous next-bar entry and exit ranges."""
    rows = [(100, 101, 99, 100), (100, 102, 98, 101),
            (101, 102, 90, 95) if falling else (101, 110, 100, 108),
            (105, 106, 104, 105), (104, 105, 103, 104)]
    index = pd.MultiIndex.from_product(
        [pd.bdate_range("2024-01-02", periods=len(rows)), ["DEMO"]],
        names=["date", "symbol"],
    )
    data = pd.DataFrame(rows, columns=["O", "H", "L", "C"], index=index)
    data["V"] = 1_000_000
    return data


def run_advanced_order_test(strategy, *, falling=False):
    """Fail unless the intended entry and protective exit actually fill."""
    result = run_backtest_advanced_fast(
        strategy, build_demo_data(falling=falling), initial_capital=100_000,
        options={"instrument_metadata_by_symbol": {
            "DEMO": {"price_currency": "USD", "point_value": 1}}},
    )
    trades = result["trades"]
    assert len(trades) == 1, f"{strategy.name}: expected one completed trade, got {len(trades)}"
    trade = trades[0]
    raw_entry = 99 if strategy.entry_limit and strategy.side != "short" else 101 if strategy.entry_limit or strategy.entry_stop else 100
    entry = raw_entry * (0.9999 if strategy.side == "short" else 1.0001)
    assert abs(trade["entry_price"] - entry) < 1e-6, trade
    assert trade["entry_date"] == 1, trade
    entry_kind = "limit" if strategy.entry_limit else "stop" if strategy.entry_stop else "market"
    assert trade["entry_kind"] == entry_kind, trade
    if strategy.exit_limit or strategy.exit_stop:
        reason = "stop" if falling and strategy.side != "short" else "limit"
        assert trade["exit_kind"] == reason, trade
        assert trade["exit_date"] == 2, trade
        direction = -1 if reason == "stop" or strategy.side == "short" else 1
        assert abs(trade["raw_exit_price"] - (entry + direction * 5)) < 1e-6, trade
    else:
        assert trade["exit_kind"] == "market", trade
        assert trade["exit_date"] == 4, trade
        assert trade["raw_exit_price"] == 104, trade
    print(f"{strategy.name}: checked next-bar entry {trade['entry_price']:.4f}, "
          f"exit {trade['exit_price']:.4f} ({trade['exit_kind']})")
    return result


def main():
    print("Synthetic order mechanics (1 bp/side); assertions check fills.")
    for factory, falling in [
        (create_limit_entry_strategy, False), (create_breakout_stop_strategy, False),
        (create_profit_target_strategy, False), (create_stop_loss_strategy, True),
        (create_complete_order_strategy, False), (create_complete_order_strategy, True),
        (create_short_with_orders, True),
    ]:
        run_advanced_order_test(factory(), falling=falling)


if __name__ == "__main__":
    main()
