from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.run import run_backtest


def test_costed_shared_cash_round_trip_reconciles_equity_cash_and_trade_pnl() -> None:
    d, n = 2, 1
    price = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    exit_ = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_[1, 0] = True
    mats = {
        "O": price.copy(),
        "H": price.copy(),
        "L": price.copy(),
        "C": price.copy(),
        "V": np.full((d, n), 1000.0),
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": entry,
        "exit": exit_,
    }

    class _S:
        name = "costed"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "exit"

    initial = 100.0
    portfolio = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=initial,
    )
    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={
            # R3: money-path identity preserves its original same-close round trip.
            "exit_time": "this_close",
            "fee_bps": 100.0,
            "slippage_bps": 0.0,
            "rt_fillprice_pre_fee": True,
        },
    )

    final_equity = float(state.equity_curves[-1, 0])
    trade_pnl = sum(float(trade["pnl"]) for trade in state.trades[0])
    active_marks = float(np.nansum(np.where(state.active, state.shares, 0.0) * price[-1]))
    assert final_equity == pytest.approx(99.8)
    assert float(state.cash[0]) + active_marks == pytest.approx(final_equity)
    assert initial + trade_pnl == pytest.approx(final_equity)


def test_credit_interest_options_select_calendar_balance_model() -> None:
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    df = (
        pd.DataFrame(
            [(date, "AAA", 10.0, 10.0, 10.0, 10.0, 1000.0) for date in dates],
            columns=["date", "symbol", "O", "H", "L", "C", "V"],
        )
        .set_index(["date", "symbol"])
        .sort_index()
    )
    strategy = AdvancedStrategy(
        name="idle",
        side="long",
        entry_setup="False",
        exit_rule="False",
        max_positions=1,
        qty_type="shares",
        quantity=1.0,
    )
    baseline = run_backtest([strategy], df, initial_capital=1000.0)
    baseline_result = baseline[0] if isinstance(baseline, list) else baseline

    credited = run_backtest(
        [strategy],
        df,
        initial_capital=1000.0,
        options={
            "AccountType": "Margin",
            "CashIntPct": 5.0,
            "ShortPrcdsIntPct": 3.0,
        },
    )
    credited_result = credited[0] if isinstance(credited, list) else credited

    assert credited_result["final_equity"] > baseline_result["final_equity"]
    assert credited_result["final_equity"] == pytest.approx(1000 * (1 + .05 / 365.25)**3)
