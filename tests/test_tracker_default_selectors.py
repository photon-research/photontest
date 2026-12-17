"""Tracker participation controls for Photon standard selectors."""

from dataclasses import replace

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.run import run_backtest
from tests.test_scheduled_market_execution import _end_labeled_hourly_frame


def _run(strategies, selector_mode):
    rows = run_backtest(
        strategies,
        _end_labeled_hourly_frame(),
        initial_capital=100000.0,
        options={
            "timeframe": "1h",
            "selector_mode": selector_mode,
            "liquidate_on_end": True,
            "time_index_guard": "off",
            "fee_bps": 0.0,
            "slippage_bps": 0.0,
        },
    )
    result_rows = rows if isinstance(rows, list) else [rows]
    return {row["strategy_name"]: row for row in result_rows}


def _trade_economics(trades):
    keys = ("entry_date", "exit_date", "entry_price", "exit_price", "shares", "pnl")
    return [{key: trade[key] for key in keys} for trade in trades]


@pytest.mark.parametrize("selector_mode", ["sequential", "turns", "global"])
@pytest.mark.parametrize("tracker_first", [False, True])
@pytest.mark.parametrize("tracker_side", ["long", "short"])
def test_standard_selector_admits_independent_same_symbol_trackers(
    selector_mode, tracker_first, tracker_side
):
    real = AdvancedStrategy(
        name="Real",
        side="long",
        entry_setup="C > 0",
        entry_time="next_open",
        exit_rule="BarsHeld >= 1",
        qty_type="shares",
        quantity=1.0,
    )
    tracker = AdvancedStrategy(
        name="Shadow",
        side=tracker_side,
        entry_setup="C > 0",
        entry_time="next_open",
        exit_rule="BarsHeld >= 1",
        qty_type="shares",
        quantity=1.0,
        is_tracker=True,
    )
    trackers = [tracker, replace(tracker, name="ShadowExtra")]
    strategies = trackers + [real] if tracker_first else [real] + trackers

    baseline = _run([real], selector_mode)
    together = _run(strategies, selector_mode)

    assert _trade_economics(together["Real"]["trades"]) == _trade_economics(
        baseline["Real"]["trades"]
    )
    np.testing.assert_array_equal(
        together["PORTFOLIO"]["equity_curve"],
        baseline["Real"]["portfolio_equity_curve"],
    )
    assert together["Shadow"]["trades"]
    assert together["ShadowExtra"]["trades"]


@pytest.mark.parametrize("include_real", [False, True])
def test_nonshared_external_cash_flows_only_to_account_strategies(include_real):
    prices = np.full((2, 1), 100.0)
    matrices = {key: prices.copy() for key in ("O", "H", "L", "C")}
    matrices["is_in_universe"] = np.ones_like(prices, dtype=bool)
    matrices["cash_in_out"] = np.array([100.0, 0.0])
    matrices["fees_in_out"] = np.array([20.0, 0.0])
    tracker = AdvancedStrategy(
        name="Shadow",
        side="long",
        entry_setup="False",
        exit_rule="False",
        qty_type="shares",
        quantity=1.0,
        is_tracker=True,
    )
    strategies = [tracker]
    if include_real:
        strategies.insert(0, replace(tracker, name="Real", is_tracker=False))

    state = run_simulation(
        compile_portfolio(
            strategies,
            matrices,
            options={"use_prev_bar_for_entries": False},
            initial_capital=1000.0,
        ),
        options={"shared_cash": False},
    )

    assert state.cash_strat is not None
    assert state.cash[0] == pytest.approx(1080.0)
    assert state.cash_strat[-1] == pytest.approx(1000.0)
    if include_real:
        assert state.cash_strat[0] == pytest.approx(1080.0)
