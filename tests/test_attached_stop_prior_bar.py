"""Native crypto book attached daily stops keep prior history and fresh position state.

The saved F2 native comparison (2026-10-06, FINDINGS.md section 3 and
exit_level_probe.csv) shows both missed entry-day stops (LTC) and spurious ones
(LINK). This four-bar reproduction shortens the owner's Highest/ATR lookbacks
to two bars, avoiding external data while retaining the disputed history shift.
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _run_case(case: str, bar_core: str, timing: str, *, clocked: bool = False):
    if case == "missed_stop":
        # At entry: prior-history stop = 100 - .1*10 = 99, touched by H=105.
        # Current-history stop = 120 - .1*17.5 = 118.25, never touched.
        opens = [100.0, 100.0, 100.0, 90.0]
        highs = [100.0, 100.0, 120.0, 105.0]
        lows = [100.0, 100.0, 100.0, 80.0]
        highest = [np.nan, 100.0, 120.0, 120.0]
        atr = [np.nan, 0.0, 10.0, 17.5]
    else:
        # Prior history = 180 - .1*27.5; the new FillPrice=100 caps it at 150.
        # Current history = 110 - .1*26.25 = 107.375, touched by H=115.
        opens = [100.0] * 4
        highs = [180.0, 110.0, 100.0, 115.0]
        lows = [100.0, 100.0, 90.0, 90.0]
        highest = [np.nan, 180.0, 110.0, 115.0]
        atr = [np.nan, 45.0, 27.5, 26.25]
    mats = {
        "O": np.asarray(opens).reshape(-1, 1),
        "H": np.asarray(highs).reshape(-1, 1),
        "L": np.asarray(lows).reshape(-1, 1),
        "C": np.asarray(opens).reshape(-1, 1),
        # Low-level compilation expects prepared indicators. These are the
        # two-bar rolling high and Wilder ATR seeded by the first two TRs.
        "highest_H_2": np.asarray(highest).reshape(-1, 1),
        "atr_2": np.asarray(atr).reshape(-1, 1),
        "is_in_universe": np.ones((4, 1), dtype=bool),
        # Setup on bar 2 creates a market entry at bar 3's open.
        "entry": np.asarray([[False], [False], [True], [False]]),
    }

    class _Short:
        name = "crypto_attached_daily_stop"
        side = "short"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = None
        exit_limit = None
        # A wrong BarsHeld context disables this stop; FillPrice must belong to
        # the new position even though the market history belongs to bar 2.
        exit_stop = (
            "if(BarsHeld == 0, "
            "min(Highest(H, 2)[1] - 0.1 * ATR(2), 1.5 * FillPrice), 999)"
        )

    portfolio = compile_portfolio(
        [_Short()], mats, options={"use_prev_bar_for_entries": True},
        initial_capital=1000.0,
    )
    if clocked:
        # Isolate the attached EXEC_SRC route: the entry's current row is
        # available for its position state, but not prior-bar exit history.
        portfolio.strategies[0].execution_source_rows = np.arange(4, dtype=np.int32)
        portfolio.strategies[0].owner_period_index = np.arange(4, dtype=np.int32)
    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={
            "bar_core": bar_core,
            "exit_order_expr_timing": timing,
            "rt_same_bar_entry_exit_policy": "realtest_bar_path",
            "liquidate_on_end": False,
        },
    )
    # Do not mistake an automatic fallback for coverage of the compiled core.
    if bar_core == "auto":
        assert state.core_path == "core", state.core_path
    return state


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("case", ["missed_stop", "spurious_stop"])
@pytest.mark.parametrize("clocked", [False, True])
def test_attached_daily_stop_reads_prior_history_with_new_position_state(
    case: str, bar_core: str, clocked: bool,
) -> None:
    state = _run_case(case, bar_core, "prior_bar", clocked=clocked)
    if case == "missed_stop":
        assert len(state.trades[0]) == 1, "prior-history stop 99 must close on entry day"
        trade = state.trades[0][0]
        assert trade["entry_date"] == trade["exit_date"] == 3
        assert trade["entry_kind"] == "market"
        assert trade["raw_entry_price"] == 90.0
        assert trade["exit_kind"] == "stop"
        assert trade["raw_exit_price"] == pytest.approx(99.0)
        assert not state.active[0, 0]
    else:
        assert state.trades[0] == [], "prior-history stop capped at 150 is not touched"
        assert state.active[0, 0]
        assert state.fill_price[0, 0] == 100.0
        assert state.entry_bar_idx[0, 0] == 3


@pytest.mark.parametrize("case", ["missed_stop", "spurious_stop"])
def test_current_bar_control_is_a_refused_look_ahead_option(case: str) -> None:
    # current_bar levels read the entry bar's own close (it missed or invented a stop); refused since Wave Q4.
    with pytest.raises(ValueError, match="exit_order_expr_timing='current_bar'"):
        _run_case(case, "off", "current_bar")


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("leg", ["stop", "limit"])
@pytest.mark.parametrize("clocked", [False, True])
def test_attached_prior_bar_level_has_no_history_on_bar_zero(bar_core, leg, clocked):
    class _FirstBar:
        name = "first_bar"
        side = "short" if leg == "stop" else "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "True"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = None
        exit_stop = "FillPrice + 1 + C - C" if leg == "stop" else None
        exit_limit = "FillPrice + 1 + C - C" if leg == "limit" else None

    mats = {k: np.array([[v]]) for k, v in {"O": 100., "H": 105., "L": 99., "C": 100.}.items()}
    mats["is_in_universe"] = np.ones((1, 1), dtype=bool)
    portfolio = compile_portfolio([_FirstBar()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000.)
    if clocked:
        portfolio.strategies[0].execution_source_rows = np.array([0], dtype=np.int32)
        portfolio.strategies[0].owner_period_index = np.array([0], dtype=np.int32)
    state = run_simulation(portfolio, selector_mode="sequential", options={
        "bar_core": bar_core, "use_prev_bar_for_entries": False,
        "exit_order_expr_timing": "prior_bar", "liquidate_on_end": False,
    })
    if bar_core == "auto":
        assert state.core_path == "core", state.core_path
    assert state.active[0, 0]
    assert state.entry_bar_idx[0, 0] == 0
    assert state.trades[0] == []
