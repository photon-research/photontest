from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _strategy(**overrides):
    values = {
        "name": "trigger_boundary",
        "side": "long",
        "max_positions": 1,
        "qty_type": "shares",
        "quantity": 1.0,
        "entry_setup": "entry",
        "setup_score": "1",
        "entry_limit": None,
        "entry_stop": None,
        "exit_rule": "0",
        "exit_limit": None,
        "exit_stop": None,
    }
    values.update(overrides)
    return type("_S", (), values)()


@pytest.mark.parametrize("explicit_tick_metadata", [False, True])
def test_working_entry_limit_fills_at_its_tick_and_not_between_ticks(
    explicit_tick_metadata: bool,
) -> None:
    raw_limit = 0.0031326276002801023
    d, n = 3, 1
    mats = {
        "O": np.full((d, n), 0.0032, dtype=np.float32),
        "H": np.full((d, n), 0.0033, dtype=np.float32),
        "L": np.asarray([[0.0032], [0.003133], [0.0032]], dtype=np.float32),
        "C": np.full((d, n), 0.0032, dtype=np.float32),
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": np.asarray([[True], [False], [False]]),
        "limit_px": np.full((d, n), raw_limit, dtype=np.float64),
    }
    options = {
        "working_orders_mode": "creation_time",
        "entry_order_days": 3,
        "liquidate_on_end": True,
    }
    if explicit_tick_metadata:
        mats["binance_tick_size"] = np.full(
            (d, n), float(np.float32(0.000001)), dtype=np.float32
        )
        options["rt_price_round_field"] = "binance_tick_size"

    portfolio = compile_portfolio(
        [_strategy(entry_limit="limit_px")],
        mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=100.0,
    )
    state = run_simulation(portfolio, selector_mode="sequential", options=options)

    if explicit_tick_metadata:
        assert state.trades[0][0]["entry_date"] == 1
        assert state.trades[0][0]["entry_kind"] == "limit"
    else:
        assert state.trades[0] == []


@pytest.mark.parametrize("level,exit_date,exit_kind", [("3.34", 1, "limit"), ("3.3401", 2, "eod")])
def test_an_intraday_exit_fills_at_an_exact_touch_only(level, exit_date, exit_kind) -> None:
    d, n = 3, 1
    close = np.full((d, n), 3.3, dtype=np.float32)
    mats = {
        "O": close.copy(),
        "H": np.asarray([[3.3], [3.34], [3.3]], dtype=np.float32),
        "L": np.full((d, n), 3.2, dtype=np.float32),
        "C": close,
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": np.asarray([[True], [False], [False]]),
    }
    portfolio = compile_portfolio(
        [_strategy(exit_limit=level)],
        mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=100.0,
    )
    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={"liquidate_on_end": True, "exit_limit_time": "intraday"},
    )
    assert state.trades[0][0]["exit_date"] == exit_date
    assert state.trades[0][0]["exit_kind"] == exit_kind


@pytest.mark.parametrize("exit_limit_time", ["this_close", "next_open"])
@pytest.mark.parametrize("level_expr, expected_kind", [
    # Touching the limit EXACTLY fills (RT limit semantics; the Bug 41 fix made the
    # touch check use the ORDER side - a long's SELL limit qualifies at close >= level).
    ("0.15150000154972076", "limit"),
    # A level ABOVE the decision close (by several float32 ulps, so the level
    # cannot collapse onto the close in float32 evaluation) must NOT count as a
    # touch. This is the boundary-discipline pin, re-anchored to the corrected
    # sell-side convention (the old version pinned the buy-side comparison that
    # Bug 41 removed).
    ("0.151501", "eod"),
])
def test_scheduled_exit_boundaries_remain_strict(
    exit_limit_time: str, level_expr: str, expected_kind: str
) -> None:
    d, n = 3, 1
    boundary = float(np.float32(0.1515))
    # The market stays BELOW the sell-limit level except on the boundary bar, whose
    # close approaches the level exactly. (The pre-Bug-41 version kept the market
    # ABOVE the level, which only avoided instant marketability because the touch
    # check then used the buy-side comparison.)
    mats = {
        "O": np.full((d, n), 0.10, dtype=np.float32),
        "H": np.full((d, n), 0.11, dtype=np.float32),
        "L": np.full((d, n), 0.09, dtype=np.float32),
        "C": np.asarray([[0.10], [boundary], [0.10]], dtype=np.float32),
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": np.asarray([[True], [False], [False]]),
    }
    portfolio = compile_portfolio(
        [_strategy(exit_limit=level_expr)],
        mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=100.0,
    )
    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={"liquidate_on_end": True, "exit_limit_time": exit_limit_time},
    )
    assert state.trades[0][0]["exit_kind"] == expected_kind
