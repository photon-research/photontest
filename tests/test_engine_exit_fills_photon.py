from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def test_exit_fill_long_stop_and_limit_touched_ambiguity_stop_mode_picks_stop():
    d, n = 2, 1
    o = np.asarray([[10.0], [10.0]], dtype=np.float64)
    h = np.asarray([[10.0], [11.5]], dtype=np.float64)
    l = np.asarray([[10.0], [8.5]], dtype=np.float64)
    c = np.asarray([[10.0], [10.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = None
        exit_stop = "9.0"
        exit_limit = "11.0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    st = run_simulation(p, selector_mode="sequential", options={"ambiguity_mode": "stop"})
    tr = st.trades[0][0]
    assert tr["exit_kind"] == "stop"
    assert tr["exit_price"] == 9.0


def test_same_bar_entry_exit_limit_to_limit_default_uses_bar_path():
    # A lead-in bar gives the prior-bar exit level (exit_order_expr_timing='current_bar' is refused, Wave Q4).
    d, n = 2, 1
    o = np.asarray([[10.0], [10.0]], dtype=np.float64)
    h = np.asarray([[11.0], [11.0]], dtype=np.float64)
    l = np.asarray([[9.0], [9.0]], dtype=np.float64)
    c = np.asarray([[10.0], [10.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[1, 0] = True
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "9.5"
        entry_stop = None
        exit_rule = None
        exit_stop = None
        exit_limit = "10.5"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    st_blocked = run_simulation(
        p,
        selector_mode="sequential",
        options={
            "ambiguity_mode": "default",
            "same_bar_entry_exit": True,
        },
    )
    assert st_blocked.trades[0] == []
    assert bool(st_blocked.active[0, 0]) is True

    bullish = compile_portfolio(
        [_S()],
        {**mats, "C": np.asarray([[10.0], [10.6]], dtype=np.float64)},
        options={"use_prev_bar_for_entries": False},
        initial_capital=100.0,
    )
    st_default_path = run_simulation(
        bullish,
        selector_mode="sequential",
        options={
            "ambiguity_mode": "default",
            "same_bar_entry_exit": True,
        },
    )
    assert len(st_default_path.trades[0]) == 1
    assert st_default_path.trades[0][0]["exit_kind"] == "limit"

    st_allowed = run_simulation(
        p,
        selector_mode="sequential",
        options={
            "ambiguity_mode": "target",
            "same_bar_entry_exit": True,
        },
    )
    assert len(st_allowed.trades[0]) == 1
    tr = st_allowed.trades[0][0]
    assert tr["entry_date"] == 1
    assert tr["exit_date"] == 1
    assert tr["entry_kind"] == "limit"
    assert tr["exit_kind"] == "limit"


def test_attached_same_bar_limit_uses_the_price_paid_for_fillprice() -> None:
    """The limit at 105 fills at the open of 100: the target stands at 200, inside the bar, not at 210."""
    mats = {
        "O": np.asarray([[100.0], [100.0]]),
        "H": np.asarray([[100.0], [205.0]]),
        "L": np.asarray([[100.0], [90.0]]),
        "C": np.asarray([[100.0], [200.0]]),
        "is_in_universe": np.ones((2, 1), dtype=bool),
        "entry": np.asarray([[False], [True]]),
    }

    class _S:
        name = "attached_limit_order_price"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "105"
        entry_stop = None
        exit_rule = None
        exit_stop = None
        exit_limit = "FillPrice * 2"

    portfolio = compile_portfolio(
        [_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000
    )
    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={
            "exit_order_expr_timing": "prior_bar",
            "liquidate_on_end": False,
        },
    )

    (trade,) = state.trades[0]
    assert (trade["entry_price"], trade["exit_price"], trade["exit_kind"]) == (100.0, 200.0, "limit")


@pytest.mark.parametrize("bar_core", ["off"])
def test_attached_same_bar_stop_uses_entry_bar_formula_surface(bar_core) -> None:
    """Attached prior-bar exits use completed history; current-bar timing is refused (Wave Q4)."""
    # b45e5d43 / F2 native crypto book evidence: entry-day history is look-ahead under prior_bar.
    def _mats(entry_bar_level: float) -> dict:
        return {
            "O": np.asarray([[100.0], [100.0]]),
            "H": np.asarray([[100.0], [110.0]]),
            "L": np.asarray([[100.0], [90.0]]),
            "C": np.asarray([[100.0], [100.0]]),
            "is_in_universe": np.ones((2, 1), dtype=bool),
            "entry": np.asarray([[False], [True]]),
            "stop_level": np.asarray([[95.0], [entry_bar_level]]),
        }

    class _S:
        name = "attached_stop_entry_bar"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "105"
        entry_stop = None
        exit_rule = None
        exit_stop = "stop_level"
        exit_limit = None

    def _run_case(entry_bar_level: float, timing: str):
        portfolio = compile_portfolio(
            [_S()], _mats(entry_bar_level), options={"use_prev_bar_for_entries": False}, initial_capital=1000
        )
        return run_simulation(
            portfolio,
            selector_mode="sequential",
            options={
                "exit_order_expr_timing": timing,
                "bar_core": bar_core,
                "liquidate_on_end": False,
            },
        )

    for entry_bar_level in (80.0, 92.0):
        prior = _run_case(entry_bar_level, "prior_bar")
        assert len(prior.trades[0]) == 1
        assert prior.trades[0][0]["exit_kind"] == "stop"
        assert prior.trades[0][0]["exit_price"] == 95.0
        if bar_core == "auto":
            assert prior.core_path is None

    # current_bar levels read the bar they trade in: refused since Wave Q4 (they made the exit depend on the
    # entry bar's own stop_level row, 80 vs 92).
    with pytest.raises(ValueError, match="exit_order_expr_timing='current_bar'"):
        _run_case(92.0, "current_bar")


def test_exit_limit_applies_realtest_price_round_before_touch_and_fill() -> None:
    mats = {
        "O": np.asarray([[10.0], [10.0]]),
        "H": np.asarray([[10.0], [11.0]]),
        "L": np.asarray([[10.0], [9.0]]),
        "C": np.asarray([[10.0], [10.0]]),
        "is_in_universe": np.ones((2, 1), dtype=bool),
        "entry": np.asarray([[True], [False]]),
        "binance_tick_size": np.full((2, 1), 0.1),
    }

    class _S:
        name = "rounded_exit_limit"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = None
        exit_stop = None
        exit_limit = "10.05"

    portfolio = compile_portfolio(
        [_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000
    )
    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={"rt_price_round_field": "binance_tick_size"},
    )

    assert state.trades[0][0]["exit_kind"] == "limit"
    assert np.isclose(state.trades[0][0]["exit_price"], 10.1, atol=1e-12)


def test_exit_stop_applies_realtest_price_round_before_touch_and_fill() -> None:
    mats = {
        "O": np.asarray([[10.0], [10.0]]),
        "H": np.asarray([[10.0], [11.0]]),
        "L": np.asarray([[10.0], [9.0]]),
        "C": np.asarray([[10.0], [10.0]]),
        "is_in_universe": np.ones((2, 1), dtype=bool),
        "entry": np.asarray([[True], [False]]),
        "binance_tick_size": np.full((2, 1), 0.1),
    }

    class _S:
        name = "rounded_exit_stop"
        side = "short"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = None
        exit_stop = "10.05"
        exit_limit = None

    portfolio = compile_portfolio(
        [_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000
    )
    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={"rt_price_round_field": "binance_tick_size"},
    )

    assert state.trades[0][0]["exit_kind"] == "stop"
    assert np.isclose(state.trades[0][0]["exit_price"], 10.1, atol=1e-12)


def test_realtest_price_round_applies_to_trade_fills_after_slippage() -> None:
    mats = {
        "O": np.asarray([[21.456], [24.384], [32.264], [40.859]], dtype=np.float32),
        "H": np.asarray([[21.456], [24.700], [41.750], [45.060]], dtype=np.float32),
        "L": np.asarray([[21.456], [21.212], [30.212], [34.293]], dtype=np.float32),
        "C": np.asarray([[21.456], [32.265], [40.851], [40.176]], dtype=np.float32),
        "is_in_universe": np.ones((4, 1), dtype=bool),
        "entry": np.asarray([[True], [False], [False], [False]]),
        "binance_tick_size": np.full((4, 1), 0.001),
    }

    class _S:
        name = "rounded_trade_fills"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "C > 1.5 * FillPrice"
        exit_stop = None
        exit_limit = None
        slippage = "FillPrice * 0.0025"

    portfolio = compile_portfolio(
        [_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000
    )
    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={
            # R3: price-rounding coverage preserves its original same-close scenario.
            "exit_time": "this_close",
            "rt_price_round_field": "binance_tick_size",
            "liquidate_on_end": False,
        },
    )

    trade = state.trades[0][0]
    assert trade["entry_price"] == 21.51
    assert trade["exit_date"] == 2
    # P7-L M1: the exit's FillPrice is its raw close 40.851, 40.851 - 0.0025 * 40.851 = 40.74887 -> 40.749
    # (was 40.797 from the entry's raw 21.456).
    assert np.isclose(trade["exit_price"], 40.749, atol=1e-12)
