"""H.2 QtyFinal — post-allocation absolute share count replacement.

Proves that qty_final replaces the computed entry quantity with an absolute
share count, respects cash clamping, and cancels entries when returning 0.
"""
from __future__ import annotations
import numpy as np
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _make_matrices(d: int, n: int, price: float = 100.0):
    px = np.full((d, n), price, dtype=np.float64)
    return {"O": px, "H": px.copy(), "L": px.copy(), "C": px.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool),
            "score": np.ones((d, n), dtype=np.float64)}


def _make_entry(d: int, n: int, bar: int = 0):
    entry = np.zeros((d, n), dtype=bool)
    entry[bar, :] = True
    return entry


class _BaseStrat:
    side = "long"
    max_positions = 10
    entry_limit = None
    entry_stop = None
    exit_rule = None


def test_qty_final_replaces_quantity():
    """Quantity formula produces 100 shares, QtyFinal replaces with 50."""
    d, n = 5, 1
    mats = _make_matrices(d, n, price=10.0)
    mats["entry"] = _make_entry(d, n)

    class _S(_BaseStrat):
        name = "s"
        qty_type = "shares"
        quantity = 100.0
        entry_setup = "entry"
        qty_final = "50"
    strat = _S()
    strat.setup_score = "score"
    p = compile_portfolio([strat], mats,
                          options={"use_prev_bar_for_entries": False},
                          initial_capital=100_000.0)
    st = run_simulation(p, selector_mode="sequential")
    assert st.active[0, 0], "Position should be active"
    assert st.shares[0, 0] == 50.0, f"Expected 50 shares, got {st.shares[0, 0]}"


def test_qty_final_zero_cancels_entry():
    """QtyFinal returning 0 cancels the entry entirely."""
    d, n = 5, 1
    mats = _make_matrices(d, n, price=10.0)
    mats["entry"] = _make_entry(d, n)

    class _S(_BaseStrat):
        name = "s"
        qty_type = "shares"
        quantity = 100.0
        entry_setup = "entry"
        qty_final = "0"
    strat = _S()
    strat.setup_score = "score"
    p = compile_portfolio([strat], mats,
                          options={"use_prev_bar_for_entries": False},
                          initial_capital=100_000.0)
    st = run_simulation(p, selector_mode="sequential")
    assert not st.active[0, 0], "Position should NOT be active (QtyFinal=0 cancels)"


def test_qty_final_respects_cash_clamp():
    """QtyFinal=20 but only $1000 cash at $100/share -> clamped to 10."""
    d, n = 5, 1
    mats = _make_matrices(d, n, price=100.0)
    mats["entry"] = _make_entry(d, n)

    class _S(_BaseStrat):
        name = "s"
        qty_type = "shares"
        quantity = 100.0
        entry_setup = "entry"
        qty_final = "20"
    strat = _S()
    strat.setup_score = "score"
    p = compile_portfolio([strat], mats,
                          options={"use_prev_bar_for_entries": False},
                          initial_capital=1000.0)
    st = run_simulation(p, selector_mode="sequential")
    assert st.active[0, 0], "Position should be active"
    assert st.shares[0, 0] == 10.0, f"Expected 10 shares (cash-clamped), got {st.shares[0, 0]}"


def test_no_qty_final_preserves_behavior():
    """Without qty_final, quantity formula (100 shares) is used directly."""
    d, n = 5, 1
    mats = _make_matrices(d, n, price=10.0)
    mats["entry"] = _make_entry(d, n)

    class _S(_BaseStrat):
        name = "s"
        qty_type = "shares"
        quantity = 100.0
        entry_setup = "entry"
    strat = _S()
    strat.setup_score = "score"
    p = compile_portfolio([strat], mats,
                          options={"use_prev_bar_for_entries": False},
                          initial_capital=100_000.0)
    st = run_simulation(p, selector_mode="sequential")
    assert st.active[0, 0], "Position should be active"
    assert st.shares[0, 0] == 100.0, f"Expected 100 shares, got {st.shares[0, 0]}"


def test_qty_final_applies_to_realtest_creation_time_frozen_fills():
    """QTY-4: RealTest creation_time fills the allocator's frozen shares; QtyFinal still
    replaces them (it used to apply there only with StatsGroup caps: 100 filled, not 50)."""
    d, n = 5, 1
    mats = _make_matrices(d, n, price=10.0)
    mats["entry"] = _make_entry(d, n)

    class _S(_BaseStrat):
        name = "s"
        qty_type = "shares"
        quantity = 100.0
        entry_setup = "entry"
        qty_final = "50"
    strat = _S()
    strat.setup_score = "score"
    options = {"use_prev_bar_for_entries": False, "working_orders_mode": "creation_time"}
    p = compile_portfolio([strat], mats, options=options, initial_capital=100_000.0)
    st = run_simulation(p, selector_mode="realtest", options=options)
    assert st.trades[0][0]["shares"] == 50.0 if st.trades[0] else float(st.shares[0, 0]) == 50.0


def test_quantity_reads_the_strategy_snapshot_like_a_crypto_book():
    """Quantity formulas can use a strategy's open profit. The first entry gets
    100 percent, and the later entry gets less because S.M2M includes A's gain."""
    from photontest import AdvancedStrategy

    d, n = 5, 2
    px = np.array([[100.0, 50.0], [110.0, 50.0], [120.0, 50.0], [120.0, 50.0], [120.0, 50.0]])
    mats = {"O": px.copy(), "H": px.copy(), "L": px.copy(), "C": px.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool),
            "sig": np.array([[True, False], [False, False], [False, True], [False, False], [False, False]])}
    strategy = AdvancedStrategy(name="BTC_ETH_VALUE", side="long", entry_setup="sig", setup_score="1",
                                exit_rule="False", max_positions=2, qty_type="shares", quantity=1.0,
                                quantity_expr="((S.Equity - S.M2M)/(S.Equity)*100)")
    p = compile_portfolio([strategy], mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=100_000.0, symbols=["BTC", "ETH"])
    st = run_simulation(p, selector_mode="realtest", options={"liquidate_on_end": False})
    assert st.shares[0, 0] == 100.0
    assert 0.0 < st.shares[0, 1] < 100.0


def test_qty_final_reads_the_entry_side():
    """FF-6: QtyFinal `10 + 5 * side` sized a long at 10 (side read 0.0); it now reads 1."""
    d, n = 5, 1
    mats = _make_matrices(d, n, price=10.0)
    mats["entry"] = _make_entry(d, n)

    class _S(_BaseStrat):
        name = "s"
        qty_type = "shares"
        quantity = 100.0
        entry_setup = "entry"
        qty_final = "10 + 5 * side"
    strat = _S()
    strat.setup_score = "score"
    p = compile_portfolio([strat], mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=100_000.0)
    st = run_simulation(p, selector_mode="sequential")
    assert float(st.shares[0, 0]) == 15.0


import pytest


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("tracker, allow_negative", [(True, False), (False, True)])
def test_qty_final_is_not_cash_clamped_where_sizing_is_not(bar_core, tracker, allow_negative):
    """QTY-5: trackers are unclipped analytics and allow_negative_free_cash lifts the cash
    clip in ordinary sizing; QtyFinal clamped both to the account cash (20 -> 10)."""
    d, n = 5, 1
    mats = _make_matrices(d, n, price=100.0)
    mats["entry"] = _make_entry(d, n)

    class _S(_BaseStrat):
        name = "s"
        qty_type = "shares"
        quantity = 100.0
        entry_setup = "entry"
        qty_final = "20"
        is_tracker = tracker
    strat = _S()
    strat.setup_score = "score"
    p = compile_portfolio([strat], mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=1000.0)
    st = run_simulation(p, selector_mode="sequential",
                        options={"allow_negative_free_cash": allow_negative, "bar_core": bar_core})
    assert st.shares[0, 0] == 20.0
