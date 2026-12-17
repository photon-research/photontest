"""H.1 EntryScore — post-allocation fill ordering.

Proves that EntryScore reorders fills *after* the allocator has selected candidates,
and that this reordering affects which positions get filled when capital is tight.
"""
from __future__ import annotations
import numpy as np
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _make_matrices(d: int, n: int, prices: list[float]):
    """3-symbol universe with flat OHLC at given prices, all in universe."""
    assert len(prices) == n
    o = np.tile(np.array(prices, dtype=np.float64), (d, 1))
    return {"O": o, "H": o.copy(), "L": o.copy(), "C": o.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool)}


class _BaseStrat:
    side = "long"
    max_positions = 10
    entry_limit = None
    entry_stop = None
    exit_rule = None


def test_entry_score_matrix_reorders_fills():
    """Capital for ~2 positions; SetupScore picks A>B>C, EntryScore orders C>B>A.
    Without EntryScore: A,B fill (natural order). With EntryScore: C,B fill first."""
    d, n = 2, 3
    prices = [50.0, 50.0, 50.0]
    mats = _make_matrices(d, n, prices)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, :] = True
    mats["entry"] = entry
    setup_score = np.zeros((d, n), dtype=np.float64)
    setup_score[0, 0] = 3.0  # A ranked highest by allocator
    setup_score[0, 1] = 2.0  # B
    setup_score[0, 2] = 1.0  # C
    mats["setup_score"] = setup_score
    entry_score = np.zeros((d, n), dtype=np.float64)
    entry_score[0, 0] = 1.0  # A fills last
    entry_score[0, 1] = 2.0  # B fills second
    entry_score[0, 2] = 3.0  # C fills first
    mats["entry_score"] = entry_score

    class _S(_BaseStrat):
        name = "s"
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
    strat = _S()
    strat.setup_score = "setup_score"
    strat.entry_score = "entry_score"

    p = compile_portfolio([strat], mats,
                          options={"use_prev_bar_for_entries": False},
                          initial_capital=100.0)  # $100 / $50 = 2 positions max
    st = run_simulation(p, selector_mode="sequential")
    filled = set(np.where(st.active[0])[0])
    # C (idx=2) and B (idx=1) fill first due to EntryScore, consuming capital.
    # A (idx=0) cannot fill — no cash left.
    assert 2 in filled, f"C should fill, got {filled}"
    assert 1 in filled, f"B should fill, got {filled}"
    assert 0 not in filled, f"A should NOT fill (capital exhausted), got {filled}"


def test_entry_score_string_expr_reorders_fills():
    """Same test but using string expression for entry_score."""
    d, n = 2, 3
    prices = [50.0, 50.0, 50.0]
    mats = _make_matrices(d, n, prices)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, :] = True
    mats["entry"] = entry
    setup_score = np.zeros((d, n), dtype=np.float64)
    setup_score[0, 0] = 3.0
    setup_score[0, 1] = 2.0
    setup_score[0, 2] = 1.0
    mats["setup_score"] = setup_score
    es_vals = np.zeros((d, n), dtype=np.float64)
    es_vals[0, 0] = 1.0
    es_vals[0, 1] = 2.0
    es_vals[0, 2] = 3.0
    mats["es_vals"] = es_vals

    class _S(_BaseStrat):
        name = "s"
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
    strat = _S()
    strat.setup_score = "setup_score"
    strat.entry_score = "es_vals"

    p = compile_portfolio([strat], mats,
                          options={"use_prev_bar_for_entries": False},
                          initial_capital=100.0)
    st = run_simulation(p, selector_mode="sequential")
    filled = set(np.where(st.active[0])[0])
    assert 2 in filled
    assert 1 in filled
    assert 0 not in filled


def test_no_entry_score_preserves_original_order():
    """Without EntryScore, fill order follows allocator (SetupScore) order.
    A and B fill, C does not."""
    d, n = 2, 3
    prices = [50.0, 50.0, 50.0]
    mats = _make_matrices(d, n, prices)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, :] = True
    mats["entry"] = entry
    setup_score = np.zeros((d, n), dtype=np.float64)
    setup_score[0, 0] = 3.0
    setup_score[0, 1] = 2.0
    setup_score[0, 2] = 1.0
    mats["setup_score"] = setup_score

    class _S(_BaseStrat):
        name = "s"
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
    strat = _S()
    strat.setup_score = "setup_score"

    p = compile_portfolio([strat], mats,
                          options={"use_prev_bar_for_entries": False},
                          initial_capital=100.0)
    st = run_simulation(p, selector_mode="sequential")
    filled = set(np.where(st.active[0])[0])
    # Natural order fills A (idx=0) first, then B (idx=1), then C fails
    assert 0 in filled, f"A should fill without EntryScore, got {filled}"
    assert 1 in filled, f"B should fill without EntryScore, got {filled}"
    assert 2 not in filled, f"C should NOT fill (capital exhausted), got {filled}"


def test_entry_score_no_capital_constraint_fills_all():
    """When capital is sufficient, EntryScore changes order but all still fill."""
    d, n = 2, 3
    prices = [10.0, 10.0, 10.0]
    mats = _make_matrices(d, n, prices)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, :] = True
    mats["entry"] = entry
    mats["setup_score"] = np.ones((d, n), dtype=np.float64)
    es = np.zeros((d, n), dtype=np.float64)
    es[0, :] = [1.0, 3.0, 2.0]
    mats["entry_score"] = es

    class _S(_BaseStrat):
        name = "s"
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
    strat = _S()
    strat.setup_score = "setup_score"
    strat.entry_score = "entry_score"

    p = compile_portfolio([strat], mats,
                          options={"use_prev_bar_for_entries": False},
                          initial_capital=1000.0)
    st = run_simulation(p, selector_mode="sequential")
    filled = set(np.where(st.active[0])[0])
    assert filled == {0, 1, 2}, f"All should fill with enough capital, got {filled}"


def test_nonfinite_entry_score_candidate_is_dropped_from_fill_order():
    """Non-finite EntryScore values should drop the candidate instead of ranking it last."""
    d, n = 2, 3
    prices = [50.0, 50.0, 50.0]
    mats = _make_matrices(d, n, prices)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, :] = True
    mats["entry"] = entry
    mats["setup_score"] = np.ones((d, n), dtype=np.float64)
    es = np.zeros((d, n), dtype=np.float64)
    es[0, 0] = np.nan
    es[0, 1] = 3.0
    es[0, 2] = 2.0
    mats["entry_score"] = es

    class _S(_BaseStrat):
        name = "s"
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"

    strat = _S()
    strat.setup_score = "setup_score"
    strat.entry_score = "entry_score"

    p = compile_portfolio(
        [strat],
        mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=150.0,
    )
    st = run_simulation(p, selector_mode="sequential")
    filled = set(np.where(st.active[0])[0])
    assert filled == {1, 2}, f"Non-finite EntryScore candidate should be dropped, got {filled}"
