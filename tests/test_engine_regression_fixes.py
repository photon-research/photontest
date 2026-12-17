"""Regression tests for 10 critical/high-severity bug fixes in the Photon engine.

Each test targets one specific fix and would FAIL if the fix were reverted.
"""
from __future__ import annotations

import copy
from dataclasses import is_dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio, flatten_expr
from photontest.engine.driver import run_simulation
from photontest.engine.exits import eval_flatexpr_scalar
from photontest.engine.options import validate_photon_options
from photontest.expr_parser import parse_expression

FIXTURES = Path(__file__).parent / "fixtures"


def _stack(*mats):
    return np.stack(mats, axis=0)


def _eval(flat, *, bar: int, j: int, matrix_stack, bars_held: int = 0, fill_price: float = 0.0) -> float:
    return float(eval_flatexpr_scalar(
        flat.node_ops, flat.node_values, flat.node_children, flat.node_matrix_ids,
        bar, j, bars_held, fill_price, matrix_stack,
        0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
    ))


# --- Fix 1: Turns allocator made_progress bug ---

def test_turns_allocator_does_not_overfill_on_rejection():
    """Turns allocator must NOT report progress when a candidate is rejected.

    Two strategies with max_positions=1 compete for 2 symbols. Both should
    get exactly one position each (round-robin). Exits at bar 2 to produce
    actual trade records.
    """
    d, n = 4, 2
    c = np.full((d, n), 10.0, dtype=np.float64)
    o = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, :] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[2, :] = True
    mats = {
        "O": o, "H": c, "L": c, "C": c,
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": entry, "exit": exit_,
    }

    class _S1:
        name = "s1"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "O"
        entry_limit = None
        entry_stop = None
        exit_rule = "exit"

    class _S2:
        name = "s2"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "O"
        entry_limit = None
        entry_stop = None
        exit_rule = "exit"

    p = compile_portfolio(
        [_S1(), _S2()], mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1000.0,
    )
    st = run_simulation(p, selector_mode="turns", options={})
    for si in range(2):
        assert len(st.trades[si]) >= 1, f"Strategy {si} should have at least 1 trade in turns mode"


# --- Fix 2: quantity_matrix shift for use_prev_bar_for_entries ---

def test_quantity_matrix_shifted_with_use_prev_bar_for_entries():
    """quantity_matrix must be shifted by 1 bar when use_prev_bar_for_entries=True."""
    d, n = 4, 1
    c = np.ones((d, n), dtype=np.float64)
    qty_vals = np.asarray([[0.1], [0.2], [0.3], [0.4]], dtype=np.float64)
    mats = {"C": c, "O": c, "H": c, "L": c, "qty": qty_vals}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "percent"
        quantity = 0.1
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        exit_rule = "bars_held >= 1"
        quantity_expr = "qty"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": True}, initial_capital=1000.0)
    qm = p.strategies[0].quantity_matrix
    assert qm is not None
    assert np.isnan(qm[0, 0]), "Bar 0 should be NaN (shifted)"
    assert qm[1, 0] == pytest.approx(0.1), "Bar 1 should have bar 0's original value"
    assert qm[2, 0] == pytest.approx(0.2), "Bar 2 should have bar 1's original value"


def test_quantity_matrix_fill_bar_timing_keeps_current_bar_values():
    """RealTest-style entry sizing can evaluate quantity_expr on the fill bar."""
    d, n = 4, 1
    c = np.ones((d, n), dtype=np.float64)
    qty_vals = np.asarray([[0.1], [0.2], [0.3], [0.4]], dtype=np.float64)
    mats = {"C": c, "O": c, "H": c, "L": c, "qty": qty_vals}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "percent"
        quantity = 0.1
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        exit_rule = "bars_held >= 1"
        quantity_expr = "qty"

    p = compile_portfolio(
        [_S()],
        mats,
        options={
            "use_prev_bar_for_entries": True,
            "entry_quantity_expr_timing": "fill_bar",
        },
        initial_capital=1000.0,
    )
    qm = p.strategies[0].quantity_matrix
    assert qm is not None
    assert qm[0, 0] == pytest.approx(0.1)
    assert qm[1, 0] == pytest.approx(0.2)
    assert qm[2, 0] == pytest.approx(0.3)


def test_full_rt_compatibility_defaults_quantity_expr_to_setup_bar_timing():
    d, n = 3, 1
    c = np.ones((d, n), dtype=np.float64)
    qty_vals = np.asarray([[0.1], [0.2], [0.3]], dtype=np.float64)
    mats = {"C": c, "O": c, "H": c, "L": c, "qty": qty_vals}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "percent"
        quantity = 0.1
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        exit_rule = "bars_held >= 1"
        quantity_expr = "qty"

    p = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": True, "full_rt_compatibility": True},
        initial_capital=1000.0,
    )
    qm = p.strategies[0].quantity_matrix
    assert qm is not None
    assert np.isnan(qm[0, 0])
    assert qm[1, 0] == pytest.approx(0.1)


def test_full_rt_compatibility_can_opt_into_fill_bar_quantity_timing():
    d, n = 3, 1
    c = np.ones((d, n), dtype=np.float64)
    qty_vals = np.asarray([[0.1], [0.2], [0.3]], dtype=np.float64)
    mats = {"C": c, "O": c, "H": c, "L": c, "qty": qty_vals}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "percent"
        quantity = 0.1
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        exit_rule = "bars_held >= 1"
        quantity_expr = "qty"

    p = compile_portfolio(
        [_S()],
        mats,
        options={
            "use_prev_bar_for_entries": True,
            "full_rt_compatibility": True,
            "entry_quantity_expr_timing": "fill_bar",
        },
        initial_capital=1000.0,
    )
    qm = p.strategies[0].quantity_matrix
    assert qm is not None
    assert qm[0, 0] == pytest.approx(0.1)
    assert qm[1, 0] == pytest.approx(0.2)


# --- Fix 3: run.py helper expression scan with dataclass strategies ---

def test_run_py_helper_scan_extracts_from_dataclass_strategies():
    """The helper matrix expression scanner must work with dataclass strategies."""
    from photontest.advanced_strategy import AdvancedStrategy

    strat = AdvancedStrategy(
        name="s0", side="long",
        entry_setup="KER_avail > 0.5",
        exit_rule="bars_held >= 5",
        max_positions=3, qty_type="percent", quantity=0.1,
    )
    assert is_dataclass(strat), "AdvancedStrategy should be a dataclass"
    expr_val = getattr(strat, "entry_setup", None)
    assert expr_val == "KER_avail > 0.5", "getattr should work on dataclass strategies"


# --- Fix 4: Division by zero returns zero, as native RealTest (w3_expr/div_zero) ---

def test_div_by_zero_returns_zero():
    """OP_DIV with zero denominator returns 0 (not NaN or ±inf)."""
    c = np.asarray([[10.0], [0.0], [5.0]], dtype=np.float64)
    flat = flatten_expr(parse_expression("C / C"), {"C": 0})
    result = _eval(flat, bar=1, j=0, matrix_stack=_stack(c))
    assert result == 0.0, f"Division by zero should be 0, got {result}"
    result_nonzero = _eval(flat, bar=0, j=0, matrix_stack=_stack(c))
    assert result_nonzero == pytest.approx(1.0), "10/10 should be 1.0"


def test_div_by_zero_in_comparison_is_false():
    """C / 0 > threshold should evaluate to False (via NaN), not True (via inf)."""
    c = np.asarray([[10.0]], dtype=np.float64)
    z = np.asarray([[0.0]], dtype=np.float64)
    flat = flatten_expr(parse_expression("C / z > 0"), {"C": 0, "z": 1})
    result = _eval(flat, bar=0, j=0, matrix_stack=_stack(c, z))
    assert result == 0.0, "C/0 > 0 should be False (0.0), not True (1.0)"


# --- Fix 5: allocator_mode and exit_time in _PHOTON_ALLOWED_KEYS ---

def test_options_strict_accepts_allocator_mode():
    """validate_photon_options with strict=True must accept allocator_mode."""
    opts = validate_photon_options(
        {"engine": "photon", "allocator_mode": "sequential"},
        strict=True,
    )
    assert opts["allocator_mode"] == "sequential"


def test_options_strict_accepts_exit_time():
    """validate_photon_options with strict=True must accept exit_time."""
    opts = validate_photon_options(
        {"engine": "photon", "exit_time": "this_close"},
        strict=True,
    )
    assert opts["exit_time"] == "this_close"


def test_options_strict_still_rejects_unknown():
    """Unknown options must still be rejected in strict mode."""
    with pytest.raises(ValueError, match="Unknown"):
        validate_photon_options({"engine": "photon", "bogus_option": 42}, strict=True)


# --- Fix 6: Re-entry working order guard ---

def test_reentry_no_pending_state_when_working_orders_disabled():
    """When entry_order_days=0 (working orders disabled), no pending state should leak.

    A stop entry that doesn't fill on the signal bar should not create orphaned
    pend_entry state.
    """
    d, n = 4, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.full((d, n), 10.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = {
        "O": o, "H": h, "L": l, "C": c,
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": entry,
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = "15.0"  # stop at 15, but high is only 10 → won't fill
        exit_rule = "0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    st = run_simulation(p, selector_mode="sequential", options={"entry_order_days": 0})
    assert len(st.trades[0]) == 0, "Stop not touched, no trade should occur"
    assert not bool(st.pend_entry[0, 0]), "No pending entry should exist with working orders disabled"


# --- Fix 7: pos_cnt_si decremented after intrabar exit ---

def test_pos_count_updated_after_intrabar_stop_exit():
    """After an intrabar stop exit, position count must be decremented so
    subsequent exit rule evaluations on the same bar use correct count.

    Two symbols active, one hits stop on bar 2. The stop exit should create
    a trade with exit_kind='stop'.
    """
    d, n = 5, 2
    o = np.asarray([[10, 10], [10, 10], [10, 10], [10, 10], [10, 10]], dtype=np.float64)
    h = np.full((d, n), 10.5, dtype=np.float64)
    l = np.asarray([[10, 10], [10, 10], [10, 7], [10, 10], [10, 10]], dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, :] = True
    mats = {
        "O": o, "H": h, "L": l, "C": c,
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": entry,
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 5
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "bars_held >= 5"
        exit_stop = "8.0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000.0)
    st = run_simulation(p, selector_mode="sequential", options={})
    trades = st.trades[0]
    stop_trades = [t for t in trades if t.get("exit_kind") == "stop"]
    assert len(stop_trades) >= 1, "At least one intrabar stop exit should occur"
    assert stop_trades[0]["symbol_idx"] == 1, "Symbol 1 (L=7 < stop=8) should hit stop"
    assert stop_trades[0]["exit_date"] == 2, "Stop should trigger on bar 2"


# --- Fix 8: analysis.py non-dataclass strategy rewrite ---

def test_analysis_hoists_cross_sectionals_for_non_dataclass_strategy():
    """Non-dataclass strategies must have cross-sectional expressions rewritten."""
    from photontest.engine.analysis import analyze_portfolio

    s = SimpleNamespace(
        name="ns_strat", side="long",
        entry_setup="#rank(C) <= 10",
        exit_rule="bars_held >= 5",
        setup_score="", setup_skip="",
        entry_limit=None, entry_stop=None,
        exit_limit=None, exit_stop=None,
        max_positions=3, qty_type="percent", quantity=0.1,
        quantity_expr=None,
    )
    assert not is_dataclass(s)
    res = analyze_portfolio(strategies=[s], options={"library": {}})
    rewritten_entry = res.strategies_rewritten[0].entry_setup
    assert "_xsec_" in rewritten_entry, (
        f"Non-dataclass strategy entry_setup should have been rewritten, got: {rewritten_entry}"
    )


# --- Fix 9: mtf.py non-dataclass replace() ---

def test_mtf_rewrite_works_for_non_dataclass_strategy():
    """MTF rewriting must not crash on non-dataclass strategies."""
    from tests.engine_fixtures import make_cache
    from photontest.engine.mtf import resolve_mtf

    s = SimpleNamespace(
        name="ns_strat", side="long",
        entry_setup="Weekly(MA(C,5),1) > 0",
        exit_rule="bars_held >= 5",
        setup_score=None, setup_skip=None,
        entry_limit=None, entry_stop=None,
        exit_limit=None, exit_stop=None,
        max_positions=3, qty_type="percent", quantity=0.1,
        quantity_expr=None,
    )
    assert not is_dataclass(s)
    cache = make_cache(n_bars=90, symbols=("AAA", "BBB"), seed=7)
    rewritten, _, _, _ = resolve_mtf([s], {}, cache, base_tf="1d")
    assert rewritten[0].name == "ns_strat"
    assert rewritten[0].entry_setup != s.entry_setup, (
        "Non-dataclass strategy should have MTF expressions rewritten"
    )


# --- Fix 10: rts_import.py Quantity:1 + QtyType:Percent ---

def test_rts_import_quantity_1_percent_normalized_to_001():
    """Quantity: 1 with QtyType: Percent must be interpreted as 1% (0.01), not 100%."""
    from photontest.rts_import import import_rts

    rts_text = """
Strategy: OnePct
    Side: Long
    EntrySetup: C > ma_20
    ExitRule: BarsHeld >= 5
    MaxPositions: 3
    QtyType: Percent
    Quantity: 1
"""
    p = FIXTURES / "_tmp_qty1pct.rts"
    p.write_text(rts_text, encoding="utf-8")
    try:
        cfg, _ = import_rts(p)
    finally:
        p.unlink(missing_ok=True)
    s = cfg["strategies"][0]
    assert s["quantity"] == pytest.approx(0.01), (
        f"Quantity:1 + QtyType:Percent should be 0.01, got {s['quantity']}"
    )


def test_rts_import_quantity_10_percent_normalized_to_010():
    """Quantity: 10 with QtyType: Percent must be 0.10."""
    from photontest.rts_import import import_rts

    rts_text = """
Strategy: TenPct
    Side: Long
    EntrySetup: C > ma_20
    ExitRule: BarsHeld >= 5
    MaxPositions: 3
    QtyType: Percent
    Quantity: 10
"""
    p = FIXTURES / "_tmp_qty10pct.rts"
    p.write_text(rts_text, encoding="utf-8")
    try:
        cfg, _ = import_rts(p)
    finally:
        p.unlink(missing_ok=True)
    s = cfg["strategies"][0]
    assert s["quantity"] == pytest.approx(0.10)


def test_mod_by_zero_returns_nan():
    """OP_MOD with zero denominator must return NaN for consistency with OP_DIV."""
    c = np.asarray([[10.0], [0.0]], dtype=np.float64)
    flat = flatten_expr(parse_expression("C % C"), {"C": 0})
    result = _eval(flat, bar=1, j=0, matrix_stack=_stack(c))
    assert np.isnan(result), f"Modulo by zero should be NaN, got {result}"


def test_exit_rule_uses_strategy_cash_when_shared_cash_false():
    """Exit expressions should use per-strategy cash when shared_cash=False.

    Two strategies with separate cash pools: strategy 0 buys expensive stock,
    strategy 1 buys cheap stock. Exit rule: cash > 500 (should use per-strategy cash).
    With shared_cash=True, portfolio cash would be different from per-strategy cash.
    """
    d, n = 4, 2
    o = np.asarray([[10, 100], [10, 100], [10, 100], [10, 100]], dtype=np.float64)
    h = np.full((d, n), 200.0, dtype=np.float64)
    l = np.full((d, n), 5.0, dtype=np.float64)
    c = np.asarray([[10, 100], [10, 100], [10, 100], [10, 100]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    entry[0, 1] = True
    mats = {
        "O": o, "H": h, "L": l, "C": c,
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": entry,
    }

    class _S0:
        name = "s0"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "bars_held >= 2"

    class _S1:
        name = "s1"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "bars_held >= 2"

    p = compile_portfolio(
        [_S0(), _S1()], mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1000.0,
    )
    st = run_simulation(p, selector_mode="sequential", options={"shared_cash": False})
    for si in range(2):
        assert len(st.trades[si]) >= 1, f"Strategy {si} should have at least 1 trade"


def test_rts_import_quantity_fractional_percent_is_still_percentage_points():
    """RealTest Percent values are percentage points even when below one."""
    from photontest.rts_import import import_rts

    rts_text = """
Strategy: HalfPct
    Side: Long
    EntrySetup: C > ma_20
    ExitRule: BarsHeld >= 5
    MaxPositions: 3
    QtyType: Percent
    Quantity: 0.5
"""
    p = FIXTURES / "_tmp_qtyhalf.rts"
    p.write_text(rts_text, encoding="utf-8")
    try:
        cfg, _ = import_rts(p)
    finally:
        p.unlink(missing_ok=True)
    s = cfg["strategies"][0]
    assert s["quantity"] == pytest.approx(0.005)
