"""Tests for H.3 — ExitNum / FillQty runtime variables.

Verifies:
- entry_fill_qty is set on fill, preserved across partial exits, reset on full close
- exit_num increments on each partial exit, resets on full close
- eval_flatexpr_scalar correctly resolves the new opcodes
- Compiler maps exitnum/fillqty variable names to opcodes
"""
from __future__ import annotations
import numpy as np
import pytest
from photontest.engine.compiler import compile_portfolio, flatten_expr
from photontest.engine.driver import run_simulation
from photontest.engine.exits import eval_flatexpr_scalar
from photontest.engine.types import FlatExpr
from photontest.engine import codes
from photontest.expr_parser import parse_expression


def _empty_matrix_stack():
    return np.zeros((1, 1, 1), dtype=np.float64)


def _make_flat_runtime(opcode: int) -> FlatExpr:
    return FlatExpr(
        node_ops=np.array([opcode], dtype=np.int8),
        node_values=np.array([0.0], dtype=np.float64),
        node_children=np.zeros((1, 2), dtype=np.int32),
        node_matrix_ids=np.zeros(1, dtype=np.int32),
        n_nodes=1,
    )


def _simple_mats(d=5, n=1, price=100.0):
    o = np.full((d, n), price, dtype=np.float64)
    return {"O": o, "H": o.copy(), "L": o.copy(), "C": o.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool)}


def _simple_strategy(name="s", side="long", max_pos=1, qty=100.0, qty_type="shares",
                     entry_setup="entry", exit_rule=None, **kw):
    class _S:
        pass
    s = _S()
    s.name = name; s.side = side; s.max_positions = max_pos
    s.qty_type = qty_type; s.quantity = qty
    s.entry_setup = entry_setup; s.setup_score = "1"
    s.entry_limit = kw.pop("entry_limit", None)
    s.entry_stop = kw.pop("entry_stop", None)
    s.exit_rule = exit_rule
    for k, v in kw.items():
        setattr(s, k, v)
    return s


class TestH3_EvalFlatexprScalar:
    """Direct eval_flatexpr_scalar tests for new opcodes."""

    def test_exit_num_opcode_returns_value(self):
        fe = _make_flat_runtime(codes.OP_RUNTIME_EXIT_NUM)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            exit_num=3.0,
        )
        assert result == 3.0

    def test_fill_qty_opcode_returns_value(self):
        fe = _make_flat_runtime(codes.OP_RUNTIME_FILL_QTY)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            fill_qty=250.0,
        )
        assert result == 250.0

    def test_defaults_are_zero(self):
        """When not provided, exit_num and fill_qty default to 0."""
        fe_en = _make_flat_runtime(codes.OP_RUNTIME_EXIT_NUM)
        fe_fq = _make_flat_runtime(codes.OP_RUNTIME_FILL_QTY)
        ms = _empty_matrix_stack()
        assert eval_flatexpr_scalar(
            fe_en.node_ops, fe_en.node_values, fe_en.node_children, fe_en.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
        ) == 0.0
        assert eval_flatexpr_scalar(
            fe_fq.node_ops, fe_fq.node_values, fe_fq.node_children, fe_fq.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
        ) == 0.0


class TestH3_Compiler:
    """Compiler maps exitnum/fillqty variable names to correct opcodes."""

    def test_exitnum_variable_compiles(self):
        idx = {"C": 0}
        flat = flatten_expr(parse_expression("exit_num"), idx)
        assert codes.OP_RUNTIME_EXIT_NUM in flat.node_ops

    def test_fillqty_variable_compiles(self):
        idx = {"C": 0}
        flat = flatten_expr(parse_expression("fill_qty"), idx)
        assert codes.OP_RUNTIME_FILL_QTY in flat.node_ops

    def test_aliases_compile(self):
        idx = {"C": 0}
        for alias in ("exitnum", "exit_num"):
            flat = flatten_expr(parse_expression(alias), idx)
            assert codes.OP_RUNTIME_EXIT_NUM in flat.node_ops
        for alias in ("fillqty", "fill_qty"):
            flat = flatten_expr(parse_expression(alias), idx)
            assert codes.OP_RUNTIME_FILL_QTY in flat.node_ops


class TestH3_DriverIntegration:
    """Driver-level test: entry_fill_qty and exit_num are tracked through partial exits."""

    def test_partial_exits_track_exitnum_and_fillqty(self):
        """Partial exits via exit_qty='0.5' with exit_rule='bars_held >= 1'.

        Bar 0: entry 100 shares → entry_fill_qty=100, exit_num=0
        Bar 1: exit_rule fires, 50% partial → exit_num=1, shares=50, entry_fill_qty=100
        Bar 2: exit_rule fires, 50% partial → exit_num=2, shares=25, entry_fill_qty=100
        Bar 3: exit_rule fires, 50% partial → exit_num=3, shares=12.5
        Bar 4: (no more bars)
        """
        d, n = 6, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(
            exit_rule="bars_held >= 1",
            qty=100.0,
            exit_qty="0.5",
        )
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=1_000_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        # Should have at least 3 partial exit trades
        trades = st.trades[0]
        assert len(trades) >= 3
        # All partial trades should have partial=True
        for tr in trades[:-1]:
            assert tr["partial"] is True
        # First partial: 50 shares (50% of 100)
        assert trades[0]["shares"] == pytest.approx(50.0)
        # Second partial: 25 shares (50% of 50)
        assert trades[1]["shares"] == pytest.approx(25.0)
        # Third partial: 12.5 shares (50% of 25)
        assert trades[2]["shares"] == pytest.approx(12.5)

    def test_fillqty_accessible_in_exit_expression(self):
        """Verify fill_qty is available in exit_rule AST evaluation.

        Uses exit_rule='fill_qty > 0' which should always be true once entered.
        """
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(
            exit_rule="fill_qty > 0 & bars_held >= 2",
            qty=100.0,
        )
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=1_000_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        trades = st.trades[0]
        assert len(trades) >= 1
        assert trades[0]["shares"] == pytest.approx(100.0)

    def test_exitnum_accessible_in_exit_qty_expression(self):
        """Use exit_num in exit_qty expression: exit more shares on later exits.

        exit_qty = if(exit_num >= 2, 1.0, 0.5): first two exits half, then full close.
        """
        d, n = 8, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(
            exit_rule="bars_held >= 1",
            qty=100.0,
            exit_qty="if(exit_num >= 2, 1.0, 0.5)",
        )
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=1_000_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        trades = st.trades[0]
        # Exit 0 (exit_num=0 at eval time): 50% → 50 shares
        assert trades[0]["shares"] == pytest.approx(50.0)
        assert trades[0]["partial"] is True
        # Exit 1 (exit_num=1): 50% → 25 shares
        assert trades[1]["shares"] == pytest.approx(25.0)
        assert trades[1]["partial"] is True
        # Exit 2 (exit_num=2): 100% → 25 shares (full close)
        assert trades[2]["shares"] == pytest.approx(25.0)
        assert trades[2]["partial"] is False

    def test_no_effect_when_not_referenced(self):
        """When exit_num/fill_qty are not referenced, behavior is unchanged."""
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 2", qty=50.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=1_000_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        trades = st.trades[0]
        assert len(trades) == 1
        assert trades[0]["shares"] == pytest.approx(50.0)
        assert trades[0]["partial"] is False


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_position_sum_fill_fraction_follows_a_partial_exit(bar_core):
    # After a partial exit FillFraction kept reading the entry quantity, so a half-exited
    # position counted at its full entry fraction in PositionSum (e.g. a NetExp guard).
    from photontest import AdvancedStrategy

    d, n = 6, 2
    px = np.full((d, n), 100.0)
    enter_a = np.zeros((d, n), dtype=bool)
    enter_a[0, 0] = True
    enter_b = np.zeros((d, n), dtype=bool)
    enter_b[3, 1] = True
    mats = {"O": px, "H": px.copy(), "L": px.copy(), "C": px.copy(), "V": np.full((d, n), 1e7),
            "is_in_universe": np.ones((d, n), dtype=bool), "enter_a": enter_a, "enter_b": enter_b}
    a = AdvancedStrategy(name="A", side="long", entry_setup="enter_a", exit_rule="BarsHeld == 2",
                         exit_qty="0.5", max_positions=1, qty_type="percent", quantity=0.1)
    b = AdvancedStrategy(name="B", side="long",
                         entry_setup="enter_b and Extern(@combined, PositionSum(FillFraction)) < 0.15",
                         exit_rule="False", max_positions=1, qty_type="shares", quantity=1.0)
    p = compile_portfolio([a, b], mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=100_000.0)
    st = run_simulation(p, selector_mode="realtest", options={"liquidate_on_end": False, "bar_core": bar_core})
    assert float(st.shares[0, 0]) == pytest.approx(50.0)  # half of A's 100 shares left
    assert bool(st.active[1, 1])  # 0.1 < 0.15 once the half exit counts (0.2 before)


def test_exit_qty_reads_the_strategy_snapshot_like_the_exit_rule():
    # ExitQty read StrategyM2M (and MAE, MFE, DrawdownDlr, DrawdownBars) as 0.0 while
    # the exit rule beside it read the strategy snapshot: the rule saw a 1,000 open profit,
    # the fraction formula saw none and closed half instead of all.
    from photontest import AdvancedStrategy

    d = 6
    c = np.asarray([[100.0], [100.0], [110.0], [110.0], [110.0], [110.0]])
    mats = {"O": c.copy(), "H": c.copy(), "L": c.copy(), "C": c, "V": np.full((d, 1), 1e7),
            "is_in_universe": np.ones((d, 1), dtype=bool),
            "sig": np.asarray([[True], [False], [False], [False], [False], [False]])}
    s = AdvancedStrategy(name="A", side="long", entry_setup="sig", exit_rule="StrategyM2M > 500",
                         exit_qty="if(StrategyM2M > 500, 1, 0.5)", max_positions=1,
                         qty_type="shares", quantity=100.0)
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
    st = run_simulation(p, options={"liquidate_on_end": False, "bar_core": "off"})
    assert [float(t["qty_out"]) for t in st.trades[0]] == [100.0]
    assert not bool(st.active[0, 0])
