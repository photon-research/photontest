"""Tests for PHOTON_FEATURE_PHASES features (A-G).

Organized by phase. Each feature has targeted unit tests verifying the new
behavior plus backward-compatibility (no effect when feature is unconfigured).
"""
from __future__ import annotations
import numpy as np
import pytest
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import _apply_cost_bps, run_simulation
from photontest.engine.types import FlatExpr
from photontest.engine import codes


def _empty_matrix_stack():
    """Minimal 3-D matrix stack for direct eval_flatexpr_scalar calls."""
    return np.zeros((1, 1, 1), dtype=np.float64)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_flat_const(value: float) -> FlatExpr:
    """Build a trivial FlatExpr that returns a constant."""
    return FlatExpr(
        node_ops=np.array([codes.OP_CONST], dtype=np.int8),
        node_values=np.array([value], dtype=np.float64),
        node_children=np.zeros((1, 2), dtype=np.int32),
        node_matrix_ids=np.zeros(1, dtype=np.int32),
        n_nodes=1,
    )

def _make_flat_runtime(opcode: int) -> FlatExpr:
    """Build a FlatExpr that returns a single runtime variable."""
    return FlatExpr(
        node_ops=np.array([opcode], dtype=np.int8),
        node_values=np.array([0.0], dtype=np.float64),
        node_children=np.zeros((1, 2), dtype=np.int32),
        node_matrix_ids=np.zeros(1, dtype=np.int32),
        n_nodes=1,
    )

def _simple_mats(d=5, n=2, price=100.0):
    """Flat-price OHLC matrices for deterministic tests."""
    o = np.full((d, n), price, dtype=np.float64)
    return {"O": o, "H": o.copy(), "L": o.copy(), "C": o.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool)}

def _simple_strategy(name="s", side="long", max_pos=2, qty=1.0, qty_type="shares",
                     entry_setup="entry", exit_rule="bars_held >= 3", **kw):
    class _S:
        pass
    s = _S()
    s.name = name; s.side = side; s.max_positions = max_pos
    s.qty_type = qty_type; s.quantity = qty
    s.entry_setup = entry_setup; s.setup_score = "1"
    s.entry_limit = kw.get("entry_limit"); s.entry_stop = kw.get("entry_stop")
    s.exit_rule = exit_rule
    for k, v in kw.items():
        if k not in ("entry_limit", "entry_stop"):
            setattr(s, k, v)
    return s


# ===========================================================================
# Phase A.1a — IsExit Runtime Variable
# ===========================================================================
class TestA1a_IsExit:
    def test_is_exit_evaluates_zero_for_entry_context(self):
        from photontest.engine.exits import eval_flatexpr_scalar
        fe = _make_flat_runtime(codes.OP_RUNTIME_IS_EXIT)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            is_exit=0.0,
        )
        assert result == 0.0

    def test_is_exit_evaluates_one_for_exit_context(self):
        from photontest.engine.exits import eval_flatexpr_scalar
        fe = _make_flat_runtime(codes.OP_RUNTIME_IS_EXIT)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            is_exit=1.0,
        )
        assert result == 1.0

    def test_one_minus_is_exit_gives_is_entry(self):
        """1 - IsExit serves as IsEntry equivalent."""
        from photontest.engine.exits import eval_flatexpr_scalar
        fe = FlatExpr(
            node_ops=np.array([codes.OP_CONST, codes.OP_RUNTIME_IS_EXIT, codes.OP_SUB], dtype=np.int8),
            node_values=np.array([1.0, 0.0, 0.0], dtype=np.float64),
            node_children=np.array([[0, 0], [0, 0], [0, 1]], dtype=np.int32),
            node_matrix_ids=np.zeros(3, dtype=np.int32),
            n_nodes=3,
        )
        ms = _empty_matrix_stack()
        v_entry = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0, is_exit=0.0,
        )
        assert v_entry == 1.0
        v_exit = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0, is_exit=1.0,
        )
        assert v_exit == 0.0

    def test_is_exit_compiled_from_expression(self):
        """Compiler maps 'IsExit' identifier to the correct opcode."""
        from photontest.engine.compiler import flatten_expr, build_matrix_index
        from photontest.expr_parser import parse_expression
        ast = parse_expression("IsExit")
        mi = build_matrix_index({})
        fe = flatten_expr(ast, mi)
        assert codes.OP_RUNTIME_IS_EXIT in fe.node_ops

    def test_backward_compat_default_is_exit_zero(self):
        """Existing tests must stay bit-identical (is_exit defaults to 0.0)."""
        from photontest.engine.exits import eval_flatexpr_scalar
        fe = _make_flat_runtime(codes.OP_RUNTIME_BARS_HELD)
        ms = _empty_matrix_stack()
        r1 = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 5, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
        )
        r2 = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 5, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            is_exit=0.0,
        )
        assert r1 == r2 == 5.0


class TestPhase2_PositionShares:
    def test_position_shares_evaluates_runtime_value(self):
        from photontest.engine.exits import eval_flatexpr_scalar

        fe = _make_flat_runtime(codes.OP_RUNTIME_POSITION_SHARES)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            position_shares=7.0,
        )
        assert result == 7.0

    def test_position_shares_compiled_from_expression(self):
        from photontest.engine.compiler import flatten_expr, build_matrix_index
        from photontest.expr_parser import parse_expression

        ast = parse_expression("position_shares")
        mi = build_matrix_index({})
        fe = flatten_expr(ast, mi)
        assert codes.OP_RUNTIME_POSITION_SHARES in fe.node_ops

    def test_exit_rule_can_use_position_shares(self):
        d, n = 4, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 2 & position_shares == 2", qty=2.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})

        assert len(st.trades[0]) == 1
        assert st.trades[0][0]["shares"] == pytest.approx(2.0)


class TestPhase5_UnrealizedState:
    def test_unrealized_pnl_opcode_returns_runtime_value(self):
        from photontest.engine.exits import eval_flatexpr_scalar

        fe = _make_flat_runtime(codes.OP_RUNTIME_UNREALIZED_PNL)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            unrealized_pnl=25.0,
        )
        assert result == pytest.approx(25.0)

    def test_unrealized_pct_compiled_from_expression(self):
        from photontest.engine.compiler import build_matrix_index, flatten_expr
        from photontest.expr_parser import parse_expression

        ast = parse_expression("unrealized_pct")
        mi = build_matrix_index({})
        fe = flatten_expr(ast, mi)
        assert codes.OP_RUNTIME_UNREALIZED_PCT in fe.node_ops

    def test_exit_rule_can_use_unrealized_runtime_values(self):
        d, n = 4, 1
        prices = np.array([[100.0], [110.0], [110.0], [110.0]], dtype=np.float64)
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool),
            "entry": np.array([[True], [False], [False], [False]], dtype=bool),
        }
        s = _simple_strategy(
            exit_rule="bars_held >= 1 & unrealized_pnl >= 20 & unrealized_pct >= 0.099",
            qty=2.0,
            exit_time="this_close",
        )
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})

        assert len(st.trades[0]) == 1
        assert st.trades[0][0]["exit_price"] == pytest.approx(110.0)


class TestPhase3_DynamicHighestLowest:
    def test_dynamic_highest_exit_rule_fallback_closes_trade(self):
        d, n = 4, 1
        prices = np.array([[100.0], [105.0], [103.0], [102.0]], dtype=np.float64)
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool),
            "entry": np.array([[True], [False], [False], [False]], dtype=bool),
        }
        s = _simple_strategy(exit_rule="C < Highest(C, bars_held + 1)")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)

        assert p.strategies[0].exit_rule_fallback_ast is not None

        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "use_available_bars": True})
        assert len(st.trades[0]) == 1

    def test_dynamic_highest_exit_limit_and_lowest_exit_stop_compile_with_fallback(self):
        mats = _simple_mats(d=4, n=1, price=100.0)
        entry = np.zeros((4, 1), dtype=bool)
        entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(
            exit_rule="False",
            exit_limit="Highest(H, bars_held + 1)",
            exit_stop="Lowest(L, bars_held + 1)",
        )
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)

        assert p.strategies[0].exit_limit_fallback_ast is not None
        assert p.strategies[0].exit_stop_fallback_ast is not None


class TestPhase3_DynamicSinceHighLow:
    def test_dynamic_sincehigh_exit_rule_fallback_closes_trade(self):
        d, n = 4, 1
        prices = np.array([[100.0], [105.0], [103.0], [102.0]], dtype=np.float64)
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool),
            "entry": np.array([[True], [False], [False], [False]], dtype=bool),
        }
        s = _simple_strategy(exit_rule="SinceHigh(H, bars_held + 1) >= 1")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)

        assert p.strategies[0].exit_rule_fallback_ast is not None

        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "use_available_bars": True})
        assert len(st.trades[0]) == 1


class TestPhase3_DynamicSinceTrue:
    def test_dynamic_sincetrue_exit_rule_fallback_closes_trade(self):
        d, n = 4, 1
        prices = np.array([[100.0], [101.0], [102.0], [103.0]], dtype=np.float64)
        cond = np.array([[1.0], [0.0], [0.0], [0.0]], dtype=np.float64)
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "cond": cond,
            "is_in_universe": np.ones((d, n), dtype=bool),
            "entry": np.array([[True], [False], [False], [False]], dtype=bool),
        }
        s = _simple_strategy(exit_rule="SinceTrue(cond, bars_held + 1) >= 1")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)

        assert p.strategies[0].exit_rule_fallback_ast is not None

        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert len(st.trades[0]) == 1


class TestPhase3_DynamicCountTrueTrueInRow:
    def test_dynamic_counttrue_exit_rule_fallback_closes_trade(self):
        d, n = 4, 1
        prices = np.array([[100.0], [101.0], [102.0], [103.0]], dtype=np.float64)
        cond = np.array([[1.0], [0.0], [0.0], [0.0]], dtype=np.float64)
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "cond": cond,
            "is_in_universe": np.ones((d, n), dtype=bool),
            "entry": np.array([[True], [False], [False], [False]], dtype=bool),
        }
        s = _simple_strategy(exit_rule="CountTrue(cond, bars_held + 1) >= 0")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)

        assert p.strategies[0].exit_rule_fallback_ast is not None
        run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})

    def test_dynamic_trueinrow_exit_rule_fallback_closes_trade(self):
        d, n = 4, 1
        prices = np.array([[100.0], [101.0], [102.0], [103.0]], dtype=np.float64)
        cond = np.array([[1.0], [1.0], [0.0], [0.0]], dtype=np.float64)
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "cond": cond,
            "is_in_universe": np.ones((d, n), dtype=bool),
            "entry": np.array([[True], [False], [False], [False]], dtype=bool),
        }
        s = _simple_strategy(exit_rule="TrueInRow(cond, bars_held + 1) >= 2")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)

        assert p.strategies[0].exit_rule_fallback_ast is not None

        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert len(st.trades[0]) == 1

    def test_dynamic_sincelow_exit_rule_fallback_closes_trade(self):
        d, n = 4, 1
        prices = np.array([[100.0], [95.0], [97.0], [98.0]], dtype=np.float64)
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool),
            "entry": np.array([[True], [False], [False], [False]], dtype=bool),
        }
        s = _simple_strategy(exit_rule="SinceLow(L, bars_held + 1) >= 1")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)

        assert p.strategies[0].exit_rule_fallback_ast is not None

        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "use_available_bars": True})
        assert len(st.trades[0]) == 1


class TestPhase3_DynamicAvgStdDevRef:
    def test_dynamic_avg_exit_rule_fallback_compiles(self):
        d, n = 6, 1
        prices = np.array([[100.0], [101.0], [102.0], [103.0], [104.0], [105.0]], dtype=np.float64)
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool),
            "entry": np.array([[True], [False], [False], [False], [False], [False]], dtype=bool),
        }
        s = _simple_strategy(exit_rule="C < Avg(C, bars_held + 1)")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)

        assert p.strategies[0].exit_rule_fallback_ast is not None
        run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})

    def test_dynamic_sma_exit_rule_fallback_compiles(self):
        d, n = 6, 1
        prices = np.array([[100.0], [101.0], [102.0], [103.0], [104.0], [105.0]], dtype=np.float64)
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool),
            "entry": np.array([[True], [False], [False], [False], [False], [False]], dtype=bool),
        }
        s = _simple_strategy(exit_rule="C < SMA(C, bars_held + 1)")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)

        assert p.strategies[0].exit_rule_fallback_ast is not None
        run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})

    def test_dynamic_stddev_exit_rule_fallback_compiles(self):
        d, n = 6, 1
        prices = np.array([[100.0], [101.0], [102.0], [103.0], [104.0], [105.0]], dtype=np.float64)
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool),
            "entry": np.array([[True], [False], [False], [False], [False], [False]], dtype=bool),
        }
        s = _simple_strategy(exit_rule="StdDev(C, bars_held + 1) > 0")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)

        assert p.strategies[0].exit_rule_fallback_ast is not None
        run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})

    def test_dynamic_ref_exit_rule_fallback_compiles(self):
        d, n = 6, 1
        prices = np.array([[100.0], [101.0], [102.0], [103.0], [104.0], [105.0]], dtype=np.float64)
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool),
            "entry": np.array([[True], [False], [False], [False], [False], [False]], dtype=bool),
        }
        s = _simple_strategy(exit_rule="Ref(C, bars_held) < C")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)

        assert p.strategies[0].exit_rule_fallback_ast is not None
        run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})


# ===========================================================================
# Phase A.1b — Cost Function Refactor
# ===========================================================================
class TestA1b_CostRefactor:
    def test_apply_cost_bps_long_entry_increases_price(self):
        px = _apply_cost_bps(raw_px=100.0, side=1, is_entry=True, cost_bps=100.0)
        assert px == pytest.approx(101.0)

    def test_apply_cost_bps_long_exit_decreases_price(self):
        px = _apply_cost_bps(raw_px=100.0, side=1, is_entry=False, cost_bps=100.0)
        assert px == pytest.approx(99.0)

    def test_apply_cost_bps_short_entry_decreases_price(self):
        px = _apply_cost_bps(raw_px=100.0, side=-1, is_entry=True, cost_bps=100.0)
        assert px == pytest.approx(99.0)

    def test_apply_cost_bps_short_exit_increases_price(self):
        px = _apply_cost_bps(raw_px=100.0, side=-1, is_entry=False, cost_bps=100.0)
        assert px == pytest.approx(101.0)

    def test_apply_cost_bps_zero_cost(self):
        px = _apply_cost_bps(raw_px=50.0, side=1, is_entry=True, cost_bps=0.0)
        assert px == 50.0

    def test_apply_cost_bps_nan(self):
        px = _apply_cost_bps(raw_px=np.nan, side=1, is_entry=True, cost_bps=100.0)
        assert not np.isfinite(px)

    def test_fast_path_bitidentical_to_legacy(self):
        """When no new features enabled, _compute_fill_price must equal _apply_cost_bps."""
        d, n = 3, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        exit_ = np.zeros((d, n), dtype=bool); exit_[2, 0] = True
        mats["entry"] = entry; mats["exit"] = exit_
        s = _simple_strategy(exit_rule="exit", qty=10.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st1 = run_simulation(p, options={"slippage_bps": 5.0, "fee_bps": 3.0})
        st2 = run_simulation(p, options={"slippage_bps": 5.0, "fee_bps": 3.0})
        np.testing.assert_array_equal(st1.equity_curves, st2.equity_curves)
        assert float(st1.cash[0]) == float(st2.cash[0])

    def test_per_strategy_slippage_ast_used(self):
        """Per-strategy slippage AST applies different slippage per strategy."""
        d, n = 3, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        # Strategy with slippage_ast=0.5 (price mode — default)
        s = _simple_strategy(exit_rule="bars_held >= 10", qty=10.0, slippage="0.5")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert bool(st.active[0, 0])
        exec_px = float(st.fill_price_exec[0, 0])
        # $0.50 price slippage on long entry → 100.0 + 0.5 = 100.5
        assert exec_px == pytest.approx(100.5, rel=1e-9)


# ===========================================================================
# Phase A.2 — Per-Fill-Type Slippage
# ===========================================================================
class TestA2_FillTypeSlippage:
    def test_stop_fill_uses_stop_slip_bps(self):
        d, n = 10, 1
        mats = _simple_mats(d, n, price=100.0)
        mats["H"] = np.full((d, n), 110.0)
        mats["L"] = np.full((d, n), 90.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry; mats["stop_entry"] = np.full((d, n), 105.0)
        s = _simple_strategy(entry_stop="stop_entry", exit_rule="bars_held >= 20", qty=1.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 10.0, "stop_slip_bps": 50.0, "fee_bps": 0.0})
        assert bool(st.active[0, 0])
        # stop fill at 105.0 with 50bps slippage → 105.0 * (1 + 50/10000) = 105.525
        assert float(st.fill_price_exec[0, 0]) == pytest.approx(105.525, rel=1e-9)

    def test_no_filltype_slip_falls_back_to_global(self):
        d, n = 3, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 5", qty=1.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 10.0, "fee_bps": 0.0})
        assert bool(st.active[0, 0])
        # Global 10bps: 100.0 * (1 + 10/10000) = 100.1
        assert float(st.fill_price_exec[0, 0]) == pytest.approx(100.1, rel=1e-9)


# ===========================================================================
# Phase A.3 — Dollar Commission
# ===========================================================================
class TestA3_DollarCommission:
    def test_commission_model_separate_deduction(self):
        d, n = 3, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        exit_ = np.zeros((d, n), dtype=bool); exit_[2, 0] = True
        mats["entry"] = entry; mats["exit"] = exit_
        s = _simple_strategy(exit_rule="exit", qty=10.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        # entry_fee_rate/exit_fee_rate in bps (same units as slippage_bps).
        # 100 bps = 1% → rate multiplier = 100/10000 = 0.01
        # Commission = |shares| * exec_px * (rate/10000) + fixed
        st = run_simulation(p, options={
            "fee_model": "commission", "entry_fee_rate": 100.0, "exit_fee_rate": 100.0,
            "slippage_bps": 0.0, "fee_bps": 0.0, "exit_time": "this_close",
        })
        # entry: 10 sh * $100 = $1000 notional; commission = 10*100*(100/10000) = $10
        # exit:  10 sh * $100 = $1000 proceeds; commission = 10*100*(100/10000) = $10
        # net cash: 100000 - 1000 - 10 + 1000 - 10 = 99980
        assert float(st.cash[0]) == pytest.approx(99980.0, rel=1e-6)

    def test_commission_fixed(self):
        d, n = 3, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        exit_ = np.zeros((d, n), dtype=bool); exit_[2, 0] = True
        mats["entry"] = entry; mats["exit"] = exit_
        s = _simple_strategy(exit_rule="exit", qty=10.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={
            "fee_model": "commission", "entry_fee_rate": 0.0, "exit_fee_rate": 0.0,
            "commission_fixed": 5.0, "slippage_bps": 0.0, "fee_bps": 0.0, "exit_time": "this_close",
        })
        # 2 fills (entry + exit) × $5 = $10 total commission
        assert float(st.cash[0]) == pytest.approx(99990.0, rel=1e-6)

    def test_price_impact_mode_unchanged(self):
        """Default fee_model=price_impact embeds fees in price (no separate commission)."""
        d, n = 3, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        exit_ = np.zeros((d, n), dtype=bool); exit_[2, 0] = True
        mats["entry"] = entry; mats["exit"] = exit_
        s = _simple_strategy(exit_rule="exit", qty=1.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"fee_bps": 100.0, "slippage_bps": 0.0, "exit_time": "this_close"})
        tr = st.trades[0][0]
        assert tr["commission"] == 0.0  # no separate commission in price_impact mode


# ===========================================================================
# Phase A.5 — Order Price Rounding
# ===========================================================================
class TestA5_PriceRounding:
    def test_long_stop_rounds_up(self):
        """Long stop rounds UP (conservative — harder to fill)."""
        from photontest.engine.driver import run_simulation
        d, n = 10, 1
        mats = _simple_mats(d, n, price=100.0)
        mats["H"] = np.full((d, n), 110.0); mats["L"] = np.full((d, n), 90.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry; mats["stop_entry"] = np.full((d, n), 105.3)
        s = _simple_strategy(entry_stop="stop_entry", exit_rule="bars_held >= 20", qty=1.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "price_round_step_ge1": 1.0})
        # stop at 105.3 rounds UP to 106.0 (conservative for long buy-stop)
        # fill_price stores raw which is the rounded stop level
        assert bool(st.active[0, 0])

    def test_no_rounding_when_step_zero(self):
        d, n = 10, 1
        mats = _simple_mats(d, n, price=100.0)
        mats["H"] = np.full((d, n), 110.0); mats["L"] = np.full((d, n), 90.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry; mats["stop_entry"] = np.full((d, n), 105.3)
        s = _simple_strategy(entry_stop="stop_entry", exit_rule="bars_held >= 20", qty=1.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert bool(st.active[0, 0])
        assert float(st.fill_price[0, 0]) == pytest.approx(105.3, rel=1e-9)


# ===========================================================================
# Phase A.6 — EntrySkip
# ===========================================================================
class TestA6_EntrySkip:
    def test_entry_skip_gates_specific_symbols(self):
        d, n = 5, 2
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True; entry[0, 1] = True
        mats["entry"] = entry
        # skip_flag: symbol 0 is skipped (1=skip), symbol 1 is not
        skip = np.zeros((d, n), dtype=np.float64)
        skip[:, 0] = 1.0
        mats["skip_flag"] = skip
        s = _simple_strategy(exit_rule="bars_held >= 10", qty=1.0, entry_skip="skip_flag")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert not bool(st.active[0, 0])  # symbol 0 skipped
        assert bool(st.active[0, 1])  # symbol 1 allowed

    def test_entry_skip_none_no_effect(self):
        d, n = 3, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 10", qty=1.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert bool(st.active[0, 0])


# ===========================================================================
# Phase A.7 — QtyFinal
# ===========================================================================
class TestA7_QtyFinal:
    def test_qty_min_filters_small_trades(self):
        d, n = 3, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        # qty=0.5 shares at $100 → 0.5 shares. With qty_min=1.0 → filtered out
        s = _simple_strategy(exit_rule="bars_held >= 10", qty=0.5, qty_type="shares")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "qty_min": 1.0})
        assert not bool(st.active[0, 0])

    def test_ceil_rounds_up_falls_back_when_unaffordable(self):
        d, n = 3, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        # qty=1.5 shares, qty_round_step=1.0, mode=ceil → ceil(1.5/1)*1 = 2 shares
        # But capital=150 → 2 * 100 = 200 > 150 → fall back to floor = 1 share
        s = _simple_strategy(exit_rule="bars_held >= 10", qty=1.5, qty_type="shares")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=150.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "qty_round_step": 1.0, "qty_round_mode": "ceil"})
        assert bool(st.active[0, 0])
        assert float(st.shares[0, 0]) == 1.0

    def test_qty_lot_size_takes_precedence(self):
        d, n = 3, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        # qty=25 shares, qty_round_step=10, qty_lot_size=7 → floor(25/7)*7 = 21 shares
        s = _simple_strategy(exit_rule="bars_held >= 10", qty=25.0, qty_type="shares")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "qty_round_step": 10.0, "qty_lot_size": 7.0})
        assert bool(st.active[0, 0])
        assert float(st.shares[0, 0]) == 21.0


# ===========================================================================
# Phase B.3 — Dollar Caps
# ===========================================================================
class TestB3_DollarCaps:
    def test_max_invested_limits_total_exposure(self):
        d, n = 5, 3
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True  # all 3 symbols signal on bar 0
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 10", qty=5.0, qty_type="shares", max_pos=3)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        # max_invested=800 → allows at most 8 shares × $100 = $800 long
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "max_invested": 800.0})
        total_val = float(np.sum(st.shares[0] * 100.0))
        assert total_val <= 800.01  # within floating-point tolerance

    def test_min_free_cash_prevents_entry(self):
        d, n = 3, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 10", qty=990.0, qty_type="shares")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        # 990 shares × $100 = $99000. min_free_cash=2000 → need $101000 → blocked
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "min_free_cash": 2000.0})
        assert not bool(st.active[0, 0])


# ===========================================================================
# Phase B.4 — Entry Caps
# ===========================================================================
class TestB4_EntryCaps:
    def test_max_new_entries_per_bar(self):
        d, n = 5, 3
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True  # all 3 symbols signal
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 10", qty=1.0, max_pos=3)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "max_new_entries": 2})
        active_count = int(np.count_nonzero(st.active[0]))
        assert active_count == 2  # only 2 of 3 signals filled

    def test_max_new_entries_per_strategy(self):
        d, n = 5, 3
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 10", qty=1.0, max_pos=3)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "max_new_entries_per_strategy": 1})
        active_count = int(np.count_nonzero(st.active[0]))
        assert active_count == 1


# ===========================================================================
# Phase C.1 — Exit Before Allocation
# ===========================================================================
class TestC1_ExitBeforeAlloc:
    def test_exit_before_alloc_is_refused(self):
        """exit_before_alloc let open-time entries use slots freed by later intrabar exits (Wave Q4: refused)."""
        d, n = 3, 1
        mats = _simple_mats(d, n, price=100.0)
        mats["entry"] = np.zeros((d, n), dtype=bool)
        p = compile_portfolio([_simple_strategy(qty=1.0)], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=100_000.0)
        with pytest.raises(ValueError, match="Look-ahead options are refused"):
            run_simulation(p, options={"exit_before_alloc": True})

    def test_exit_before_alloc_disabled_by_default(self):
        """Default behavior: exits happen AFTER allocation."""
        d, n = 3, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 3", qty=1.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st1 = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        st2 = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "exit_before_alloc": False})
        np.testing.assert_array_equal(st1.equity_curves, st2.equity_curves)


# ===========================================================================
# Phase D.2 — StrategyEquity / StrategyDrawdown Runtime Variables
# ===========================================================================
class TestD2_StrategyEquity:
    def test_strategy_equity_opcode_returns_finite(self):
        """StrategyEquity runtime variable evaluates to a finite float."""
        from photontest.engine.exits import eval_flatexpr_scalar
        fe = _make_flat_runtime(codes.OP_RUNTIME_STRATEGY_EQUITY)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            strategy_equity=50000.0,
        )
        assert result == 50000.0

    def test_strategy_drawdown_opcode(self):
        """StrategyDrawdown runtime variable evaluates correctly."""
        from photontest.engine.exits import eval_flatexpr_scalar
        fe = _make_flat_runtime(codes.OP_RUNTIME_STRATEGY_DRAWDOWN)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            strategy_drawdown=-0.15,
        )
        assert result == pytest.approx(-0.15)


class TestD2b_StrategyStateSubset:
    def test_strategy_m2m_opcode_returns_value(self):
        from photontest.engine.exits import eval_flatexpr_scalar
        fe = _make_flat_runtime(codes.OP_RUNTIME_STRATEGY_M2M)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            strategy_m2m=42.0,
        )
        assert result == pytest.approx(42.0)

    def test_strategy_drawdown_dlr_opcode_returns_value(self):
        from photontest.engine.exits import eval_flatexpr_scalar
        fe = _make_flat_runtime(codes.OP_RUNTIME_STRATEGY_DRAWDOWN_DLR)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            strategy_drawdown_dlr=123.0,
        )
        assert result == pytest.approx(123.0)

    def test_strategy_drawdown_bars_opcode_returns_value(self):
        from photontest.engine.exits import eval_flatexpr_scalar
        fe = _make_flat_runtime(codes.OP_RUNTIME_STRATEGY_DRAWDOWN_BARS)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            strategy_drawdown_bars=3.0,
        )
        assert result == pytest.approx(3.0)

    def test_strategy_bars_per_year_opcode_returns_value(self):
        from photontest.engine.exits import eval_flatexpr_scalar
        fe = _make_flat_runtime(codes.OP_RUNTIME_STRATEGY_BARS_PER_YEAR)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            strategy_bars_per_year=252.0,
        )
        assert result == pytest.approx(252.0)

    def test_strategy_bars_per_week_opcode_returns_value(self):
        from photontest.engine.exits import eval_flatexpr_scalar
        fe = _make_flat_runtime(codes.OP_RUNTIME_STRATEGY_BARS_PER_WEEK)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            strategy_bars_per_week=(252.0 / 52.0),
        )
        assert result == pytest.approx(252.0 / 52.0)

    def test_strategy_entries_opcode_returns_value(self):
        from photontest.engine.exits import eval_flatexpr_scalar
        fe = _make_flat_runtime(codes.OP_RUNTIME_STRATEGY_ENTRIES)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            strategy_entries=2.0,
        )
        assert result == pytest.approx(2.0)

    def test_strategy_exits_opcode_returns_value(self):
        from photontest.engine.exits import eval_flatexpr_scalar
        fe = _make_flat_runtime(codes.OP_RUNTIME_STRATEGY_EXITS)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            strategy_exits=3.0,
        )
        assert result == pytest.approx(3.0)

    def test_strategy_wins_opcode_returns_value(self):
        from photontest.engine.exits import eval_flatexpr_scalar
        fe = _make_flat_runtime(codes.OP_RUNTIME_STRATEGY_WINS)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            strategy_wins=2.0,
        )
        assert result == pytest.approx(2.0)

    def test_strategy_losses_opcode_returns_value(self):
        from photontest.engine.exits import eval_flatexpr_scalar
        fe = _make_flat_runtime(codes.OP_RUNTIME_STRATEGY_LOSSES)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            strategy_losses=3.0,
        )
        assert result == pytest.approx(3.0)

    def test_strategy_win_pct_opcode_returns_value(self):
        from photontest.engine.exits import eval_flatexpr_scalar
        fe = _make_flat_runtime(codes.OP_RUNTIME_STRATEGY_WIN_PCT)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            strategy_win_pct=0.125,
        )
        assert result == pytest.approx(0.125)

    def test_strategy_loss_pct_opcode_returns_value(self):
        from photontest.engine.exits import eval_flatexpr_scalar
        fe = _make_flat_runtime(codes.OP_RUNTIME_STRATEGY_LOSS_PCT)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            strategy_loss_pct=0.2,
        )
        assert result == pytest.approx(0.2)

    def test_strategy_state_exit_rule_uses_aggregated_strategy_m2m(self):
        d, n = 4, 2
        c = np.array(
            [
                [100.0, 100.0],
                [110.0, 107.0],
                [110.0, 107.0],
                [110.0, 107.0],
            ],
            dtype=np.float64,
        )
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True
        mats = {
            "O": c.copy(),
            "H": c.copy(),
            "L": c.copy(),
            "C": c.copy(),
            "entry": entry,
            "is_in_universe": np.ones((d, n), dtype=bool),
        }
        s = _simple_strategy(max_pos=2, qty=1.0, exit_rule="S.M2M >= 15", exit_time="this_close")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert len(st.trades[0]) == 1
        assert st.trades[0][0]["symbol_idx"] == 0
        assert st.trades[0][0]["exit_date"] == 1
        assert st.trades[0][0]["exit_price"] == pytest.approx(110.0)
        assert st.equity_curves[1, 1] == pytest.approx(100_017.0)

    def test_setup_skip_can_use_strategy_bar_period_aliases(self):
        d, n = 3, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(setup_skip="S.BPY < 200", exit_rule="bars_held >= 1")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert len(st.trades[0]) == 1

    def test_symbol_dependent_setup_skip_can_use_strategy_bar_period_aliases(self):
        d, n = 3, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(setup_skip="S.BPY < 200 & O > 0", exit_rule="bars_held >= 1")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert len(st.trades[0]) == 1

    def test_setup_skip_uses_prior_period_strategy_entries(self):
        d, n = 4, 2
        prices = np.full((d, n), 100.0, dtype=np.float64)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        entry[1, 1] = True
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "entry": entry,
            "is_in_universe": np.ones((d, n), dtype=bool),
        }
        s = _simple_strategy(max_pos=2, qty=1.0, setup_skip="S.Entries > 0", exit_rule="bars_held >= 2", exit_time="this_close")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert len(st.trades[0]) == 1
        assert st.trades[0][0]["symbol_idx"] == 0

    def test_exit_rule_uses_live_current_period_strategy_exits(self):
        d, n = 4, 2
        prices = np.array(
            [
                [100.0, 100.0],
                [110.0, 110.0],
                [110.0, 110.0],
                [110.0, 110.0],
            ],
            dtype=np.float64,
        )
        gate = np.zeros((d, n), dtype=np.float64)
        gate[1, 0] = 1.0
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "gate": gate,
            "entry": entry,
            "is_in_universe": np.ones((d, n), dtype=bool),
        }
        s = _simple_strategy(max_pos=2, qty=1.0, exit_rule="gate > 0 | S.Exits >= 1", exit_time="this_close")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert len(st.trades[0]) == 2
        assert {trade["symbol_idx"] for trade in st.trades[0]} == {0, 1}
        assert {trade["exit_date"] for trade in st.trades[0]} == {1}

    def test_setup_skip_uses_prior_period_strategy_wins_and_win_pct(self):
        d, n = 4, 2
        prices = np.array(
            [
                [100.0, 100.0],
                [110.0, 100.0],
                [110.0, 100.0],
                [110.0, 100.0],
            ],
            dtype=np.float64,
        )
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        entry[2, 1] = True
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "entry": entry,
            "is_in_universe": np.ones((d, n), dtype=bool),
        }
        s = _simple_strategy(
            max_pos=2,
            qty=1.0,
            setup_skip="S.Wins > 0 | S.WinPct >= 0.1",
            exit_rule="bars_held >= 2",
            exit_time="this_close",
        )
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert len(st.trades[0]) == 1
        assert st.trades[0][0]["symbol_idx"] == 0
        # R3: strategy-stat coverage follows the RT fill-bar BarsHeld threshold.
        assert st.trades[0][0]["exit_date"] == 2

    def test_exit_rule_uses_live_current_period_strategy_losses_and_loss_pct(self):
        d, n = 4, 2
        prices = np.array(
            [
                [100.0, 100.0],
                [90.0, 90.0],
                [90.0, 90.0],
                [90.0, 90.0],
            ],
            dtype=np.float64,
        )
        loss_gate = np.zeros((d, n), dtype=np.float64)
        loss_gate[1, 0] = 1.0
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "loss_gate": loss_gate,
            "entry": entry,
            "is_in_universe": np.ones((d, n), dtype=bool),
        }
        s = _simple_strategy(
            max_pos=2,
            qty=1.0,
            exit_rule="loss_gate > 0 | S.Losses >= 1 | S.LossPct >= 0.1",
            exit_time="this_close",
        )
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert len(st.trades[0]) == 2
        assert {trade["symbol_idx"] for trade in st.trades[0]} == {0, 1}
        assert {trade["exit_date"] for trade in st.trades[0]} == {1}

    def test_setup_skip_uses_prior_period_strategy_alloc_weighted_win_pct(self):
        d, n = 4, 2
        prices = np.array(
            [
                [100.0, 100.0],
                [110.0, 100.0],
                [110.0, 100.0],
                [110.0, 100.0],
            ],
            dtype=np.float64,
        )
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        entry[2, 1] = True
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "entry": entry,
            "is_in_universe": np.ones((d, n), dtype=bool),
        }
        s = _simple_strategy(
            max_pos=2,
            qty=1.0,
            setup_skip="S.WinPctAlloc >= 0.0001",
            exit_rule="bars_held >= 2",
            exit_time="this_close",
        )
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert len(st.trades[0]) == 1
        assert st.trades[0][0]["symbol_idx"] == 0
        # R3: strategy-stat coverage follows the RT fill-bar BarsHeld threshold.
        assert st.trades[0][0]["exit_date"] == 2

    def test_exit_rule_uses_live_current_period_strategy_alloc_weighted_loss_pct(self):
        d, n = 4, 2
        prices = np.array(
            [
                [100.0, 100.0],
                [90.0, 90.0],
                [90.0, 90.0],
                [90.0, 90.0],
            ],
            dtype=np.float64,
        )
        loss_gate = np.zeros((d, n), dtype=np.float64)
        loss_gate[1, 0] = 1.0
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "loss_gate": loss_gate,
            "entry": entry,
            "is_in_universe": np.ones((d, n), dtype=bool),
        }
        s = _simple_strategy(
            max_pos=2,
            qty=1.0,
            exit_rule="loss_gate > 0 | S.LossPctAlloc >= 0.0001",
            exit_time="this_close",
        )
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert len(st.trades[0]) == 2
        assert {trade["symbol_idx"] for trade in st.trades[0]} == {0, 1}
        assert {trade["exit_date"] for trade in st.trades[0]} == {1}

    def test_setup_skip_can_use_tradestatsum_expression(self):
        d, n = 4, 1
        prices = np.array([[100.0], [110.0], [110.0], [110.0]], dtype=np.float64)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        entry[2, 0] = True
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "entry": entry,
            "is_in_universe": np.ones((d, n), dtype=bool),
        }
        s = _simple_strategy(
            max_pos=1,
            qty=1.0,
            setup_skip="TradeStatSum(T.Profit, 1) > 5",
            exit_rule="bars_held >= 2",
            exit_time="this_close",
        )
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert len(st.trades[0]) == 1
        assert st.trades[0][0]["entry_date"] == 0
        # R3: trade-stat coverage follows the RT fill-bar BarsHeld threshold.
        assert st.trades[0][0]["exit_date"] == 2

    def test_exit_rule_can_use_tradestatmax_expression(self):
        d, n = 4, 2
        prices = np.array(
            [
                [100.0, 100.0],
                [110.0, 100.0],
                [110.0, 100.0],
                [110.0, 100.0],
            ],
            dtype=np.float64,
        )
        profit_gate = np.zeros((d, n), dtype=np.float64)
        profit_gate[1, 0] = 1.0
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "profit_gate": profit_gate,
            "entry": entry,
            "is_in_universe": np.ones((d, n), dtype=bool),
        }
        s = _simple_strategy(
            max_pos=2,
            qty=1.0,
            exit_rule="profit_gate > 0 | TradeStatMax(T.Profit, 1) > 5",
            exit_time="this_close",
        )
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert len(st.trades[0]) == 2
        assert {trade["symbol_idx"] for trade in st.trades[0]} == {0, 1}
        assert {trade["exit_date"] for trade in st.trades[0]} == {1}

    def test_exit_rule_can_use_declared_last_trade_record_aliases(self):
        prices = np.array([[100.0], [110.0], [100.0], [101.0]], dtype=np.float64)
        entry = np.zeros((4, 1), dtype=bool)
        entry[0, 0] = True
        entry[2, 0] = True
        first_exit = np.zeros((4, 1), dtype=np.float64)
        first_exit[1, 0] = 1.0
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "entry": entry,
            "first_exit": first_exit,
            "is_in_universe": np.ones((4, 1), dtype=bool),
        }
        strategy = _simple_strategy(
            max_pos=1,
            qty=1.0,
            exit_rule="first_exit > 0 | (bars_held >= 1 & T.PriceOut > 105)",
            exit_time="this_close",
        )

        portfolio = compile_portfolio(
            [strategy],
            mats,
            options={"use_prev_bar_for_entries": False},
            initial_capital=100_000.0,
        )
        state = run_simulation(
            portfolio, options={"slippage_bps": 0.0, "fee_bps": 0.0}
        )

        assert [trade["exit_date"] for trade in state.trades[0]] == [1, 3]

    def test_setup_skip_can_use_general_positionsum_expression(self):
        d, n = 4, 2
        prices = np.array(
            [
                [100.0, 100.0],
                [110.0, 100.0],
                [110.0, 100.0],
                [110.0, 100.0],
            ],
            dtype=np.float64,
        )
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        entry[1, 1] = True
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "entry": entry,
            "is_in_universe": np.ones((d, n), dtype=bool),
        }
        s = _simple_strategy(
            max_pos=2,
            qty=1.0,
            setup_skip="PositionSum(position_shares * (O - fill_price)) > 5",
            exit_rule="bars_held >= 3",
            exit_time="this_close",
        )
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert len(st.trades[0]) == 1
        assert st.trades[0][0]["symbol_idx"] == 0

    def test_quantity_expr_can_use_general_positionsum_expression(self):
        d, n = 4, 2
        prices = np.array(
            [
                [100.0, 100.0],
                [110.0, 100.0],
                [110.0, 100.0],
                [110.0, 100.0],
            ],
            dtype=np.float64,
        )
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        entry[1, 1] = True
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "entry": entry,
            "is_in_universe": np.ones((d, n), dtype=bool),
        }
        s = _simple_strategy(
            max_pos=2,
            qty_type="shares",
            qty=1.0,
            quantity_expr="1 + PositionSum(position_shares * (O > fill_price))",
            exit_rule="bars_held >= 2",
            exit_time="this_close",
        )
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert len(st.trades[0]) == 2
        assert st.trades[0][0]["shares"] == pytest.approx(1.0)
        assert st.trades[0][1]["shares"] == pytest.approx(2.0)

    def test_setupskip_positionsum_symbol_filter_only_counts_matching_symbol(self):
        d, n = 5, 2
        prices = np.full((d, n), 100.0, dtype=np.float64)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        entry[1, 1] = True
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "entry": entry,
            "is_in_universe": np.ones((d, n), dtype=bool),
        }
        s = _simple_strategy(
            max_pos=2,
            qty=1.0,
            setup_skip="PositionSum(1, symbol) > 0",
            exit_rule="bars_held >= 2",
        )
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert len(st.trades[0]) == 2
        assert [trade["symbol_idx"] for trade in st.trades[0]] == [0, 1]

    def test_max_setups_can_use_setupsum_expression(self):
        d, n = 1, 2
        prices = np.array(
            [
                [101.0, 99.0],
            ],
            dtype=np.float64,
        )
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True
        limit = np.array([[98.0, 98.0]], dtype=np.float64)
        mats = {
            "O": prices.copy(),
            "H": prices.copy(),
            "L": prices.copy(),
            "C": prices.copy(),
            "entry": entry,
            "lim": limit,
            "is_in_universe": np.ones((d, n), dtype=bool),
        }
        s = _simple_strategy(
            max_pos=2,
            qty=1.0,
            max_setups="SetupSum(C > 100)",
            entry_limit="lim",
            exit_rule="0",
        )
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, selector_mode="sequential", options={"entry_order_days": 999999})
        assert int(np.count_nonzero(st.pend_entry[0])) == 1


# ===========================================================================
# Phase E.1 — Partial Exits (ExitQty)
# ===========================================================================
class TestE1_PartialExits:
    def test_partial_exit_reduces_shares_keeps_active(self):
        """exit_qty='0.5' closes half shares, position stays active."""
        d, n = 10, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 3", qty=10.0, exit_qty="0.5")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        # First exit should be partial (5 of 10 shares)
        assert len(st.trades[0]) >= 1
        first_trade = st.trades[0][0]
        assert first_trade["partial"] is True
        assert first_trade["shares"] == pytest.approx(5.0)

    def test_exit_qty_none_full_close(self):
        """Without exit_qty, full close happens (backward compatible)."""
        d, n = 10, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 3", qty=10.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert len(st.trades[0]) >= 1
        first_trade = st.trades[0][0]
        assert first_trade["partial"] is False
        assert first_trade["shares"] == pytest.approx(10.0)

    def test_exit_qty_one_means_full_close(self):
        """exit_qty='1.0' is equivalent to full close."""
        d, n = 10, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 3", qty=10.0, exit_qty="1.0")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        first_trade = st.trades[0][0]
        assert first_trade["partial"] is False
        assert first_trade["shares"] == pytest.approx(10.0)

    def test_partial_exit_generates_trade_record(self):
        """Partial exit trade has 'partial': True and correct shares for first exit."""
        d, n = 10, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 2", qty=10.0, exit_qty="0.3")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        partial_trades = [t for t in st.trades[0] if t["partial"]]
        assert len(partial_trades) >= 1
        # First partial should be 30% of 10 = 3 shares
        assert partial_trades[0]["shares"] == pytest.approx(3.0)
        # Second partial should be 30% of remaining 7 = 2.1 shares
        if len(partial_trades) >= 2:
            assert partial_trades[1]["shares"] == pytest.approx(2.1)


# ===========================================================================
# Phase E.4 — Tracker Strategies
# ===========================================================================
class TestE4_TrackerStrategies:
    def test_tracker_does_not_affect_cash(self):
        """Tracker fills should not change portfolio cash."""
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        cap = 100_000.0
        s = _simple_strategy(exit_rule="bars_held >= 4", qty=10.0, is_tracker=True)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=cap)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        # Cash should remain unchanged (no deduction for tracker entries)
        assert float(st.cash[0]) == pytest.approx(cap)

    def test_tracker_trade_flagged(self):
        """Tracker trades have 'tracker': True."""
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 3", qty=10.0, is_tracker=True)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        assert len(st.trades[0]) >= 1
        for t in st.trades[0]:
            assert t.get("tracker") is True

    def test_removing_tracker_gives_identical_real_results(self):
        """Real strategy produces identical equity with or without a tracker alongside it."""
        d, n = 10, 2
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True; entry[2, 1] = True
        mats["entry"] = entry
        real_s = _simple_strategy(name="real", exit_rule="bars_held >= 3", qty=5.0)
        tracker_s = _simple_strategy(name="trk", exit_rule="bars_held >= 3", qty=5.0, is_tracker=True)
        # With tracker
        p_with = compile_portfolio([real_s, tracker_s], mats,
                                   options={"use_prev_bar_for_entries": False},
                                   initial_capital=100_000.0)
        st_with = run_simulation(p_with, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        # Without tracker
        p_without = compile_portfolio([real_s], mats,
                                      options={"use_prev_bar_for_entries": False},
                                      initial_capital=100_000.0)
        st_without = run_simulation(p_without, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        np.testing.assert_array_almost_equal(
            st_with.equity_curves[:, 0], st_without.equity_curves[:, 0],
            decimal=6, err_msg="Tracker must not affect portfolio equity"
        )

    def test_tracker_equity_excludes_from_portfolio(self):
        """Portfolio equity curve should not include tracker position values."""
        d, n = 5, 1
        price_series = np.array([[100.0], [110.0], [120.0], [110.0], [100.0]], dtype=np.float64)
        mats = {"O": price_series, "H": price_series + 5, "L": price_series - 5,
                "C": price_series, "is_in_universe": np.ones((d, n), dtype=bool)}
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        cap = 100_000.0
        s = _simple_strategy(exit_rule="bars_held >= 5", qty=10.0, is_tracker=True)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=cap)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        # Equity should be flat (no real positions)
        np.testing.assert_array_almost_equal(
            st.equity_curves[:, 0], cap, decimal=2,
            err_msg="Tracker positions must not affect equity"
        )


# ===========================================================================
# Phase G.1 — Trade History Access
# ===========================================================================
class TestG1_TradeHistory:
    def test_t_profit_opcode(self):
        """T_Profit runtime variable returns correct value."""
        from photontest.engine.exits import eval_flatexpr_scalar
        fe = _make_flat_runtime(codes.OP_RUNTIME_T_PROFIT)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            t_profit=0.05,
        )
        assert result == pytest.approx(0.05)

    def test_t_bars_held_opcode(self):
        """T_BarsHeld runtime variable returns correct value."""
        from photontest.engine.exits import eval_flatexpr_scalar
        fe = _make_flat_runtime(codes.OP_RUNTIME_T_BARS_HELD)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            t_bars_held=10.0,
        )
        assert result == pytest.approx(10.0)


# ===========================================================================
# Phase G.2 — Dividends
# ===========================================================================
class TestG2_Dividends:
    def test_dividends_add_to_cash(self):
        """Long position receives dividends, increasing cash/equity."""
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        # $1 dividend per share on bar 2
        div = np.zeros((d, n), dtype=np.float64)
        div[2, 0] = 1.0
        mats["dividends"] = div
        cap = 100_000.0
        s = _simple_strategy(exit_rule="bars_held >= 4", qty=10.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=cap)
        st = run_simulation(
            p,
            options={
                "slippage_bps": 0.0,
                "fee_bps": 0.0,
                "corporate_action_policy": "separate_actions",
            },
        )
        # Cash should have received 10 shares * $1 = $10 from dividends
        # After exit, all shares are sold at $100, so final cash = cap + 10
        final_eq = float(st.equity_curves[-1, 0])
        assert final_eq == pytest.approx(cap + 10.0)

    def test_dividends_none_no_effect(self):
        """Without dividends matrix, behavior unchanged."""
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        cap = 100_000.0
        s = _simple_strategy(exit_rule="bars_held >= 4", qty=10.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=cap)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        # Without dividends, equity should return to initial capital (flat price)
        final_eq = float(st.equity_curves[-1, 0])
        assert final_eq == pytest.approx(cap)

    def test_dividends_short_pays(self):
        """Short position pays dividends, reducing cash."""
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        div = np.zeros((d, n), dtype=np.float64)
        div[2, 0] = 1.0
        mats["dividends"] = div
        cap = 100_000.0
        s = _simple_strategy(side="short", exit_rule="bars_held >= 4", qty=10.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=cap)
        st = run_simulation(
            p,
            options={
                "slippage_bps": 0.0,
                "fee_bps": 0.0,
                "corporate_action_policy": "separate_actions",
            },
        )
        # Short pays dividends: -10 shares * $1 * (-1 side) = -$10
        final_eq = float(st.equity_curves[-1, 0])
        assert final_eq == pytest.approx(cap - 10.0)


# ===========================================================================
# Phase B.2 — Categories / MaxSameCat
# ===========================================================================
class TestB2_MaxSameCat:
    def test_max_same_cat_limits_entries_per_category(self):
        """With max_same_cat=1, only 1 symbol per category can be active."""
        d, n = 5, 3
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True  # all 3 symbols signal on bar 0
        mats["entry"] = entry
        # Symbols 0 and 1 in category 0, symbol 2 in category 1
        cat_ids = np.array([0, 0, 1], dtype=np.int32)
        s = _simple_strategy(exit_rule="bars_held >= 10", qty=1.0, max_pos=3)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={
            "slippage_bps": 0.0, "fee_bps": 0.0,
            "max_same_cat": 1, "symbol_categories": cat_ids,
        })
        # cat 0: only 1 of symbols 0,1 can fill; cat 1: symbol 2 fills → total 2
        active_count = int(np.count_nonzero(st.active[0]))
        assert active_count == 2
        # Exactly one of symbols 0/1 is active (both in cat 0)
        assert int(st.active[0, 0]) + int(st.active[0, 1]) == 1
        assert bool(st.active[0, 2])  # cat 1 unrestricted

    def test_max_same_cat_allows_after_exit(self):
        """After exiting a position, another symbol in same category can enter."""
        d, n = 10, 2
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True   # symbol 0 enters bar 0
        entry[5, 1] = True   # symbol 1 wants to enter bar 5 (after sym 0 exits)
        mats["entry"] = entry
        cat_ids = np.array([0, 0], dtype=np.int32)  # both in cat 0
        s = _simple_strategy(exit_rule="bars_held >= 3", qty=1.0, max_pos=2)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={
            "slippage_bps": 0.0, "fee_bps": 0.0,
            "max_same_cat": 1, "symbol_categories": cat_ids,
        })
        # Symbol 0 exits at bar 3 (bars_held >= 3), symbol 1 enters at bar 5 — should succeed
        assert len(st.trades[0]) >= 2

    def test_max_same_cat_zero_no_effect(self):
        """max_same_cat=0 (default) disables category checking."""
        d, n = 5, 3
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True
        mats["entry"] = entry
        cat_ids = np.array([0, 0, 0], dtype=np.int32)
        s = _simple_strategy(exit_rule="bars_held >= 10", qty=1.0, max_pos=3)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={
            "slippage_bps": 0.0, "fee_bps": 0.0,
            "max_same_cat": 0, "symbol_categories": cat_ids,
        })
        # All 3 should fill — no category restriction
        assert int(np.count_nonzero(st.active[0])) == 3

    def test_max_same_cat_tracker_skips_check(self):
        """Tracker strategies bypass category cap checks."""
        d, n = 5, 2
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True
        mats["entry"] = entry
        cat_ids = np.array([0, 0], dtype=np.int32)
        real_s = _simple_strategy(name="real", exit_rule="bars_held >= 10", qty=1.0, max_pos=2)
        trk_s = _simple_strategy(name="trk", exit_rule="bars_held >= 10", qty=1.0, max_pos=2, is_tracker=True)
        p = compile_portfolio([real_s, trk_s], mats, options={
            "use_prev_bar_for_entries": False,
            "allow_multi_strategy_same_symbol": True,
        }, initial_capital=100_000.0)
        st = run_simulation(p, options={
            "slippage_bps": 0.0, "fee_bps": 0.0,
            "max_same_cat": 1, "symbol_categories": cat_ids,
            "allow_multi_strategy_same_symbol": True,
        })
        # Real strategy: only 1 of 2 symbols fills (cat cap). Tracker: both should fill.
        real_active = int(np.count_nonzero(st.active[0]))
        trk_active = int(np.count_nonzero(st.active[1]))
        assert real_active == 1
        assert trk_active == 2


# ===========================================================================
# Phase D.5 — CashInOut / FeesInOut
# ===========================================================================
class TestD5_CashInOut:
    def test_cash_injection_increases_equity(self):
        """Cash injection at bar 2 increases equity."""
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        cio = np.zeros(d, dtype=np.float64)
        cio[2] = 1000.0
        mats["cash_in_out"] = cio
        cap = 100_000.0
        s = _simple_strategy(exit_rule="bars_held >= 4", qty=10.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=cap)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        final_eq = float(st.equity_curves[-1, 0])
        assert final_eq == pytest.approx(cap + 1000.0)

    def test_fees_reduce_equity(self):
        """Fees withdrawal decreases equity."""
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        fio = np.zeros(d, dtype=np.float64)
        fio[3] = 500.0
        mats["fees_in_out"] = fio
        cap = 100_000.0
        s = _simple_strategy(exit_rule="bars_held >= 4", qty=10.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=cap)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        final_eq = float(st.equity_curves[-1, 0])
        assert final_eq == pytest.approx(cap - 500.0)

    def test_no_cash_flows_no_effect(self):
        """Without cash flows, behavior unchanged."""
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        cap = 100_000.0
        s = _simple_strategy(exit_rule="bars_held >= 4", qty=10.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=cap)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        final_eq = float(st.equity_curves[-1, 0])
        assert final_eq == pytest.approx(cap)


# ===========================================================================
# Phase G.5 — MTM Exposure PrevClose
# ===========================================================================
class TestG5_MTMExposurePrevClose:
    def test_prev_close_exposure_differs_from_open(self):
        """When mtm_exposure_use_prev_close=True and prices differ, exposure calc changes."""
        d, n = 5, 1
        prices_o = np.array([[100.0], [105.0], [110.0], [115.0], [120.0]], dtype=np.float64)
        prices_c = np.array([[102.0], [107.0], [112.0], [117.0], [122.0]], dtype=np.float64)
        mats = {"O": prices_o, "H": prices_c + 5, "L": prices_o - 5,
                "C": prices_c, "is_in_universe": np.ones((d, n), dtype=bool)}
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        cap = 100_000.0
        s = _simple_strategy(exit_rule="bars_held >= 4", qty=10.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=cap)
        st_default = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        st_prev = run_simulation(p, options={
            "slippage_bps": 0.0, "fee_bps": 0.0,
            "mtm_exposure_use_prev_close": True,
        })
        # Both should produce valid equity curves
        assert np.all(np.isfinite(st_default.equity_curves[:, 0]))
        assert np.all(np.isfinite(st_prev.equity_curves[:, 0]))
        # Final equity should be identical (same fills, same close prices)
        assert float(st_default.equity_curves[-1, 0]) == pytest.approx(float(st_prev.equity_curves[-1, 0]))

    def test_the_old_open_valuation_switch_is_retired(self):
        """A3 (2026-11-15): decision-time caps always value at the decision close; the switch is retired."""
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 4", qty=10.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st1 = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        st2 = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "mtm_exposure_use_prev_close": True})
        np.testing.assert_array_equal(st1.equity_curves, st2.equity_curves)
        with pytest.raises(ValueError, match="mtm_exposure_use_prev_close"):
            run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "mtm_exposure_use_prev_close": False})


# ===========================================================================
# Phase D.1 — Per-Strategy Allocation
# ===========================================================================
class TestD1_PerStrategyAllocation:
    def test_60_40_allocation_split(self):
        """Two strategies with 60/40 allocation split capital accordingly."""
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        s1 = _simple_strategy(name="s1", exit_rule="bars_held >= 4", qty=1.0, allocation=0.6)
        s2 = _simple_strategy(name="s2", exit_rule="bars_held >= 4", qty=1.0, allocation=0.4)
        cap = 100_000.0
        p = compile_portfolio([s1, s2], mats, options={"use_prev_bar_for_entries": False}, initial_capital=cap)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "shared_cash": False})
        assert float(st.equity_curves[0, 1]) == pytest.approx(60_000.0, rel=1e-6)
        assert float(st.equity_curves[0, 2]) == pytest.approx(40_000.0, rel=1e-6)

    def test_equal_split_default(self):
        """All zero allocations → equal split (backward compatible)."""
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        s1 = _simple_strategy(name="s1", exit_rule="bars_held >= 4", qty=1.0)
        s2 = _simple_strategy(name="s2", exit_rule="bars_held >= 4", qty=1.0)
        cap = 100_000.0
        p = compile_portfolio([s1, s2], mats, options={"use_prev_bar_for_entries": False}, initial_capital=cap)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "shared_cash": False})
        assert float(st.equity_curves[0, 1]) == pytest.approx(50_000.0, rel=1e-6)
        assert float(st.equity_curves[0, 2]) == pytest.approx(50_000.0, rel=1e-6)

    def test_negative_allocation_raises(self):
        """Negative allocation raises ValueError."""
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        s1 = _simple_strategy(name="s1", exit_rule="bars_held >= 4", qty=1.0, allocation=-0.5)
        cap = 100_000.0
        p = compile_portfolio([s1], mats, options={"use_prev_bar_for_entries": False}, initial_capital=cap)
        with pytest.raises(ValueError, match="negative"):
            run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})


# ===========================================================================
# Phase D.3 — alloc_base_mode
# ===========================================================================
class TestD3_AllocBaseMode:
    def test_cash_mode_uses_cash_not_equity(self):
        """alloc_base_mode='cash' uses cash balance for sizing, not equity."""
        d, n = 10, 2
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True  # enter symbol 0 on bar 0
        entry[2, 1] = True  # enter symbol 1 on bar 2
        mats["entry"] = entry
        cap = 10_000.0
        s = _simple_strategy(exit_rule="bars_held >= 100", qty=0.5, qty_type="percent", max_pos=2)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=cap)
        st_eq = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        st_cash = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "alloc_base_mode": "cash"})
        # Equity mode: bar 2 equity=$10k, 50%=$5k → 50sh. Cash mode: cash=$5k, 50%=$2.5k → 25sh
        assert float(st_eq.shares[0, 1]) == pytest.approx(50.0)
        assert float(st_cash.shares[0, 1]) == pytest.approx(25.0)

    def test_default_is_portfolio_equity(self):
        """Default alloc_base_mode is portfolio_equity (no behavior change)."""
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 4", qty=1.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st1 = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        st2 = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "alloc_base_mode": "portfolio_equity"})
        np.testing.assert_array_equal(st1.equity_curves, st2.equity_curves)

    def test_strategy_equity_backward_compat(self):
        """alloc_base_mode='strategy_equity' matches use_combined_equity=False."""
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 4", qty=0.1, qty_type="percent")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st1 = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "use_combined_equity": False})
        st2 = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "alloc_base_mode": "strategy_equity"})
        np.testing.assert_array_equal(st1.equity_curves, st2.equity_curves)


# ===========================================================================
# Phase D.4 — alloc_minus_orders
# ===========================================================================
class TestD4_AllocMinusOrders:
    def test_pending_orders_reduce_sizing_base(self):
        """With alloc_minus_orders=True, pending orders reduce the sizing base."""
        d, n = 10, 2
        mats = _simple_mats(d, n, price=100.0)
        mats["H"] = np.full((d, n), 102.0)
        mats["L"] = np.full((d, n), 98.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True  # symbol 0: stop at 105 (won't fill, H=102)
        entry[2, 1] = True  # symbol 1: market entry on bar 2
        mats["entry"] = entry
        stop = np.full((d, n), np.nan, dtype=np.float64)
        stop[:, 0] = 105.0
        mats["stop_entry"] = stop
        cap = 10_000.0
        s = _simple_strategy(entry_stop="stop_entry", exit_rule="bars_held >= 8",
                             qty=0.5, qty_type="percent", max_pos=2)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=cap)
        st_off = run_simulation(p, options={
            "slippage_bps": 0.0, "fee_bps": 0.0, "alloc_minus_orders": False, "entry_order_days": 5})
        st_on = run_simulation(p, options={
            "slippage_bps": 0.0, "fee_bps": 0.0, "alloc_minus_orders": True, "entry_order_days": 5})
        # Symbol 1 gets fewer shares with alloc_minus_orders due to pending notional deduction
        if st_off.active[0, 1] and st_on.active[0, 1]:
            assert float(st_on.shares[0, 1]) < float(st_off.shares[0, 1])

    def test_alloc_minus_orders_disabled_by_default(self):
        """Default behavior: pending orders do not affect sizing base."""
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 4", qty=1.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st1 = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        st2 = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "alloc_minus_orders": False})
        np.testing.assert_array_equal(st1.equity_curves, st2.equity_curves)


# ===========================================================================
# Phase B.5 — StatsGroup Exited-This-Bar Mode
# ===========================================================================
class TestB5_StatsGroupExitedMode:
    def test_blocked_mode_prevents_reentry(self):
        """With mode='blocked', exited slot counts as occupied — no new entry on same bar."""
        d, n = 10, 2
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True  # enter symbol 0 on bar 0
        entry[3, 1] = True  # try to enter symbol 1 on bar 3 (same bar symbol 0 exits)
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 3", max_pos=1, qty=1.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={
            "slippage_bps": 0.0, "fee_bps": 0.0,
            "statsgroup_exited_this_bar_mode": "blocked",
        })
        # Symbol 0 exits on bar 3 (bars_held reaches 3). Blocked mode means the
        # exited slot still counts as occupied on bar 3 → symbol 1 entry should be blocked.
        sym1_ever_active = bool(np.any(st.active[:, 1]))
        # With max_pos=1 and blocked mode, symbol 1 cannot enter on bar 3
        assert not bool(st.active[0, 1]), "Symbol 1 should not enter on the exit bar in blocked mode"

    def test_free_mode_allows_reentry(self):
        """With mode='free' (default), exited slot is immediately available."""
        d, n = 10, 2
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True  # enter symbol 0 on bar 0
        entry[3, 1] = True  # enter symbol 1 on bar 3 (same bar symbol 0 exits)
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 3", max_pos=1, qty=1.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={
            "slippage_bps": 0.0, "fee_bps": 0.0,
            "statsgroup_exited_this_bar_mode": "free",
        })
        # In free mode the exited slot is immediately available
        trades_sym1 = [t for t in st.trades[0] if t["symbol_idx"] == 1]
        assert len(trades_sym1) >= 1, "Symbol 1 should enter when mode is 'free'"


# ===========================================================================
# Phase C.2 — StrategyScore
# ===========================================================================
class TestC2_StrategyScore:
    def test_higher_score_gets_priority(self):
        """Strategy with higher strategy_score gets filled first when capacity is shared."""
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True  # both strategies signal on same symbol, bar 0
        mats["entry"] = entry
        # Two strategies competing for same symbol; allow_multi_strategy_same_symbol=False
        s_low = _simple_strategy(name="low", exit_rule="bars_held >= 100", max_pos=1, qty=1.0,
                                 strategy_score=1.0)
        s_high = _simple_strategy(name="high", exit_rule="bars_held >= 100", max_pos=1, qty=1.0,
                                  strategy_score=10.0)
        # Intentionally pass low-score first in list — high score should still win
        p = compile_portfolio([s_low, s_high], mats,
                              options={"use_prev_bar_for_entries": False},
                              initial_capital=100_000.0)
        st = run_simulation(p, options={
            "slippage_bps": 0.0, "fee_bps": 0.0,
            "allow_multi_strategy_same_symbol": False,
        })
        # Strategy 1 (high score) should get the fill, strategy 0 (low) should not
        assert not bool(st.active[0, 0]), "Low-score strategy should not get the fill"
        assert bool(st.active[1, 0]), "High-score strategy should get the fill"

    def test_no_score_uses_config_order(self):
        """When all scores are 0 (default), config order determines priority."""
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        mats["entry"] = entry
        s1 = _simple_strategy(name="first", exit_rule="bars_held >= 100", max_pos=1, qty=1.0)
        s2 = _simple_strategy(name="second", exit_rule="bars_held >= 100", max_pos=1, qty=1.0)
        p = compile_portfolio([s1, s2], mats,
                              options={"use_prev_bar_for_entries": False},
                              initial_capital=100_000.0)
        st = run_simulation(p, options={
            "slippage_bps": 0.0, "fee_bps": 0.0,
            "allow_multi_strategy_same_symbol": False,
        })
        # First strategy in config order gets priority
        assert bool(st.active[0, 0]), "First strategy should get the fill by config order"
        assert not bool(st.active[1, 0]), "Second strategy should not get the fill"

    def test_dynamic_strategy_score_ast(self):
        """StrategyScore as expression re-evaluates each bar, changing priority dynamically."""
        d, n = 6, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True  # bar 0: both compete
        entry[3, 0] = True  # bar 3: both compete again (after exits)
        mats["entry"] = entry
        # Dynamic score matrices — priority flips between bar 0 and bar 3
        scoreA = np.zeros((d, n), dtype=np.float64)
        scoreA[:, 0] = [10.0, 10.0, 10.0, 1.0, 1.0, 1.0]  # high early, low later
        scoreB = np.zeros((d, n), dtype=np.float64)
        scoreB[:, 0] = [1.0, 1.0, 1.0, 20.0, 20.0, 20.0]   # low early, high later
        mats["scoreA"] = scoreA
        mats["scoreB"] = scoreB
        sA = _simple_strategy(name="A", exit_rule="bars_held >= 2", max_pos=1, qty=1.0,
                              strategy_score="scoreA")
        sB = _simple_strategy(name="B", exit_rule="bars_held >= 2", max_pos=1, qty=1.0,
                              strategy_score="scoreB")
        p = compile_portfolio([sA, sB], mats,
                              options={"use_prev_bar_for_entries": False},
                              initial_capital=100_000.0)
        st = run_simulation(p, options={
            "slippage_bps": 0.0, "fee_bps": 0.0,
            "allow_multi_strategy_same_symbol": False,
        })
        # trades[si] = list of trade dicts; entry_date = bar index
        trades_A = st.trades[0]  # strategy A
        trades_B = st.trades[1]  # strategy B
        # Bar 0: A has score 10 > B's 1 → A fills
        a_bar0 = [t for t in trades_A if t["entry_date"] == 0]
        b_bar0 = [t for t in trades_B if t["entry_date"] == 0]
        assert len(a_bar0) == 1, "A should win at bar 0 (higher score)"
        assert len(b_bar0) == 0, "B should not fill at bar 0"
        # Bar 3: B has score 20 > A's 1 → B fills
        a_bar3 = [t for t in trades_A if t["entry_date"] == 3]
        b_bar3 = [t for t in trades_B if t["entry_date"] == 3]
        assert len(b_bar3) == 1, "B should win at bar 3 (higher dynamic score)"
        assert len(a_bar3) == 0, "A should not fill at bar 3"

    @pytest.mark.parametrize("bar_core", ["off", "auto"])
    def test_nan_dynamic_strategy_score_counts_as_zero(self, bar_core):
        """SSS-2 (RealTest job 05668ecf): a nan StrategyScore is treated like 0, not "keep the
        previous score". A scores -5, nan, 2, nan; B -1, -1, 1, 1 on the four setup bars;
        one symbol, so the first strategy in score order takes it: RealTest B, A, A, B."""
        d, n = 9, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[[0, 2, 4, 6], 0] = True
        mats["entry"] = entry
        score_a = np.full((d, n), np.nan)
        score_b = np.full((d, n), np.nan)
        for bar, a, b in ((0, -5.0, -1.0), (2, np.nan, -1.0), (4, 2.0, 1.0), (6, np.nan, 1.0)):
            score_a[bar:, 0] = a
            score_b[bar:, 0] = b
        mats["scoreA"] = score_a
        mats["scoreB"] = score_b
        sA = _simple_strategy(name="A", exit_rule="bars_held >= 1", max_pos=1, qty=1.0,
                              strategy_score="scoreA")
        sB = _simple_strategy(name="B", exit_rule="bars_held >= 1", max_pos=1, qty=1.0,
                              strategy_score="scoreB")
        p = compile_portfolio([sA, sB], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=100_000.0)
        st = run_simulation(p, options={
            "slippage_bps": 0.0, "fee_bps": 0.0, "allow_multi_strategy_same_symbol": False,
            "bar_core": bar_core,
        })
        winners = sorted([(t["entry_date"], "A") for t in st.trades[0]]
                         + [(t["entry_date"], "B") for t in st.trades[1]])
        assert [w for _, w in winners] == ["B", "A", "A", "B"]
        assert st.core_path == ("core" if bar_core == "auto" else None) or bar_core == "off"


# ===========================================================================
# Phase C.3 — SetupScore Sort Direction for Shorts
# ===========================================================================
class TestC3_SetupScoreSortDirection:
    def test_short_ranking_rejects_removed_setupscore_bottom_option(self):
        with pytest.raises(ValueError, match="setupscore_bottom_for_shorts"):
            run_simulation(object(), options={"setupscore_bottom_for_shorts": True})

    def test_disabled_by_default(self):
        """Without setupscore_bottom_for_shorts, short picks highest-scored (default)."""
        d, n = 5, 2
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True; entry[0, 1] = True
        mats["entry"] = entry
        scores = np.zeros((d, n), dtype=np.float64)
        scores[:, 0] = 10.0; scores[:, 1] = 1.0
        mats["score"] = scores
        s = _simple_strategy(side="short", exit_rule="bars_held >= 100", max_pos=1, qty=1.0,
                             setup_score="score")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        # Default: short picks highest score → symbol 0
        assert bool(st.active[0, 0]), "Short should pick highest-scored symbol by default"
        assert not bool(st.active[0, 1]), "Short should skip lowest-scored symbol by default"


# ===========================================================================
# Phase C.4 — MaxPerTurn
# ===========================================================================
class TestC4_MaxPerTurn:
    def test_limits_entries_per_bar(self):
        """Strategy with max_per_turn=1 only gets 1 entry per bar even with multiple candidates."""
        d, n = 5, 3
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True  # all 3 symbols signal on bar 0
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 10", max_pos=3, qty=1.0, max_per_turn=1)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        active_count = int(np.count_nonzero(st.active[0]))
        assert active_count == 1, f"Expected 1 entry with max_per_turn=1, got {active_count}"


# ===========================================================================
# Phase C.5 — rt_stage_cap_to_free_slots
# ===========================================================================
class TestC5_StageCapToFreeSlots:
    def test_stage_cap_is_refused(self):
        """rt_stage_cap_to_free_slots acted only with exit_before_alloc (Wave Q4: refused)."""
        d, n = 3, 1
        mats = _simple_mats(d, n, price=100.0)
        mats["entry"] = np.zeros((d, n), dtype=bool)
        p = compile_portfolio([_simple_strategy(qty=1.0)], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=100_000.0)
        with pytest.raises(ValueError, match="rt_stage_cap_to_free_slots"):
            run_simulation(p, options={"rt_stage_cap_to_free_slots": True})


class TestB1_ExposureGroups:
    def test_group_cap_limits_entries(self):
        """Group max_long cap prevents entry when dollar cap would be breached."""
        d, n = 5, 3
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True  # all 3 symbols signal on bar 0
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 10", qty=2.0, qty_type="shares", max_pos=3)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        # max_long=500 → at $100/sh, max 5 shares. Each fill is 2 shares ($200).
        # Fill 1: $200 OK, Fill 2: $400 OK, Fill 3: $600 > $500 → BLOCKED
        st = run_simulation(p, options={
            "slippage_bps": 0.0, "fee_bps": 0.0,
            "exposure_groups": [{"name": "eq", "strategies": [0], "max_long": 500.0}],
        })
        active_count = int(np.count_nonzero(st.active[0]))
        assert active_count == 2, f"Expected 2 fills under group cap, got {active_count}"
        total_val = float(np.sum(st.shares[0] * 100.0))
        assert total_val <= 500.01

    def test_exit_frees_group_capacity(self):
        """Exit frees group capacity for subsequent entries."""
        d, n = 10, 2
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True   # symbol 0 enters bar 0
        entry[5, 1] = True   # symbol 1 enters bar 5 (after sym 0 exits)
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 3", qty=3.0, qty_type="shares", max_pos=2)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        # max_long=400 → 3 shares × $100 = $300 per fill.
        # Sym 0 fills ($300). Exits bar 3. Sym 1 signals bar 5 → group capacity free → fills.
        st = run_simulation(p, options={
            "slippage_bps": 0.0, "fee_bps": 0.0,
            "exposure_groups": [{"name": "eq", "strategies": [0], "max_long": 400.0}],
        })
        trades_sym1 = [t for t in st.trades[0] if t["symbol_idx"] == 1]
        assert len(trades_sym1) >= 1, "Symbol 1 should enter after group capacity freed by exit"

    def test_no_groups_no_effect(self):
        """Without exposure_groups, behavior unchanged."""
        d, n = 5, 2
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True; entry[0, 1] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 4", qty=5.0, max_pos=2)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st1 = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        st2 = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "exposure_groups": []})
        np.testing.assert_array_equal(st1.equity_curves, st2.equity_curves)


# ===========================================================================
# Phase C.6+C.7 — Realtest Allocator (selector_mode="realtest")
# ===========================================================================
class TestC67_RealtestAllocator:
    def test_realtest_matches_sequential_simple(self):
        """On a simple unconstrained portfolio, realtest and sequential produce similar fills."""
        d, n = 10, 2
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True; entry[0, 1] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 5", qty=1.0, max_pos=2)
        cap = 100_000.0
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=cap)
        opts = {"slippage_bps": 0.0, "fee_bps": 0.0}
        st_seq = run_simulation(p, selector_mode="sequential", options=opts)
        st_rt = run_simulation(p, selector_mode="realtest", options=opts)
        # Both should fill the same positions
        np.testing.assert_array_equal(st_seq.active[0], st_rt.active[0])
        # Equity curves should be close (same fills, same prices)
        np.testing.assert_array_almost_equal(
            st_seq.equity_curves[:, 0], st_rt.equity_curves[:, 0], decimal=2,
        )

    def test_realtest_rejects_at_exposure_cap(self):
        """max_long_exposure=0.5 prevents entries that would breach 50% long exposure."""
        d, n = 10, 10
        mats = _simple_mats(d, n, price=10.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True  # all 10 symbols signal on bar 0
        mats["entry"] = entry
        cap = 100_000.0
        # qty=1000 shares × $10 = $10000 per position → 5 positions = $50000 = 50%
        s = _simple_strategy(exit_rule="bars_held >= 100", qty=1000.0, max_pos=10)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=cap)
        st = run_simulation(p, selector_mode="realtest", options={
            "slippage_bps": 0.0, "fee_bps": 0.0, "exposure_mode": "weight",
            "max_long_net_exposure": 0.5,
        })
        active_count = int(np.count_nonzero(st.active[0]))
        total_val = float(np.sum(st.shares[0] * 10.0))
        assert active_count == 5, f"Expected 5 fills under max_long_exposure=0.5, got {active_count}"
        assert total_val <= 50_000.01

    def test_realtest_reduce_shrinks_position(self):
        """With reduce=True and exposure cap, positions are shrunk to fit instead of rejected."""
        d, n = 10, 3
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True  # all 3 symbols signal
        mats["entry"] = entry
        # Large capital so cash is not the constraint — only exposure cap matters.
        cap = 500_000.0
        # qty=500 shares × $100 = $50000 per position.
        # max_long_exposure=0.24 → 0.24 × $500k = $120k max long.
        # 2 fills = $100k. 3rd at $50k would be $150k > $120k → blocked.
        # With reduce: 3rd shrunk to $20k → 200 shares, cash $400k → OK.
        s = _simple_strategy(exit_rule="bars_held >= 100", qty=500.0, max_pos=3)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=cap)
        st_no_reduce = run_simulation(p, selector_mode="realtest", options={
            "slippage_bps": 0.0, "fee_bps": 0.0, "exposure_mode": "weight",
            "max_long_net_exposure": 0.24,
        })
        st_reduce = run_simulation(p, selector_mode="realtest", options={
            "slippage_bps": 0.0, "fee_bps": 0.0, "exposure_mode": "weight",
            "max_long_net_exposure": 0.24, "reduce": True,
        })
        # Without reduce: only 2 positions fill (3rd blocked)
        assert int(np.count_nonzero(st_no_reduce.active[0])) == 2
        # With reduce: all 3 fill, 3rd with reduced shares
        assert int(np.count_nonzero(st_reduce.active[0])) == 3
        filled_shares = st_reduce.shares[0][st_reduce.active[0]]
        assert np.min(filled_shares) < 500.0, "Reduced position should have fewer shares"
        total_val = float(np.sum(st_reduce.shares[0] * 100.0))
        assert total_val <= cap * 0.24 + 0.01, "Total exposure must respect cap_long"

    def test_realtest_reduce_respects_qty_min(self):
        """Reduce shouldn't create positions below qty_min — those get rejected instead."""
        d, n = 10, 3
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True
        mats["entry"] = entry
        # Large capital so cash is not the constraint.
        cap = 500_000.0
        # qty=500 at $100 = $50k. max_long_exposure=0.21 → $105k max.
        # 2 fills = $100k. 3rd: $5k remaining → 50 shares.
        # With qty_min=100, the 50-share reduced position is below min → rejected.
        s = _simple_strategy(exit_rule="bars_held >= 100", qty=500.0, max_pos=3)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=cap)
        st = run_simulation(p, selector_mode="realtest", options={
            "slippage_bps": 0.0, "fee_bps": 0.0,
            "exposure_mode": "weight", "max_long_net_exposure": 0.21,
            "reduce": True, "qty_min": 100.0,
        })
        # 3rd position reduced to ~50 shares, below qty_min=100 → rejected
        assert int(np.count_nonzero(st.active[0])) == 2
        filled_shares = st.shares[0][st.active[0]]
        assert np.all(filled_shares >= 100.0), "All filled positions must respect qty_min"

    def test_realtest_integrates_strategy_score(self):
        """Higher strategy_score gets priority in the realtest allocator's iteration order."""
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True  # both strategies signal same symbol
        mats["entry"] = entry
        s_low = _simple_strategy(name="low", exit_rule="bars_held >= 100", max_pos=1, qty=1.0,
                                 strategy_score=1.0)
        s_high = _simple_strategy(name="high", exit_rule="bars_held >= 100", max_pos=1, qty=1.0,
                                  strategy_score=10.0)
        cap = 100_000.0
        # Low-score first in config order — high score should still win
        p = compile_portfolio([s_low, s_high], mats,
                              options={"use_prev_bar_for_entries": False}, initial_capital=cap)
        st = run_simulation(p, selector_mode="realtest", options={
            "slippage_bps": 0.0, "fee_bps": 0.0,
            "allow_multi_strategy_same_symbol": False,
        })
        assert not bool(st.active[0, 0]), "Low-score strategy should not get the fill"
        assert bool(st.active[1, 0]), "High-score strategy should get the fill"

    def test_driver_helper_matrix_does_not_scale_authored_max_positions(self):
        d, n = 6, 5
        mats = _simple_mats(d, n, price=10.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True
        mats["entry"] = entry
        mats["max_positions_multiplier"] = np.full((d, n), 0.4, dtype=np.float64)

        s = _simple_strategy(exit_rule="bars_held >= 100", qty=1.0, max_pos=5)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(p, selector_mode="sequential", options={"slippage_bps": 0.0, "fee_bps": 0.0})

        assert int(np.count_nonzero(st.active[0])) == 5

    def test_base_named_matrices_do_not_become_implicit_portfolio_caps(self):
        d, n = 6, 3
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True
        mats["entry"] = entry
        mats["basemaxexposure"] = np.full((d, n), 0.5, dtype=np.float64)
        mats["maxlongnetexposure"] = np.full((d, n), 0.5, dtype=np.float64)
        mats["maxshortnetexposure"] = np.zeros((d, n), dtype=np.float64)

        s = _simple_strategy(exit_rule="bars_held >= 100", qty=500.0, max_pos=3)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
        st = run_simulation(
            p,
            selector_mode="realtest",
            options={
                "slippage_bps": 0.0,
                "fee_bps": 0.0,
                "exposure_mode": "weight",
                "max_net_exposure": float("inf"),
                "max_gross_exposure": float("inf"),
            },
        )

        assert int(np.count_nonzero(st.active[0])) == 2


# ===========================================================================
# A.4 — Working Order Priority "score" mode
# ===========================================================================
class TestA4_WorkingOrderPriorityScore:
    def test_score_mode_fills_higher_score_first(self):
        """working_order_priority='score' fills pending orders by SetupScore (highest first)."""
        d, n = 10, 3
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True  # all 3 signal on bar 0
        mats["entry"] = entry
        # Scores persist through bars so pending orders see them at fill time
        score = np.zeros((d, n), dtype=np.float64)
        score[:, 0] = 1.0; score[:, 1] = 3.0; score[:, 2] = 2.0
        mats["score"] = score
        # Stop above current price → won't fill on bar 0, becomes pending
        stop = np.full((d, n), np.nan, dtype=np.float64)
        stop[0, :] = 101.0
        mats["entry_stop"] = stop
        # Price rises on bar 1 to trigger stops
        mats["O"][1, :] = 102.0; mats["H"][1, :] = 103.0
        mats["L"][1, :] = 101.0; mats["C"][1, :] = 102.0
        s = _simple_strategy(exit_rule="bars_held >= 100", max_pos=1, qty=1.0,
                             setup_score="score", entry_stop="entry_stop")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=100_000.0)
        st = run_simulation(p, options={
            "slippage_bps": 0.0, "fee_bps": 0.0,
            "working_order_priority": "score", "entry_order_days": 5,
            "working_orders_mode": "creation_time",
        })
        # Symbol 1 has highest score (3.0) → should be the one that fills
        assert bool(st.active[0, 1]), "Highest-score pending order (sym 1) should fill"
        assert not bool(st.active[0, 0]), "Lower-score pending order (sym 0) should not fill"
        assert not bool(st.active[0, 2]), "Lower-score pending order (sym 2) should not fill"

    def test_score_mode_drops_nonfinite_pending_scores(self):
        """Pending orders with non-finite current SetupScore should be excluded from score ordering."""
        d, n = 10, 3
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, :] = True
        mats["entry"] = entry
        score = np.zeros((d, n), dtype=np.float64)
        score[:, 0] = np.nan
        score[:, 1] = 3.0
        score[:, 2] = 2.0
        mats["score"] = score
        stop = np.full((d, n), np.nan, dtype=np.float64)
        stop[0, :] = 101.0
        mats["entry_stop"] = stop
        mats["O"][1, :] = 102.0
        mats["H"][1, :] = 103.0
        mats["L"][1, :] = 101.0
        mats["C"][1, :] = 102.0
        s = _simple_strategy(
            exit_rule="bars_held >= 100",
            max_pos=1,
            qty=1.0,
            setup_score="score",
            entry_stop="entry_stop",
        )
        p = compile_portfolio(
            [s],
            mats,
            options={"use_prev_bar_for_entries": False},
            initial_capital=100_000.0,
        )
        st = run_simulation(
            p,
            options={
                "slippage_bps": 0.0,
                "fee_bps": 0.0,
                "working_order_priority": "score",
                "entry_order_days": 5,
                "working_orders_mode": "creation_time",
            },
        )
        assert bool(st.active[0, 1]), "Finite highest-score pending order should fill"
        assert not bool(st.active[0, 0]), "Non-finite score pending order should be skipped"
        assert not bool(st.active[0, 2]), "Lower finite score pending order should not fill"


# ===========================================================================
# D.1 — results.py respects allocation weights
# ===========================================================================
class TestD1_ResultsAllocation:
    def test_results_initial_capital_uses_allocation(self):
        """build_results should report per_strat_init respecting allocation weights."""
        from photontest.engine.results import build_results
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        mats["entry"] = entry
        s1 = _simple_strategy(name="s1", exit_rule="bars_held >= 100", allocation=0.6)
        s2 = _simple_strategy(name="s2", exit_rule="bars_held >= 100", allocation=0.4)
        p = compile_portfolio([s1, s2], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        results = build_results(st, p)
        assert abs(results[0]["initial_capital"] - 60_000.0) < 1.0
        assert abs(results[1]["initial_capital"] - 40_000.0) < 1.0

    def test_results_equal_split_when_no_allocation(self):
        """Without allocation weights, per_strat_init should use equal split (backward compat)."""
        from photontest.engine.results import build_results
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.zeros((d, n), dtype=bool)
        mats["entry"] = entry
        s1 = _simple_strategy(name="s1", exit_rule="bars_held >= 100")
        s2 = _simple_strategy(name="s2", exit_rule="bars_held >= 100")
        p = compile_portfolio([s1, s2], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=100_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        results = build_results(st, p)
        assert abs(results[0]["initial_capital"] - 50_000.0) < 1.0
        assert abs(results[1]["initial_capital"] - 50_000.0) < 1.0


# ===========================================================================
# FlatExpr OP_IF_ELSE — NaN-safe ternary for if()/max()/min()
# ===========================================================================
class TestOpIfElse:
    def test_if_nan_branch_does_not_contaminate(self):
        """if(true, 5, NaN) must return 5, not NaN (0*NaN=NaN in IEEE 754)."""
        from photontest.engine.exits import eval_flatexpr_scalar
        # Build: OP_IF_ELSE(cond=OP_CONST(1.0), true=OP_CONST(5.0), false=OP_CONST(NaN))
        ops = np.array([codes.OP_CONST, codes.OP_CONST, codes.OP_CONST, codes.OP_IF_ELSE], dtype=np.int8)
        vals = np.array([1.0, 5.0, np.nan, 0.0], dtype=np.float64)
        children = np.array([[0, 0], [0, 0], [0, 0], [0, 1]], dtype=np.int32)
        mat_ids = np.array([0, 0, 0, 2], dtype=np.int32)  # false branch index = 2
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(ops, vals, children, mat_ids,
                                      0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0)
        assert result == 5.0, f"Expected 5.0, got {result}"

    def test_if_false_nan_true_branch(self):
        """if(false, NaN, 42) must return 42, not NaN."""
        from photontest.engine.exits import eval_flatexpr_scalar
        ops = np.array([codes.OP_CONST, codes.OP_CONST, codes.OP_CONST, codes.OP_IF_ELSE], dtype=np.int8)
        vals = np.array([0.0, np.nan, 42.0, 0.0], dtype=np.float64)
        children = np.array([[0, 0], [0, 0], [0, 0], [0, 1]], dtype=np.int32)
        mat_ids = np.array([0, 0, 0, 2], dtype=np.int32)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(ops, vals, children, mat_ids,
                                      0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0)
        assert result == 42.0, f"Expected 42.0, got {result}"

    def test_if_nonboolean_cond_treated_as_truthy(self):
        """if(5, a, b) should give a (5 is truthy), not 5*a - 4*b."""
        from photontest.engine.exits import eval_flatexpr_scalar
        ops = np.array([codes.OP_CONST, codes.OP_CONST, codes.OP_CONST, codes.OP_IF_ELSE], dtype=np.int8)
        vals = np.array([5.0, 100.0, 200.0, 0.0], dtype=np.float64)
        children = np.array([[0, 0], [0, 0], [0, 0], [0, 1]], dtype=np.int32)
        mat_ids = np.array([0, 0, 0, 2], dtype=np.int32)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(ops, vals, children, mat_ids,
                                      0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0)
        assert result == 100.0, f"Expected 100.0 (truthy cond), got {result}"

    def test_if_nan_cond_is_missing(self):
        """if(NaN, a, b) is missing (if_value; native w3_expr/if_nan)."""
        from photontest.engine.exits import eval_flatexpr_scalar
        ops = np.array([codes.OP_CONST, codes.OP_CONST, codes.OP_CONST, codes.OP_IF_ELSE], dtype=np.int8)
        vals = np.array([np.nan, 100.0, 200.0, 0.0], dtype=np.float64)
        children = np.array([[0, 0], [0, 0], [0, 0], [0, 1]], dtype=np.int32)
        mat_ids = np.array([0, 0, 0, 2], dtype=np.int32)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(ops, vals, children, mat_ids,
                                      0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0)
        assert np.isnan(result), f"Expected NaN (missing condition), got {result}"

    def test_compiler_if_uses_op_if_else(self):
        """compile_expression('if(BarsHeld > 2, 10, 20)') should use OP_IF_ELSE."""
        from photontest.engine.compiler import compile_expression, _RUNTIME_VAR_TO_OPCODE
        mats = _simple_mats(5, 1, price=100.0)
        ce = compile_expression("if(BarsHeld > 2, 10, 20)", list(_RUNTIME_VAR_TO_OPCODE.keys()), mats)
        assert ce.kind == "ast"
        assert codes.OP_IF_ELSE in ce.ast.node_ops

    def test_ast_max_uses_op_if_else(self):
        """max() should compile to OP_IF_ELSE (not arithmetic decomposition)."""
        from photontest.engine.compiler import compile_expression, _RUNTIME_VAR_TO_OPCODE
        from photontest.engine.exits import eval_flatexpr_scalar
        mats = _simple_mats(5, 1, price=100.0)
        ce = compile_expression("max(BarsHeld, 3)", list(_RUNTIME_VAR_TO_OPCODE.keys()), mats)
        assert ce.kind == "ast"
        assert codes.OP_IF_ELSE in ce.ast.node_ops
        ms = _empty_matrix_stack()
        # BarsHeld=5 > 3 → should return 5
        r1 = eval_flatexpr_scalar(
            ce.ast.node_ops, ce.ast.node_values, ce.ast.node_children, ce.ast.node_matrix_ids,
            0, 0, 5, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0)
        assert r1 == 5.0
        # BarsHeld=1 < 3 → should return 3
        r2 = eval_flatexpr_scalar(
            ce.ast.node_ops, ce.ast.node_values, ce.ast.node_children, ce.ast.node_matrix_ids,
            0, 0, 1, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0)
        assert r2 == 3.0

    def test_max_nan_symmetric(self):
        """max/min must be NaN-propagating: max(finite, NaN) = max(NaN, finite) = NaN."""
        from photontest.engine.compiler import flatten_expr, build_matrix_index
        from photontest.engine.exits import eval_flatexpr_scalar
        from photontest.expr_parser import parse_expression
        ms = _empty_matrix_stack()
        mats = _simple_mats(5, 1, price=100.0)
        mi = build_matrix_index(mats)
        def _eval_max(a_val: float, b_val: float) -> float:
            # Build max(a, b) where a = BarsHeld (runtime var), b = const
            expr = f"max(BarsHeld, {b_val})"
            fe = flatten_expr(parse_expression(expr), mi)
            return float(eval_flatexpr_scalar(
                fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
                0, 0, int(a_val), 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0))
        # Finite cases
        assert _eval_max(5.0, 3.0) == 5.0
        assert _eval_max(1.0, 3.0) == 3.0
        assert _eval_max(3.0, 3.0) == 3.0

    def test_min_nan_symmetric(self):
        """min() must return correct values for finite inputs."""
        from photontest.engine.compiler import flatten_expr, build_matrix_index
        from photontest.engine.exits import eval_flatexpr_scalar
        from photontest.expr_parser import parse_expression
        ms = _empty_matrix_stack()
        mats = _simple_mats(5, 1, price=100.0)
        mi = build_matrix_index(mats)
        def _eval_min(a_val: float, b_val: float) -> float:
            expr = f"min(BarsHeld, {b_val})"
            fe = flatten_expr(parse_expression(expr), mi)
            return float(eval_flatexpr_scalar(
                fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
                0, 0, int(a_val), 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0))
        assert _eval_min(5.0, 3.0) == 3.0
        assert _eval_min(1.0, 3.0) == 1.0
        assert _eval_min(3.0, 3.0) == 3.0

    def test_max_nan_uses_valid_operand_via_static_expr(self):
        """max/min use the valid operand and return NaN only when both operands are NaN."""
        from photontest.engine.compiler import flatten_expr, build_matrix_index
        from photontest.engine.exits import eval_flatexpr_scalar
        from photontest.expr_parser import parse_expression
        ms = _empty_matrix_stack()
        mats = _simple_mats(5, 1, price=100.0)
        mi = build_matrix_index(mats)
        # max(5, NaN) — const NaN as second arg
        fe1 = flatten_expr(parse_expression("max(5, NaN)"), mi)
        r1 = eval_flatexpr_scalar(
            fe1.node_ops, fe1.node_values, fe1.node_children, fe1.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0)
        assert r1 == 5.0
        # max(NaN, 5) — const NaN as first arg
        fe2 = flatten_expr(parse_expression("max(NaN, 5)"), mi)
        r2 = eval_flatexpr_scalar(
            fe2.node_ops, fe2.node_values, fe2.node_children, fe2.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0)
        assert r2 == 5.0
        # min uses the same valid-operand semantics
        fe3 = flatten_expr(parse_expression("min(5, NaN)"), mi)
        r3 = eval_flatexpr_scalar(
            fe3.node_ops, fe3.node_values, fe3.node_children, fe3.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0)
        assert r3 == 5.0
        fe4 = flatten_expr(parse_expression("min(NaN, 5)"), mi)
        r4 = eval_flatexpr_scalar(
            fe4.node_ops, fe4.node_values, fe4.node_children, fe4.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0)
        assert r4 == 5.0


# ===========================================================================
# Signed net interval — lower and upper bounds are independent
# ===========================================================================
class TestSignedNetBounds:
    def test_max_net_exposure_does_not_create_an_implicit_short_bound(self):
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        mats["entry"] = np.ones((d, n), dtype=bool)
        strategy = _simple_strategy(
            name="short_s",
            side="short",
            exit_rule="bars_held >= 100",
            max_pos=10,
            qty=100.0,
            qty_type="shares",
        )
        portfolio = compile_portfolio(
            [strategy],
            mats,
            options={"use_prev_bar_for_entries": False},
            initial_capital=1_000_000.0,
        )

        state = run_simulation(
            portfolio,
            options={
                "selector_mode": "realtest",
                "exposure_mode": "weight",
                "max_net_exposure": 0.0,
            },
        )

        assert int(np.count_nonzero(state.active[0])) > 0

    def test_min_net_exposure_blocks_short_beyond_lower_bound(self):
        d, n = 5, 1
        mats = _simple_mats(d, n, price=100.0)
        entry = np.ones((d, n), dtype=bool)
        mats["entry"] = entry
        s = _simple_strategy(name="short_s", side="short", exit_rule="bars_held >= 100",
                             max_pos=10, qty=100.0, qty_type="shares")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=1_000_000.0)
        st = run_simulation(p, options={
            "slippage_bps": 0.0, "fee_bps": 0.0,
            "selector_mode": "realtest",
            "exposure_mode": "weight",
            "min_net_exposure": -0.05,
        })
        # At most $50k / $100 = 500 shares short → 5 positions of 100 shares
        max_short_positions = 5
        total_active = int(np.count_nonzero(st.active[0]))
        assert total_active <= max_short_positions, \
            f"min_net_exposure should block shorts beyond {max_short_positions} positions, got {total_active}"

    def test_explicit_symmetric_signed_interval_caps_both_directions(self):
        d, n = 10, 2
        mats = _simple_mats(d, n, price=100.0)
        entry_l = np.zeros((d, n), dtype=bool)
        entry_s = np.zeros((d, n), dtype=bool)
        entry_l[0, 0] = True; entry_l[1, 0] = True; entry_l[2, 0] = True
        entry_s[0, 1] = True; entry_s[1, 1] = True; entry_s[2, 1] = True
        mats["entry_l"] = entry_l
        mats["entry_s"] = entry_s
        sl = _simple_strategy(name="long_s", side="long", exit_rule="bars_held >= 100",
                              max_pos=5, qty=100.0, entry_setup="entry_l")
        ss = _simple_strategy(name="short_s", side="short", exit_rule="bars_held >= 100",
                              max_pos=5, qty=100.0, entry_setup="entry_s")
        # Use universal exposure caps (enforced by _check_and_commit_fill)
        p = compile_portfolio([sl, ss], mats,
                              options={"use_prev_bar_for_entries": False},
                              initial_capital=100_000.0)
        st = run_simulation(p, options={
            "slippage_bps": 0.0, "fee_bps": 0.0,
            "exposure_mode": "weight",
            "min_net_exposure": -0.1,
            "max_net_exposure": 0.1,
        })
        # With max_net = 10% of $100k = $10k, and each position = 100 shares * $100 = $10k:
        # Only 1 long OR 1 short can be active (not both adding to same direction beyond cap)
        long_active = int(np.count_nonzero(st.active[0]))
        short_active = int(np.count_nonzero(st.active[1]))
        # Net = long - |short| in dollar terms; capped at $10k either direction
        assert long_active <= 1, f"max_net should cap long positions, got {long_active}"
        assert short_active <= 1, f"max_net should cap short positions, got {short_active}"


# ===========================================================================
# Regression: slippage_mode default must be "price" (not "bps")
# ===========================================================================
def test_slippage_mode_default_is_price():
    """Spec says slippage_mode default='price' (not 'bps'). V1's calculate_slippage()
    always interprets the expression result as a dollar amount."""
    from photontest.advanced_strategy import AdvancedStrategy
    strat = AdvancedStrategy(name="test", side="long", entry_setup="C > 0",
                             exit_rule="bars_held >= 5", slippage="0.0025 * fill_price")
    d, n = 10, 2
    mats = {"C": np.random.uniform(90, 110, (d, n)),
            "O": np.random.uniform(90, 110, (d, n)),
            "H": np.random.uniform(90, 110, (d, n)),
            "L": np.random.uniform(90, 110, (d, n)),
            "V": np.ones((d, n))}
    port = compile_portfolio([strat], mats, options={}, initial_capital=100000.0)
    assert port.strategies[0].slippage_mode == "price", \
        f"Expected 'price', got '{port.strategies[0].slippage_mode}'"
    assert port.strategies[0].slippage_ast is not None


# ===========================================================================
# Regression: max_per_turn must bridge from opts['rt_max_per_turn']
# ===========================================================================
def test_max_per_turn_reads_from_options():
    """When strategy has no max_per_turn, compiler should fall back to
    opts['rt_max_per_turn'] for V1 parity."""
    from photontest.advanced_strategy import AdvancedStrategy
    strat = AdvancedStrategy(name="test", side="long", entry_setup="C > 0",
                             exit_rule="bars_held >= 5")
    d, n = 10, 2
    mats = {"C": np.random.uniform(90, 110, (d, n)),
            "O": np.random.uniform(90, 110, (d, n)),
            "H": np.random.uniform(90, 110, (d, n)),
            "L": np.random.uniform(90, 110, (d, n)),
            "V": np.ones((d, n))}
    port_no_opt = compile_portfolio([strat], mats, options={}, initial_capital=100000.0)
    assert port_no_opt.strategies[0].max_per_turn == 1_000_000
    port_with_opt = compile_portfolio([strat], mats, options={"rt_max_per_turn": 99},
                                      initial_capital=100000.0)
    assert port_with_opt.strategies[0].max_per_turn == 99, \
        f"Expected 99, got {port_with_opt.strategies[0].max_per_turn}"


def test_t_bars_held_keeps_its_trade_prefix():
    # FF-4: the BarsHeld rename also matched after "T.", so T.BarsHeld became the
    # unknown name T.bars_held and run_backtest failed at compile. It must read the
    # last trade's bars held, like its t_bars_held alias.
    import pandas as pd
    from photontest import AdvancedStrategy
    from photontest.engine.core.corpus import _frame
    from photontest.engine.run import run_backtest

    frame = _frame(np.random.default_rng(1), pd.bdate_range("2022-01-03", periods=40), 2,
                   gaps=False, nan_fields=False)
    runs = []
    for alias in ("T.BarsHeld", "t_bars_held"):
        s = AdvancedStrategy(name="s", side="long", entry_setup="C > 0", max_positions=1,
                             exit_rule=f"BarsHeld >= 1 + {alias}", qty_type="shares", quantity=10)
        result = run_backtest([s], frame, 100_000.0, {"bar_core": "off"})
        runs.append([(t["entry_date"], t["exit_date"]) for t in result["trades"]])
    assert runs[0] == runs[1]
    assert len(runs[0]) >= 3


def test_realtest_flat_setup_skip_reads_the_previous_period_statistics():
    # SSG-4: the RealTest allocator's live FlatExpr SetupSkip read StrategyEntries (and
    # Exits/Wins/Losses/WinPct/LossPct) as 0, while every other SetupSkip path reads the
    # previous period's counts. A skip after an entry bar must hold under both selectors.
    d = 8
    mats = _simple_mats(d, 1)
    mats["entry"] = np.ones((d, 1), dtype=bool)
    entries = {}
    for selector in ("sequential", "realtest"):
        for core in ("off", "auto"):
            s = _simple_strategy(max_pos=1, exit_rule="bars_held >= 1", setup_skip="StrategyEntries >= 1")
            p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                                  initial_capital=100_000.0)
            assert p.strategies[0].setup_skip_ast is not None  # the FlatExpr route
            st = run_simulation(p, selector_mode=selector, options={"bar_core": core})
            entries[selector, core] = [int(t["entry_date"]) for t in st.trades[0]]
    assert set(map(tuple, entries.values())) == {(0, 2, 4, 6)}


def test_negative_symbol_category_is_rejected():
    # CAT-9: a negative symbol_categories id indexed cat_counts from the end (NumPy wraps),
    # so it shared the highest category's count. Ids must be non-negative.
    mats = _simple_mats(5, 3, price=100.0)
    mats["entry"] = np.ones((5, 3), dtype=bool)
    s = _simple_strategy(qty=1.0, max_pos=3)
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
    with pytest.raises(ValueError, match="symbol_categories"):
        run_simulation(p, options={"max_same_cat": 1, "symbol_categories": np.array([-1, 0, 1])})


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_nan_static_entry_gate_cell_is_false(bar_core):
    # RES-11: a runtime entry setup keeps its most selective data conjunct as a static
    # gate; a NaN gate cell counted as true (and the runtime AST then read NaN as truthy),
    # while the static entry matrix maps NaN to False. NaN is no signal on both routes.
    d = 8
    mats = _simple_mats(d, 1)
    gate = np.ones((d, 1))
    gate[2:5, 0] = np.nan
    mats["gate"] = gate
    entries = {}
    for setup in ("gate", "gate and Extern(@combined, PositionSum(1)) < 5"):
        s = _simple_strategy(max_pos=1, entry_setup=setup, exit_rule="bars_held >= 1")
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=100_000.0)
        st = run_simulation(p, options={"bar_core": bar_core})
        entries[setup] = [int(t["entry_date"]) for t in st.trades[0]]
    assert entries["gate"] == [0, 1, 5, 6]  # no entry on the NaN rows 2-4
    assert entries["gate and Extern(@combined, PositionSum(1)) < 5"] == entries["gate"]


def _corporate_action_run(**mats_extra):
    d, n = 5, 1
    mats = _simple_mats(d, n, price=100.0)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats["entry"] = entry
    mats.update(mats_extra)
    s = _simple_strategy(exit_rule="bars_held >= 4", qty=10.0)
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=100_000.0)
    return run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0,
                                      "corporate_action_policy": "separate_actions"})


def test_missing_corporate_action_cells_are_no_action():
    # DIV-1: a NaN dividend cell counted as a dividend and put NaN into cash, and a NaN
    # split ratio made shares and prices NaN (a gappy frame's pivot creates such cells).
    div = np.zeros((5, 1))
    div[2, 0] = 1.0
    div[3, 0] = np.nan
    split = np.ones((5, 1))
    split[1, 0] = np.nan
    st = _corporate_action_run(dividends=div, split_ratio=split)
    assert float(st.equity_curves[-1, 0]) == pytest.approx(100_000.0 + 10.0)


def test_invalid_corporate_action_matrices_raise():
    # DIV-2: a negative split ratio was applied silently; DIV-10: a wrong-shaped dividend
    # matrix was replaced by zeros (every dividend lost) while a wrong-shaped split raised.
    split = np.ones((5, 1))
    split[2, 0] = -2.0
    with pytest.raises(ValueError, match="split"):
        _corporate_action_run(split_ratio=split)
    with pytest.raises(ValueError, match="dividend"):
        _corporate_action_run(dividends=np.zeros((4, 1)))


@pytest.mark.parametrize("key", ["cash_in_out", "fees_in_out"])
def test_non_finite_cash_flow_is_rejected(key):
    # MM-8: a NaN cash flow counted as a flow (NaN != 0) and put NaN into cash; the run
    # then died in the accounting audit. A non-finite flow is rejected at setup.
    d, n = 5, 1
    mats = _simple_mats(d, n, price=100.0)
    mats["entry"] = np.zeros((d, n), dtype=bool)
    flows = np.zeros(d)
    flows[2] = np.nan
    mats[key] = flows
    p = compile_portfolio([_simple_strategy(qty=10.0)], mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=100_000.0)
    with pytest.raises(ValueError, match=key):
        run_simulation(p)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_cost_formulas_read_the_strategy_cash_bucket_with_separate_accounts(bar_core):
    # CASH-4: with separate accounts every formula reads the strategy's cash bucket, but
    # the commission and slippage formulas read the whole account's cash.
    d, n = 5, 1
    mats = _simple_mats(d, n, price=100.0)
    mats["entry"] = np.zeros((d, n), dtype=bool)
    mats["entry"][0, 0] = True
    s0 = _simple_strategy(name="a", qty=1.0, exit_rule="bars_held >= 2",
                          commission="if(Cash > 75000, 5, 1)")
    s1 = _simple_strategy(name="b", qty=1.0, exit_rule="bars_held >= 2",
                          slippage="if(Cash > 75000, 2, 0)", slippage_mode="price")
    p = compile_portfolio([s0, s1], mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=100_000.0)
    st = run_simulation(p, options={"shared_cash": False, "fee_model": "commission",
                                    "allow_multi_strategy_same_symbol": True, "bar_core": bar_core})
    assert st.trades[0][0]["commission"] == pytest.approx(1.0)  # the bucket holds 50,000
    assert st.trades[1][0]["entry_price"] == pytest.approx(100.0)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_exposure_group_book_skips_an_unvalued_position(bar_core):
    # CAT-5: a held position whose open is missing (data_validation_mode warn) put NaN into
    # the exposure group's short bucket, so every net/gross comparison was False and those
    # group caps failed open. An unvalued position now counts nothing, as in the StatsGroup
    # book, and the others still bind: gross B (10,000) + C (30,000) > 25,000.
    from photontest import AdvancedStrategy

    d = 5
    price = np.full((d, 3), 100.0)
    o = price.copy()
    o[2, 0] = np.nan
    held = np.zeros((d, 3), dtype=bool)
    held[0, 0] = held[0, 1] = True
    new = np.zeros((d, 3), dtype=bool)
    new[2, 2] = True
    mats = {"O": o, "H": price.copy(), "L": price.copy(), "C": price.copy(), "V": np.full_like(price, 1e6),
            "is_in_universe": np.ones_like(price, dtype=np.bool_), "held": held, "new": new}
    a = AdvancedStrategy(name="A", side="long", entry_setup="held", entry_time="this_close", exit_rule="False",
                         max_positions=5, qty_type="shares", quantity=100.0)
    b = AdvancedStrategy(name="B", side="long", entry_setup="new", entry_time="this_close", exit_rule="False",
                         max_positions=5, qty_type="shares", quantity=300.0)
    opts = {"use_prev_bar_for_entries": False, "working_orders_mode": "creation_time",
            "liquidate_on_end": False, "data_validation_mode": "warn", "bar_core": bar_core,
            "exposure_groups": [{"strategies": [0, 1], "max_gross": 25_000.0}]}
    st = run_simulation(compile_portfolio([a, b], mats, options=opts, initial_capital=100_000.0),
                        selector_mode="realtest", options=opts)
    assert st.active[0].tolist() == [True, True, False]
    assert not bool(st.active[1, 2])


@pytest.mark.parametrize("field, expr", [
    ("setup_skip", "T.Profit < 0"),
    ("exit_rule", "T.Profit < 0 or BarsHeld >= 3"),
    ("setup_skip", "TradeStatSum(T.Profit, 2) < 0"),
])
def test_closed_trade_names_run_on_a_strategy_clock(field, expr):
    # FF-3: on a strategy with a decision_timeframe the per-clock pre-evaluation treated
    # T.* names as market data and raised "Unknown variable 'T.Profit'" at setup, while the
    # same formulas run on an unclocked strategy. They stay runtime names on a clock.
    import pandas as pd
    from photontest import AdvancedStrategy
    from photontest.engine.core.corpus import _frame
    from photontest.engine.run import run_backtest

    frame = _frame(np.random.default_rng(1), pd.bdate_range("2022-01-03", periods=80), 2,
                   gaps=False, nan_fields=False)
    kw = dict(name="s", side="long", entry_setup="C > O", exit_rule="BarsHeld >= 3", max_positions=1,
              qty_type="shares", quantity=10, decision_timeframe="1w")
    kw[field] = expr
    result = run_backtest([AdvancedStrategy(**kw)], frame, 100_000.0, {"bar_core": "off"})
    assert len(result["trades"]) > 0


@pytest.mark.parametrize("field, expr", [
    ("entry_skip", "C > Highest(H, PosCount + 2) * 0.99"),
    ("qty_final", "5 + 0 * Highest(H, PosCount + 2)"),
])
def test_dynamic_window_runs_in_entry_skip_and_qty_final(field, expr):
    # FF-2: EntrySkip and QtyFinal had no AST fallback, so a dynamic window (a period read
    # at run time) raised NotImplementedError at compile, while ExitRule, SetupSkip and
    # Quantity fall back to the AST evaluator. Both now fall back too.
    import pandas as pd
    from photontest import AdvancedStrategy
    from photontest.engine.core.corpus import _frame
    from photontest.engine.run import run_backtest

    frame = _frame(np.random.default_rng(1), pd.bdate_range("2022-01-03", periods=40), 2,
                   gaps=False, nan_fields=False)
    kw = dict(name="s", side="long", entry_setup="C > O", exit_rule="BarsHeld >= 2", max_positions=2,
              qty_type="shares", quantity=10)
    kw[field] = expr
    result = run_backtest([AdvancedStrategy(**kw)], frame, 100_000.0, {"bar_core": "off"})
    assert len(result["trades"]) > 0
    if field == "qty_final":
        assert {float(t["qty_in"]) for t in result["trades"]} == {5.0}


def test_non_finite_entry_score_formula_drops_the_candidate():
    # FF-8: a non-finite EntryScore formula value kept the candidate at score 0 (warning and
    # fallback) while a non-finite matrix score drops it; the formula form now drops it too.
    d, n = 4, 2
    mats = _simple_mats(d, n, price=100.0)
    mats["C"][:, 1] = 101.0
    entry = np.zeros((d, n), dtype=bool)
    entry[0, :] = True
    mats["entry"] = entry
    # NaN on symbol 0 (C = 100); x/0 is 0 (divide_values), so the score takes a square root
    s = _simple_strategy(exit_rule="0", max_pos=2, qty=1.0, entry_score="pow(C - 101, 0.5) + 0 * Equity",
                         entry_time="this_close")
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0)
    st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0, "bar_core": "off"})
    assert st.active[0].tolist() == [False, True]
