"""Tests for H.4 — MAE/MFE trade excursion tracking.

Verifies:
- MAE/MFE tracked correctly for long and short trades
- trade dict contains mae/mfe fields only when track_excursions=True
- MAE/MFE accumulate across bars (worst/best is preserved)
- eval_flatexpr_scalar resolves OP_RUNTIME_MAE/MFE opcodes
- compiler maps mae/mfe variable names to opcodes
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


class TestH4_EvalFlatexprScalar:
    """Direct eval_flatexpr_scalar tests for MAE/MFE opcodes."""

    def test_mae_opcode_returns_value(self):
        fe = _make_flat_runtime(codes.OP_RUNTIME_MAE)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            mae=-0.05,
        )
        assert result == pytest.approx(-0.05)

    def test_mfe_opcode_returns_value(self):
        fe = _make_flat_runtime(codes.OP_RUNTIME_MFE)
        ms = _empty_matrix_stack()
        result = eval_flatexpr_scalar(
            fe.node_ops, fe.node_values, fe.node_children, fe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
            mfe=0.12,
        )
        assert result == pytest.approx(0.12)

    def test_defaults_are_zero(self):
        fe_mae = _make_flat_runtime(codes.OP_RUNTIME_MAE)
        fe_mfe = _make_flat_runtime(codes.OP_RUNTIME_MFE)
        ms = _empty_matrix_stack()
        assert eval_flatexpr_scalar(
            fe_mae.node_ops, fe_mae.node_values, fe_mae.node_children, fe_mae.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
        ) == 0.0
        assert eval_flatexpr_scalar(
            fe_mfe.node_ops, fe_mfe.node_values, fe_mfe.node_children, fe_mfe.node_matrix_ids,
            0, 0, 0, 0.0, ms, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
        ) == 0.0


class TestH4_Compiler:
    """Compiler maps mae/mfe variable names to correct opcodes."""

    def test_mae_variable_compiles(self):
        idx = {"C": 0}
        flat = flatten_expr(parse_expression("mae"), idx)
        assert codes.OP_RUNTIME_MAE in flat.node_ops

    def test_mfe_variable_compiles(self):
        idx = {"C": 0}
        flat = flatten_expr(parse_expression("mfe"), idx)
        assert codes.OP_RUNTIME_MFE in flat.node_ops


class TestH4_DriverIntegration:
    """Driver-level tests for MAE/MFE trade excursion tracking."""

    def _make_mats(self, d, n, opens, highs, lows, closes):
        return {
            "O": np.array(opens, dtype=np.float64).reshape(d, n),
            "H": np.array(highs, dtype=np.float64).reshape(d, n),
            "L": np.array(lows, dtype=np.float64).reshape(d, n),
            "C": np.array(closes, dtype=np.float64).reshape(d, n),
            "is_in_universe": np.ones((d, n), dtype=bool),
        }

    def test_mae_mfe_tracking(self):
        """Long entry at bar 0 (price=100). Bars have H=110, L=90.
        MAE = (90/100-1) = -0.1, MFE = (110/100-1) = 0.1.
        Exit at bar 3.
        """
        d, n = 5, 1
        opens  = [100, 100, 100, 100, 100]
        highs  = [110, 110, 110, 110, 110]
        lows   = [ 90,  90,  90,  90,  90]
        closes = [100, 100, 100, 100, 100]
        mats = self._make_mats(d, n, opens, highs, lows, closes)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 3", qty=10.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=1_000_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0,
                                        "track_excursions": True})
        trades = st.trades[0]
        assert len(trades) == 1
        assert "mae" in trades[0]
        assert "mfe" in trades[0]
        assert trades[0]["mae"] == pytest.approx(-0.1)
        assert trades[0]["mfe"] == pytest.approx(0.1)

    def test_mae_mfe_short(self):
        """Short entry at bar 0 (price=100). H=110, L=90.
        For shorts: MAE uses high (adverse), MFE uses low (favorable).
        MAE = (110/100-1)*(-1) = -0.1, MFE = (90/100-1)*(-1) = 0.1.
        """
        d, n = 5, 1
        opens  = [100, 100, 100, 100, 100]
        highs  = [110, 110, 110, 110, 110]
        lows   = [ 90,  90,  90,  90,  90]
        closes = [100, 100, 100, 100, 100]
        mats = self._make_mats(d, n, opens, highs, lows, closes)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(side="short", exit_rule="bars_held >= 3", qty=10.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=1_000_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0,
                                        "track_excursions": True})
        trades = st.trades[0]
        assert len(trades) == 1
        assert trades[0]["mae"] == pytest.approx(-0.1)
        assert trades[0]["mfe"] == pytest.approx(0.1)

    def test_mae_mfe_disabled_by_default(self):
        """Without track_excursions=True, trade dict has NO mae/mfe fields."""
        d, n = 5, 1
        opens  = [100, 100, 100, 100, 100]
        highs  = [110, 110, 110, 110, 110]
        lows   = [ 90,  90,  90,  90,  90]
        closes = [100, 100, 100, 100, 100]
        mats = self._make_mats(d, n, opens, highs, lows, closes)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 2", qty=10.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=1_000_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0})
        trades = st.trades[0]
        assert len(trades) >= 1
        assert "mae" not in trades[0]
        assert "mfe" not in trades[0]
        assert st.trade_mae is None
        assert st.trade_mfe is None

    def test_mae_mfe_accumulates_across_bars(self):
        """Entry at bar 0 (price=100). Bar 1: L=85 (worse). Bar 2: L=95 (not worse).
        MAE should track worst = (85/100-1) = -0.15, not reset to bar 2's -0.05.
        MFE: bar 1 H=105, bar 2 H=115. MFE should be max = (115/100-1) = 0.15.
        """
        d, n = 5, 1
        opens  = [100, 100, 100, 100, 100]
        highs  = [100, 105, 115, 100, 100]
        lows   = [100,  85,  95, 100, 100]
        closes = [100, 100, 100, 100, 100]
        mats = self._make_mats(d, n, opens, highs, lows, closes)
        entry = np.zeros((d, n), dtype=bool)
        entry[0, 0] = True
        mats["entry"] = entry
        s = _simple_strategy(exit_rule="bars_held >= 3", qty=10.0)
        p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=1_000_000.0)
        st = run_simulation(p, options={"slippage_bps": 0.0, "fee_bps": 0.0,
                                        "track_excursions": True})
        trades = st.trades[0]
        assert len(trades) == 1
        assert trades[0]["mae"] == pytest.approx(-0.15)
        assert trades[0]["mfe"] == pytest.approx(0.15)
