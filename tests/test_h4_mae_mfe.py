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
import pandas as pd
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


FALLING = """Settings:
    DataFile: falling.csv
    BarSize: Daily
    AccountSize: 100000
    EndOfTestExits: False
{extra}Strategy: S
    Side: Long
    EntrySetup: BarNum = 2
    ExitRule: {rule}
    Quantity: 10
    QtyType: Shares
"""


@pytest.fixture
def falling(tmp_path):
    days, close = pd.bdate_range("2024-01-01", periods=30), [100 - 0.8 * i for i in range(30)]
    (tmp_path / "falling.csv").write_text("\n".join(["Date,Symbol,Open,High,Low,Close,Volume", *(
        f"{day.date()},AAA,{c:.2f},{c + .5:.2f},{c - .5:.2f},{c:.2f},1000000" for day, c in zip(days, close))]))

    def script(rule, extra="", name="falling.rts"):
        (tmp_path / name).write_text(FALLING.format(rule=rule, extra=extra))
        return tmp_path / name
    return script


@pytest.mark.parametrize("core", ["rust_only", "python"])
@pytest.mark.parametrize("rule, extra", [
    ("MAE < -0.02", ""), ("Deep", "Library:\n    Deep: MAE < -0.02\n"), ("mfe < 0.02 and mae < -0.02", ""),
    ("Deep", "Include: part.rts\n")])
def test_a_rule_that_reads_mae_gets_it_recorded(falling, core, rule, extra):
    from photontest.realtest_execution import run_rts

    falling("0", name="unused.rts").with_name("part.rts").write_text("Library:\n    Deep: MAE < -0.02\n")
    path = falling(rule, extra)
    trades = [run_rts(path, engine_options={"core": core, **option}, trial_log=False).results[0]["trades"]
              for option in ({}, {"track_excursions": True}, {"track_excursions": False})]
    assert len(trades[0]) == 1 and trades[0] == trades[1] == trades[2]


def test_every_way_of_running_records_what_a_rule_reads(falling):
    import photontest as pt
    from photontest.realtest_execution import run_rts

    options = {"core": "rust_only"}
    path = falling("MAE < -Deep / 100", "Parameters:\n    Deep: 2, 90\n")
    trials = run_rts(path, mode="optimize", engine_options=options, trial_log=False).tables["trials"]
    assert sorted(trials["trades"]) == [0, 1]
    path = falling("MAE < -0.02")
    bars = path.with_name("falling.csv")
    whole = bars.read_text()
    bars.write_text("\n".join(whole.splitlines()[:6]))  # the day the rule comes true is the last one
    orders = run_rts(path, mode="orders", engine_options=options, trial_log=False).tables["orders"]
    assert orders.iloc[:, 1].tolist() == ["SELL"]
    bars.write_text(whole)
    frame = pd.read_csv(bars, parse_dates=["Date"]).rename(columns={
        "Date": "date", "Symbol": "symbol", "Open": "O", "High": "H", "Low": "L", "Close": "C", "Volume": "V"})
    strategy = pt.AdvancedStrategy(name="S", side="long", entry_setup="bar_num == 2", exit_rule="mae < -0.02", qty_type="shares", quantity=10)
    result = pt.run_backtest([strategy], frame.set_index(["date", "symbol"]), options=options)
    assert len((result[0] if isinstance(result, list) else result)["trades"]) == 1


def test_a_comment_or_another_name_records_nothing(falling):
    from photontest.realtest_execution import run_rts

    path = falling('C < 80 and Symbol <> "MAE"  // MAE is not read', "Library:\n    MaeLike: C\n")
    trade = run_rts(path, engine_options={"core": "rust_only"}, trial_log=False).results[0]["trades"][0]
    assert "mae_pnl" not in trade
