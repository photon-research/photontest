"""Driver safety-net tests: accounting invariants + determinism.

Invariant tests verify properties that MUST hold for ANY correct engine.
They do NOT lock in specific trade counts or equity values — improvements toward
better RT parity should never break these tests."""
from __future__ import annotations
import numpy as np
import pytest
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation

def _build_safety_portfolio():
    """3-strategy, 5-symbol, 20-bar portfolio exercising all fill paths."""
    d, n = 20, 5
    rng = np.random.default_rng(42)
    base = 100.0 + np.cumsum(rng.standard_normal((d, n)) * 2, axis=0)
    o = base.copy()
    h = base + rng.uniform(0, 3, (d, n))
    l = base - rng.uniform(0, 3, (d, n))
    c = base + rng.standard_normal((d, n)) * 1.5
    h = np.maximum(h, np.maximum(o, c))
    l = np.minimum(l, np.minimum(o, c))
    entry_long = rng.random((d, n)) > 0.7
    entry_short = rng.random((d, n)) > 0.75
    entry_mr = rng.random((d, n)) > 0.8
    scores = rng.uniform(0, 10, (d, n))
    mats = {
        "O": o, "H": h, "L": l, "C": c,
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry_long": entry_long, "entry_short": entry_short, "entry_mr": entry_mr,
        "scores": scores, "stop_level": o * 1.02, "limit_level": o * 0.98,
    }
    class LongMkt:
        name = "LongMkt"; side = "long"; max_positions = 3
        qty_type = "percent"; quantity = 0.1
        entry_setup = "entry_long"; setup_score = "scores"
        entry_limit = None; entry_stop = None; exit_rule = "bars_held >= 5"
    class ShortStop:
        name = "ShortStop"; side = "short"; max_positions = 2
        qty_type = "percent"; quantity = 0.1
        entry_setup = "entry_short"; setup_score = "scores"
        entry_limit = None; entry_stop = "stop_level"; exit_rule = "bars_held >= 3"
    class MRLimit:
        name = "MRLimit"; side = "long"; max_positions = 2
        qty_type = "percent"; quantity = 0.1
        entry_setup = "entry_mr"; setup_score = "scores"
        entry_limit = "limit_level"; entry_stop = None; exit_rule = "bars_held >= 4"
    return [LongMkt(), ShortStop(), MRLimit()], mats

def _run_safety_portfolio():
    strats, mats = _build_safety_portfolio()
    p = compile_portfolio(strats, mats, options={"use_prev_bar_for_entries": True}, initial_capital=100_000.0)
    st = run_simulation(p, selector_mode="sequential", options={
        "shared_cash": True, "slippage_bps": 5.0, "fee_bps": 5.0,
        "block_same_bar_reentry": False, "same_bar_entry_exit": True,
        "price_on_market": "open", "qty_round_step": 1.0,
    })
    return st, p

@pytest.fixture(scope="module")
def safety_result():
    """Run the safety portfolio once for the entire module."""
    return _run_safety_portfolio()


class TestAccountingInvariants:
    """Properties that must hold for ANY correct engine implementation."""

    def test_equity_curve_no_nan(self, safety_result):
        st, _ = safety_result
        assert np.all(np.isfinite(st.equity_curves)), "Equity curve has NaN/Inf"

    def test_cash_never_nan(self, safety_result):
        st, _ = safety_result
        assert np.isfinite(float(st.cash[0])), "Cash is NaN"

    def test_no_active_with_zero_shares(self, safety_result):
        st, _ = safety_result
        assert np.all(st.shares[st.active] != 0.0), "Active position with 0 shares"

    def test_shares_always_positive(self, safety_result):
        st, _ = safety_result
        active_shares = st.shares[st.active]
        assert np.all(active_shares > 0.0), "Shares must be positive (side tracked separately)"

    def test_trade_pnl_finite(self, safety_result):
        st, p = safety_result
        sides = np.asarray(p.sides, dtype=np.int32)
        for si, trades in enumerate(st.trades):
            side = int(sides[si])
            for tr in trades:
                gross = (tr["exit_price"] - tr["entry_price"]) * tr["shares"] * side
                assert np.isfinite(gross), f"Non-finite PnL: {tr}"

    def test_entry_before_exit(self, safety_result):
        st, _ = safety_result
        for si, trades in enumerate(st.trades):
            for tr in trades:
                assert tr["entry_date"] <= tr["exit_date"], (
                    f"Strategy {si}: entry {tr['entry_date']} > exit {tr['exit_date']}")

    def test_equity_starts_at_capital(self, safety_result):
        st, _ = safety_result
        assert float(st.equity_curves[0, 0]) == pytest.approx(100_000.0, rel=1e-6)

    def test_produces_trades(self, safety_result):
        st, _ = safety_result
        total = sum(len(st.trades[i]) for i in range(len(st.trades)))
        assert total > 0, "No trades produced"


class TestDeterminism:
    def test_two_runs_bitexact(self):
        st1, _ = _run_safety_portfolio()
        st2, _ = _run_safety_portfolio()
        np.testing.assert_array_equal(st1.equity_curves, st2.equity_curves)
        np.testing.assert_array_equal(st1.active, st2.active)
        np.testing.assert_array_equal(st1.shares, st2.shares)
        assert float(st1.cash[0]) == float(st2.cash[0])
        for i in range(len(st1.trades)):
            assert len(st1.trades[i]) == len(st2.trades[i])
            for a, b in zip(st1.trades[i], st2.trades[i]):
                for k in a:
                    assert a[k] == b[k], f"Mismatch strategy {i}, key {k}"
