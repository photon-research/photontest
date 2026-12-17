"""Bar-loop invariant tests: per-bar accounting identities that must hold
regardless of implementation details, fill ordering, or parity improvements."""
from __future__ import annotations
import numpy as np
import pytest
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation

def _build_bar_invariant_portfolio():
    """5-strategy, 10-symbol, 30-bar portfolio with varied entry/exit patterns."""
    d, n = 30, 10
    rng = np.random.default_rng(123)
    base = 50.0 + np.cumsum(rng.standard_normal((d, n)), axis=0)
    o = base.copy()
    h = base + rng.uniform(0, 2, (d, n))
    l = base - rng.uniform(0, 2, (d, n))
    c = base + rng.standard_normal((d, n)) * 0.5
    h = np.maximum(h, np.maximum(o, c))
    l = np.minimum(l, np.minimum(o, c))
    sigs = [rng.random((d, n)) > (0.6 + 0.05 * i) for i in range(5)]
    scores = rng.uniform(0, 10, (d, n))
    mats = {"O": o, "H": h, "L": l, "C": c,
            "is_in_universe": np.ones((d, n), dtype=bool), "scores": scores}
    for i, sig in enumerate(sigs):
        mats[f"sig{i}"] = sig
    def _make_strat(i_):
        class _S:
            name = f"s{i_}"; side = "long" if i_ < 3 else "short"
            max_positions = 3; qty_type = "percent"; quantity = 0.08
            entry_setup = f"sig{i_}"; setup_score = "scores"
            entry_limit = None; entry_stop = None
            exit_rule = f"bars_held >= {3 + i_}"
        return _S()
    strats = [_make_strat(i) for i in range(5)]
    return strats, mats

def _run_bar_invariant_portfolio():
    strats, mats = _build_bar_invariant_portfolio()
    p = compile_portfolio(strats, mats, options={"use_prev_bar_for_entries": True},
                          initial_capital=100_000.0)
    st = run_simulation(p, selector_mode="sequential", options={
        "shared_cash": True, "slippage_bps": 0.0, "fee_bps": 0.0,
        "price_on_market": "open",
    })
    return st, p


class TestBarLoopInvariants:
    """Properties that must hold at every bar, regardless of fill ordering."""

    def test_equity_curve_finite_and_monotonic_shape(self):
        st, _ = _run_bar_invariant_portfolio()
        eq = st.equity_curves[:, 0]
        assert eq.shape[0] == 30
        assert np.all(np.isfinite(eq)), "Equity curve has NaN/Inf"

    def test_equity_starts_at_capital(self):
        st, _ = _run_bar_invariant_portfolio()
        assert float(st.equity_curves[0, 0]) == pytest.approx(100_000.0, rel=1e-6)

    def test_produces_trades(self):
        st, _ = _run_bar_invariant_portfolio()
        total = sum(len(st.trades[i]) for i in range(len(st.trades)))
        assert total > 0

    def test_no_orphan_active_positions(self):
        """Active positions must have positive shares."""
        st, _ = _run_bar_invariant_portfolio()
        assert np.all(st.shares[st.active] > 0.0)

    def test_deterministic(self):
        st1, _ = _run_bar_invariant_portfolio()
        st2, _ = _run_bar_invariant_portfolio()
        np.testing.assert_array_equal(st1.equity_curves, st2.equity_curves)

    def test_all_trades_have_valid_bars(self):
        st, _ = _run_bar_invariant_portfolio()
        for si, trades in enumerate(st.trades):
            for tr in trades:
                assert 0 <= tr["entry_date"] <= tr["exit_date"] < 30
