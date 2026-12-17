"""P1-B1 Phase 1: opt-in leverage (buying-power sizing).

enable_leverage + max_leverage>1 clips a long entry by REMAINING buying power
(equity*max_leverage - current long exposure) instead of cash, so the long book can exceed 1x cash up
to the leverage cap and concurrent same-bar entries SHARE the budget (no per-entry over-leverage).
Default off => byte-identical. Phase 1 scope: shared_cash + the sized (non-frozen) entry path in the
sequential/turns/global selectors (realtest allocator / QtyFinal / pending / adds are follow-ons).
"""
from __future__ import annotations

import warnings

import numpy as np

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _strat(name="s", qty=200.0, max_pos=4):
    class _S:
        pass
    s = _S()
    s.name = name
    s.side = "long"
    s.max_positions = max_pos
    s.qty_type = "percent"
    s.quantity = qty
    s.entry_setup = "entry"
    s.setup_score = "1"
    s.entry_limit = None
    s.entry_stop = None
    s.exit_rule = "0"
    return s


def _mats(d=6, n=1, px=100.0):
    C = np.full((d, n), px, dtype=np.float64)
    e = np.zeros((d, n), dtype=bool)
    e[0, :] = True
    return {"O": C.copy(), "H": C + 0.01, "L": C - 0.01, "C": C.copy(),
            "V": np.full((d, n), 1e9, dtype=np.float64),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": e}


def _run(strats, mats, *, selector="sequential", leverage=None, max_lev=None, cap=1e4, opts_extra=None):
    p = compile_portfolio(strats, mats, options={"use_prev_bar_for_entries": False}, initial_capital=cap)
    opts = {"liquidate_on_end": True}
    if leverage is not None:
        opts["enable_leverage"] = leverage
    if max_lev is not None:
        opts["max_leverage"] = max_lev
    if opts_extra:
        opts.update(opts_extra)
    return run_simulation(p, selector_mode=selector, options=opts)


def _first_shares(st):
    return float(st.trades[0][0]["shares"]) if st.trades[0] else None


def _open_shares(st):
    return float(st.shares[0, 0])


def test_off_byte_identical():
    m = _mats()
    base = _run([_strat()], m)
    off = _run([_strat()], _mats(), leverage=False)
    np.testing.assert_array_equal(base.equity_curves, off.equity_curves)


def test_1x_is_noop():
    base = _run([_strat()], _mats())
    one_x = _run([_strat()], _mats(), leverage=True, max_lev=1.0)  # not >1 => inert
    np.testing.assert_array_equal(base.equity_curves, one_x.equity_curves)


def test_single_entry_2x_doubles_across_selectors():
    # quantity=200% of $10k equity wants 200 sh ($20k); at 1x cash caps to 100 sh, at 2x to 200 sh.
    for sel in ("sequential", "turns", "global"):
        one = _first_shares(_run([_strat(qty=200.0)], _mats(), selector=sel))
        two = _first_shares(_run([_strat(qty=200.0)], _mats(), selector=sel, leverage=True, max_lev=2.0))
        assert abs(one - 100.0) < 1e-6, sel
        assert abs(two - 200.0) < 1e-6, sel


def test_allow_negative_free_cash_sizes_percent_from_equity_without_cash_clip():
    base = _run(
        [_strat(qty=2.0)],
        _mats(),
        selector="sequential",
        opts_extra={"liquidate_on_end": False},
    )
    margin_like = _run(
        [_strat(qty=2.0)],
        _mats(),
        selector="sequential",
        opts_extra={"allow_negative_free_cash": True, "liquidate_on_end": False},
    )

    assert _open_shares(base) == 100.0
    assert _open_shares(margin_like) == 200.0
    assert float(margin_like.cash[0]) == -10000.0


def test_allow_negative_free_cash_applies_to_realtest_selector_sizing():
    margin_like = _run(
        [_strat(qty=2.0)],
        _mats(),
        selector="realtest",
        opts_extra={"allow_negative_free_cash": True, "liquidate_on_end": False},
    )

    assert _open_shares(margin_like) == 200.0
    assert float(margin_like.cash[0]) == -10000.0


def test_min_free_cash_still_blocks_when_negative_free_cash_sizing_is_allowed():
    blocked = _run(
        [_strat(qty=2.0)],
        _mats(),
        selector="sequential",
        opts_extra={"allow_negative_free_cash": True, "min_free_cash": 1.0},
    )

    assert blocked.trades[0] == []
    assert float(blocked.cash[0]) == 10000.0


def test_multi_entry_total_capped_at_leverage_no_over_leverage():
    # F1 (the bug that reverted the first attempt): 3 positions each wanting 200% of equity, max 2x.
    # Total long notional must be capped at equity*2 = $20k, NOT 3*$20k = $60k.
    m = _mats(n=3)
    st = _run([_strat(qty=200.0, max_pos=3)], m, leverage=True, max_lev=2.0)
    total_notional = sum(float(t["shares"]) * 100.0 for t in st.trades[0])
    assert total_notional <= 20000.0 + 1.0          # capped at 2x equity (remaining-BP shared)
    assert total_notional > 10000.0                 # but it DID use leverage beyond 1x cash


def test_invalid_max_leverage_coerced_to_noop():
    base = _run([_strat()], _mats())
    for bad in (0.0, -1.0, float("nan"), float("inf"), "abc", 0.5):
        st = _run([_strat()], _mats(), leverage=True, max_lev=bad)
        np.testing.assert_array_equal(st.equity_curves, base.equity_curves)


def test_extreme_leverage_finite():
    st = _run([_strat(qty=1000.0)], _mats(), leverage=True, max_lev=10.0)  # wants 1000 sh ($100k)
    assert np.all(np.isfinite(st.equity_curves))
    assert abs(_first_shares(st) - 1000.0) < 1e-6   # 10x of $10k/$100 = 1000 sh


def test_realtest_leverage_applies():
    # P1-B1 Phase 3: leverage now WORKS under realtest (allocator _sizing_fn is BP-aware via the running
    # _lv, and the frozen-fill clip is BP-aware). A 200% long at 2x sizes to 200 sh, not cash-capped 100.
    two = _run([_strat(qty=200.0)], _mats(), selector="realtest", leverage=True, max_lev=2.0)
    assert abs(_first_shares(two) - 200.0) < 1e-6
    # off (and 1x) stay cash-capped at 100 — byte-identical realtest baseline.
    one = _run([_strat(qty=200.0)], _mats(), selector="realtest")
    assert abs(_first_shares(one) - 100.0) < 1e-6


def test_realtest_multi_entry_total_capped_at_leverage():
    # Phase 3 F1 guard for realtest: 3 candidates each wanting 200% of equity, max 2x => total long
    # notional capped at equity*2 = $20k (the allocator shares the budget via its running _lv), NOT
    # 3*$20k. Without _lv threading each entry would size against zero exposure and over-leverage.
    m = _mats(n=3)
    st = _run([_strat(qty=200.0, max_pos=3)], m, selector="realtest", leverage=True, max_lev=2.0)
    total_notional = sum(float(t["shares"]) * 100.0 for t in st.trades[0])
    assert total_notional <= 20000.0 + 1.0          # capped at 2x equity
    assert total_notional > 10000.0                 # but it DID use leverage beyond 1x cash


def test_qty_final_clamped_by_buying_power():
    # P1-B1 Phase 2 (F4): a long QtyFinal is clamped by buying power under leverage, not cash. qty_final
    # wants 500 sh ($50k); at 1x cash caps to 100 sh, at 2x to 200 sh.
    def _qf():
        class _S:
            pass
        s = _S()
        s.name = "q"; s.side = "long"; s.max_positions = 1; s.qty_type = "shares"; s.quantity = 10.0
        s.entry_setup = "entry"; s.setup_score = "1"; s.entry_limit = None; s.entry_stop = None
        s.exit_rule = "0"; s.qty_final = "500"
        return s
    one = _first_shares(_run([_qf()], _mats()))
    two = _first_shares(_run([_qf()], _mats(), leverage=True, max_lev=2.0))
    assert abs(one - 100.0) < 1e-6 and abs(two - 200.0) < 1e-6


def test_zero_equity_no_leverage_entry():
    # Codex F2: at equity 0 (initial_capital 0) the buying power must be 0 — no long entry, not 1 share
    # (eq_mtm is floored to 1.0 as a ratio denominator; leverage must use the uncoerced equity).
    class _S:
        pass
    s = _S()
    s.name = "z"; s.side = "long"; s.max_positions = 1; s.qty_type = "shares"; s.quantity = 1.0
    s.entry_setup = "entry"; s.setup_score = "1"; s.entry_limit = None; s.entry_stop = None; s.exit_rule = "0"
    st = _run([s], _mats(), cap=0.0, leverage=True, max_lev=2.0)
    assert st.trades[0] == []   # no buying power at equity 0


def test_realtest_creation_time_leverage_applies():
    # P1-B1 Phase 3: creation-time realtest orders are frozen by the BP-aware allocator, so leverage
    # carries through to the fill (skip_fill_constraints_ uses the leverage-sized frozen shares). 200%
    # at 2x => 200 sh. (creation_time has no fill-clip backstop, so this verifies the allocator path.)
    st = _run([_strat(qty=200.0)], _mats(), selector="realtest", leverage=True, max_lev=2.0,
              opts_extra={"working_orders_mode": "creation_time", "entry_order_days": 5})
    assert abs(_first_shares(st) - 200.0) < 1e-6


def test_pyramid_add_not_leveraged():
    # When cash is NOT the binding constraint (huge capital), leverage cannot change anything — a
    # pyramiding run with leverage on must match leverage off. (Phase 4 only lets an add EXCEED cash up
    # to buying power; with cap=1e7 the small adds never approach cash, so on==off.)
    def _pyr():
        class _S:
            pass
        s = _S()
        s.name = "p"; s.side = "long"; s.max_positions = 1; s.qty_type = "shares"; s.quantity = 100.0
        s.entry_setup = "entry"; s.setup_score = "1"; s.entry_limit = None; s.entry_stop = None
        s.exit_rule = "0"; s.allow_pyramid = True; s.max_pyramid = 2
        return s
    d, n = 6, 1
    C = np.full((d, n), 100.0); e = np.zeros((d, n), dtype=bool); e[0, 0] = True; e[2, 0] = True; e[4, 0] = True
    m = {"O": C.copy(), "H": C + 0.01, "L": C - 0.01, "C": C.copy(),
         "V": np.full((d, n), 1e9), "is_in_universe": np.ones((d, n), dtype=bool), "entry": e}
    no_lev = _run([_pyr()], m, cap=1e7)
    m2 = {**m, "O": C.copy(), "C": C.copy()}
    lev = _run([_pyr()], m2, cap=1e7, leverage=True, max_lev=2.0)
    np.testing.assert_array_equal(no_lev.equity_curves, lev.equity_curves)


def test_pyramid_add_leveraged_when_cash_binding():
    # P1-B1 Phase 4: a pyramid add that CANNOT afford full size on cash fills on buying power instead.
    # Base 100sh ($10k = all of $10k cash); a 100sh add needs $10k more => off: cash-blocked (final 100);
    # 2x: buying power = equity*2 - long_exposure = $20k - $10k = $10k => add 100sh fills (final 200).
    def _pyr():
        class _S:
            pass
        s = _S()
        s.name = "p"; s.side = "long"; s.max_positions = 1; s.qty_type = "shares"; s.quantity = 100.0
        s.entry_setup = "entry"; s.setup_score = "1"; s.entry_limit = None; s.entry_stop = None
        s.exit_rule = "0"; s.allow_pyramid = True; s.max_pyramid = 2
        return s
    d, n = 6, 1
    C = np.full((d, n), 100.0); e = np.zeros((d, n), dtype=bool); e[0, 0] = True; e[2, 0] = True
    m = {"O": C.copy(), "H": C + 0.01, "L": C - 0.01, "C": C.copy(),
         "V": np.full((d, n), 1e9), "is_in_universe": np.ones((d, n), dtype=bool), "entry": e}
    off = _run([_pyr()], m, cap=1e4)
    lev = _run([_pyr()], {**m, "O": C.copy(), "C": C.copy()}, cap=1e4, leverage=True, max_lev=2.0)
    assert abs(_first_shares(off) - 100.0) < 1e-6    # add cash-blocked
    assert abs(_first_shares(lev) - 200.0) < 1e-6    # add fills on buying power


def test_latent_market_leverage_reclipped_on_price_gap():
    # Codex Phase-3-review #2: a fill_latency market order sized at the SIGNAL price must be re-clipped
    # to buying power at the (different) FILL-bar price, else latency + a price gap over-leverages.
    # Signal at $100 sizes 200sh (BP=$20k); it fills 1 bar later at $200, where 200sh=$40k=4x equity.
    # Re-clip => 100sh ($20k = 2x). Without the fix this silently runs at 4x.
    d, n = 6, 1
    C = np.full((d, n), 100.0); C[1:, 0] = 200.0           # price doubles from bar 1 onward
    e = np.zeros((d, n), dtype=bool); e[0, 0] = True
    m = {"O": C.copy(), "H": C + 0.01, "L": C - 0.01, "C": C.copy(),
         "V": np.full((d, n), 1e9), "is_in_universe": np.ones((d, n), dtype=bool), "entry": e}
    st = _run([_strat(qty=200.0)], m, leverage=True, max_lev=2.0, opts_extra={"fill_latency_bars": 1})
    sh = _first_shares(st)
    assert sh is not None
    assert abs(sh - 100.0) < 1e-6                          # re-clipped to BP/price = $20k/$200 (2x), not 4x


def test_shared_cash_false_warns_and_is_inert():
    base_cash = _run([_strat(qty=200.0)], _mats(), opts_extra={"shared_cash": False})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        st = _run([_strat(qty=200.0)], _mats(), leverage=True, max_lev=2.0, opts_extra={"shared_cash": False})
        msgs = " ".join(str(x.message) for x in caught)
    assert "shared_cash" in msgs
    np.testing.assert_array_equal(st.equity_curves, base_cash.equity_curves)  # inert (cash sizing)
