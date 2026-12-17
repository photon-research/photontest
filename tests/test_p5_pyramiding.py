"""P5 Slice A: pyramiding (wire the dead CompiledStrategy.allow_pyramid/max_pyramid fields).

A pyramiding strategy adds to an already-active position when its entry setup fires again, up to
max_pyramid adds per position lifetime. Adds execute at the signal bar's close, BLEND the cost
basis (share-weighted average), and ratchet pyramid_best_px for the optional pyramid trailing stop
(pyramid_trailing_stop_pct). Off (allow_pyramid=False) => byte-identical (see test_p5_byte_identity).
"""
from __future__ import annotations

import numpy as np

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _strat(side="long", max_pyramid=0, *, setup="entry", qty=100.0):
    class _S:
        pass
    s = _S()
    s.name = "p"
    s.side = side
    s.max_positions = 1
    s.qty_type = "shares"
    s.quantity = qty
    s.entry_setup = setup
    s.setup_score = "1"
    s.entry_limit = None
    s.entry_stop = None
    s.exit_rule = "0"  # never exits on its own; closes only via pyramid stop or EOD liquidation
    s.allow_pyramid = bool(max_pyramid > 0)
    s.max_pyramid = int(max_pyramid)
    return s


def _mats(closes, signal_bars, n=1, vol=None):
    """Flat-within-bar OHLC (O==C, tiny H/L band) so fills are deterministic at the bar price."""
    d = len(closes)
    C = np.array(closes, dtype=np.float64).reshape(d, n)
    O = C.copy()
    H = C + 0.01
    L = C - 0.01
    V = np.full((d, n), 1e7, dtype=np.float64) if vol is None else np.array(vol, dtype=np.float64).reshape(d, n)
    entry = np.zeros((d, n), dtype=bool)
    for b in signal_bars:
        entry[b, 0] = True
    return {"O": O, "H": H, "L": L, "C": C, "V": V,
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}


def _run(*, closes, signal_bars, side="long", max_pyramid=0, trailing=None, cost_bps=0.0,
         vol=None, max_vol_participation=None, split=None):
    mats = _mats(closes, signal_bars, vol=vol)
    strat = _strat(side=side, max_pyramid=max_pyramid)
    p = compile_portfolio([strat], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e7)
    opts = {"liquidate_on_end": True}
    if trailing is not None:
        opts["pyramid_trailing_stop_pct"] = trailing
    if max_vol_participation is not None:
        opts["max_volume_participation"] = max_vol_participation
    if split is not None:
        opts["split_matrix"] = np.array(split, dtype=np.float64).reshape(len(closes), 1)
    return run_simulation(p, selector_mode="realtest", options=opts)


def _trades(st):
    return list(st.trades[0])


def test_state_untouched_when_off():
    # allow_pyramid=False => the always-allocated pyramid arrays must stay zero (catches an inverted
    # guard that would touch them on the off-path).
    st = _run(closes=[100, 101, 102, 103, 104, 105], signal_bars=[0, 2, 4], max_pyramid=0)
    assert not bool(st.pyramid_level.any())
    assert not bool(st.pyramid_best_px.any())


def test_add_blends_cost_and_increments_level():
    closes = [100.0, 100.0, 120.0, 120.0, 120.0, 120.0]
    base = _trades(_run(closes=closes, signal_bars=[0, 2], max_pyramid=0))
    assert len(base) == 1, "base-only run should open exactly one (non-pyramided) position"
    base_bar = int(base[0]["entry_date"])
    assert base_bar < 2, "base must fill before the add signal bar for this scenario"
    base_px = float(base[0]["entry_price"])
    base_sh = float(base[0]["shares"])

    pyr = _trades(_run(closes=closes, signal_bars=[0, 2], max_pyramid=1))
    assert len(pyr) == 1, "pyramiding scales the SAME position — still one trade, not two"
    t = pyr[0]
    assert abs(float(t["shares"]) - 2.0 * base_sh) < 1e-9      # base + one add
    assert abs(float(t["qty_in"]) - 2.0 * base_sh) < 1e-9     # qty_in holds the post-add total (PYR-11)
    blended = (base_px * base_sh + closes[2] * base_sh) / (2.0 * base_sh)
    assert abs(float(t["entry_price"]) - blended) < 1e-6       # share-weighted cost basis
    assert int(t["entry_date"]) == base_bar                    # entry bar unchanged by the add


def test_level_cap_blocks_extra_adds():
    # max_pyramid=1: even though the setup fires on bars 2,3,4,5, only ONE add lands.
    closes = [100.0, 100.0, 110.0, 110.0, 110.0, 110.0, 110.0, 110.0]
    st = _run(closes=closes, signal_bars=[0, 2, 3, 4, 5], max_pyramid=1)
    t = _trades(st)[0]
    assert abs(float(t["shares"]) - 200.0) < 1e-9   # 100 base + 100 (single capped add), not 600
    assert int(st.pyramid_level.max()) == 0          # reset to 0 on the EOD full close


def test_no_pyramid_on_entry_bar():
    # The only signal is on the base-entry bar. The entry-bar guard must prevent an immediate add,
    # so the position stays at its base size (without the guard this would double the entry).
    closes = [100.0, 100.0, 100.0, 100.0]
    st = _run(closes=closes, signal_bars=[0], max_pyramid=5)
    t = _trades(st)[0]
    assert abs(float(t["shares"]) - 100.0) < 1e-9


def test_two_adds_blend_three_levels():
    # base + 2 adds, equal share lots => simple average of the three fill prices.
    closes = [100.0, 100.0, 110.0, 110.0, 130.0, 130.0, 130.0]
    base = _trades(_run(closes=closes, signal_bars=[0], max_pyramid=0))[0]
    base_bar = int(base["entry_date"])
    assert base_bar < 2
    base_px = float(base["entry_price"])
    t = _trades(_run(closes=closes, signal_bars=[0, 2, 4], max_pyramid=2))[0]
    assert abs(float(t["shares"]) - 300.0) < 1e-9
    expected = (base_px + closes[2] + closes[4]) / 3.0
    assert abs(float(t["entry_price"]) - expected) < 1e-6


def test_trailing_stop_long_exits_on_retrace():
    # Long ramps up (best ratchets to the highest add), then the close craters >5% below best.
    closes = [100.0, 100.0, 120.0, 120.0, 120.0, 100.0, 100.0]
    st = _run(closes=closes, signal_bars=[0, 2], side="long", max_pyramid=1, trailing=5.0)
    t = _trades(st)[0]
    assert t["exit_kind"] == "pyramid_trailing_stop"
    assert int(t["exit_date"]) == 5                  # 100/120 - 1 = -16.7% < -5%
    assert np.all(np.isfinite(st.equity_curves))


def test_trailing_stop_short_multilevel():
    # Short scales down (best = lowest add = 80), then the close rises >10% above best => stop.
    closes = [100.0, 100.0, 90.0, 90.0, 80.0, 80.0, 95.0, 95.0]
    st = _run(closes=closes, signal_bars=[0, 2, 4], side="short", max_pyramid=2, trailing=10.0)
    t = _trades(st)[0]
    assert t["exit_kind"] == "pyramid_trailing_stop"
    assert int(t["exit_date"]) == 6                  # (95/80 - 1)*(-1) = -18.75% < -10%
    # all three lots (300 sh) closed in one trade
    assert abs(float(t["shares"]) - 300.0) < 1e-9


def test_trailing_stop_does_not_fire_within_band():
    # Same long ramp but the retrace stays within the 5% band => no pyramid stop (EOD close instead).
    closes = [100.0, 100.0, 120.0, 120.0, 118.0, 117.0, 116.0]
    st = _run(closes=closes, signal_bars=[0, 2], side="long", max_pyramid=1, trailing=5.0)
    t = _trades(st)[0]
    assert t["exit_kind"] != "pyramid_trailing_stop"  # 116/120-1 = -3.3% > -5%


def test_garbage_trailing_stop_disabled():
    # Non-finite / negative trailing stop coerces to disabled (0.0) — no spurious exits.
    closes = [100.0, 100.0, 120.0, 120.0, 120.0, 100.0, 100.0]
    for bad in (-5.0, float("nan")):
        st = _run(closes=closes, signal_bars=[0, 2], side="long", max_pyramid=1, trailing=bad)
        t = _trades(st)[0]
        assert t["exit_kind"] != "pyramid_trailing_stop"


def test_add_respects_volume_participation_cap():
    # Codex F1: the add must be truncated to its share of bar volume (no spill), like a normal entry.
    # D8: a fill reads the previous completed bar's volume. The base (bar 1, after V=1e7) fills 100; the
    # add (bar 3) follows a bar with V=1000, so a 5% cap => add truncated to 50.
    closes = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    vol = [1e7, 1e7, 1000.0, 1e7, 1e7, 1e7]
    capped = _trades(_run(closes=closes, signal_bars=[1, 3], max_pyramid=1, vol=vol,
                          max_vol_participation=0.05))[0]
    uncapped = _trades(_run(closes=closes, signal_bars=[1, 3], max_pyramid=1))[0]
    assert abs(float(uncapped["shares"]) - 200.0) < 1e-9      # no cap => full base + full add
    assert abs(float(capped["shares"]) - 150.0) < 1e-9        # 100 base + min(100, 1000*0.05=50)


def test_add_blends_raw_entry_price():
    # Codex F4: raw_entry_price (used by results.py for slippage) must blend with the add, not stay
    # pinned to the base fill. Equal lots => simple average of the base raw and the add's raw close.
    closes = [100.0, 100.0, 120.0, 120.0, 120.0, 120.0]
    base = _trades(_run(closes=closes, signal_bars=[0, 2], max_pyramid=0))[0]
    base_raw = float(base["raw_entry_price"])
    pyr = _trades(_run(closes=closes, signal_bars=[0, 2], max_pyramid=1))[0]
    assert abs(float(pyr["raw_entry_price"]) - (base_raw + closes[2]) / 2.0) < 1e-6
    assert abs(float(pyr["raw_entry_price"]) - base_raw) > 1.0   # provably blended, not stuck at base


def test_split_adjusts_pyramid_best_px_no_false_stop():
    # Codex F5: a 2:1 split halves prices; pyramid_best_px must be halved too, else the post-split
    # close (~half the pre-split best) would trip a false pyramid trailing stop on the split bar.
    closes = [100.0, 100.0, 110.0, 110.0, 55.0, 55.0, 55.0]   # ~2:1 split priced in at bar 4
    split = [1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0]                # engine doubles shares / halves basis at bar 4
    st = _run(closes=closes, signal_bars=[0, 2], side="long", max_pyramid=1, trailing=5.0, split=split)
    t = _trades(st)[0]
    assert t["exit_kind"] != "pyramid_trailing_stop"           # survives the split (best_px halved with it)
    assert int(t["exit_date"]) == 6                            # closes at EOD, not on the split bar


import pytest


def _book(strats, closes, entries, *, vol=None, capital=1e7, **opts):
    """Several strategies over len(entries[0]) symbols; entries[k] is strategy k's signal matrix."""
    C = np.array(closes, dtype=np.float64)
    d, n = C.shape
    mats = {"O": C.copy(), "H": C + 0.01, "L": C - 0.01, "C": C.copy(),
            "V": np.full((d, n), 1e7) if vol is None else np.array(vol, dtype=np.float64),
            "is_in_universe": np.ones((d, n), dtype=bool)}
    for k, s in enumerate(strats):
        mats[f"entry{k}"] = np.array(entries[k], dtype=bool)
        s.entry_setup = f"entry{k}"
        s.name = f"s{k}"
    p = compile_portfolio(strats, mats, options={"use_prev_bar_for_entries": False}, initial_capital=capital)
    return run_simulation(p, selector_mode="realtest", options={"liquidate_on_end": False, **opts})


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_add_sees_the_thisclose_order_queued_before_it(bar_core):
    # PYR-1 under creation time: the ThisClose entry is admitted before the close and holds its
    # reservation from then, so the add decided at the close counts it in the dollar caps and
    # is refused (12,000 + 12,000 + 10,000 > 25,000); the book stays inside the cap.
    closes = [[100.0, 100.0], [100.0, 100.0], [120.0, 100.0], [120.0, 100.0]]
    p = _strat(max_pyramid=1)
    q = _strat()
    q.entry_time = "this_close"
    entries = [[[1, 0], [0, 0], [1, 0], [0, 0]], [[0, 0], [0, 0], [0, 1], [0, 0]]]
    st = _book([p, q], closes, entries, max_long_invested=25_000.0, bar_core=bar_core)
    assert int(st.pyramid_level[0, 0]) == 0
    assert bool(st.active[1, 1])
    assert float(st.shares[0, 0]) * 120.0 + float(st.shares[1, 1]) * 100.0 <= 25_000.0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_add_is_not_refused_by_the_cash_floor_with_negative_free_cash(bar_core):
    # PYR-3: with allow_negative_free_cash the add is sized without a cash limit, but the
    # cash floor (applied even at min_free_cash 0) refused the whole add.
    closes = [[100.0], [100.0], [100.0], [100.0]]
    st = _book([_strat(max_pyramid=1)], closes, [[[1], [0], [1], [0]]], capital=10_000.0,
               allow_negative_free_cash=True, bar_core=bar_core)
    assert int(st.pyramid_level[0, 0]) == 1
    assert float(st.shares[0, 0]) == 200.0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_add_respects_the_symbol_cap(bar_core):
    # PYR-4: adds skipped max_symbol_exposure (1% base position, 2% after the add).
    closes = [[100.0], [100.0], [100.0], [100.0]]
    st = _book([_strat(max_pyramid=1)], closes, [[[1], [0], [1], [0]]], capital=1e6,
               max_symbol_exposure=0.015, bar_core=bar_core)
    assert int(st.pyramid_level[0, 0]) == 0
    assert float(st.shares[0, 0]) == 100.0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_add_needs_executable_volume(bar_core):
    # PYR-5: with rt_skip_zero_volume_fills an add still filled on a zero-volume bar.
    closes = [[100.0], [100.0], [100.0], [100.0]]
    st = _book([_strat(max_pyramid=1)], closes, [[[1], [0], [1], [0]]],
               vol=[[1e7], [1e7], [0.0], [1e7]], rt_skip_zero_volume_fills=True, bar_core=bar_core)
    assert int(st.pyramid_level[0, 0]) == 0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_adds_share_the_spill_volume_budget(bar_core):
    # SPILL-11: under volume spill each add was capped at the full bar budget and consumed
    # none of it, so two same-bar adds on one symbol traded twice MVP x volume.
    # D8: each fill's budget is the previous completed bar's volume (the adds on bar 3 share bar 2's 1000).
    closes = [[100.0], [100.0], [100.0], [100.0], [100.0]]
    sig = [[0], [1], [0], [1], [0]]
    st = _book([_strat(max_pyramid=1), _strat(max_pyramid=1)], closes, [sig, sig],
               vol=[[1e7], [1e7], [1000.0], [1e7], [1e7]], max_volume_participation=0.1,
               volume_overflow="spill", allow_multi_strategy_same_symbol=True, bar_core=bar_core)
    added = float(st.shares[0, 0] - 100.0) + float(st.shares[1, 0] - 100.0)
    assert added == 100.0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_trailing_stop_takes_the_stop_slippage(bar_core):
    # PYR-10: the pyramid trailing stop priced like a generic fill (global slippage_bps, here
    # 0) and ignored stop_slip_bps.
    closes = [100.0, 100.0, 120.0, 120.0, 120.0, 100.0, 100.0]
    mats = _mats(closes, [0, 2])
    p = compile_portfolio([_strat(max_pyramid=1)], mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=1e7)
    st = run_simulation(p, selector_mode="realtest",
                        options={"liquidate_on_end": True, "pyramid_trailing_stop_pct": 5.0,
                                 "stop_slip_bps": 10.0, "bar_core": bar_core})
    t = _trades(st)[0]
    assert t["exit_kind"] == "pyramid_trailing_stop"
    assert t["exit_price"] == pytest.approx(100.0 * (1.0 - 10.0 / 1e4), abs=1e-9)
