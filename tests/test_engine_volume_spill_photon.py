"""P1-C1b: opt-in volume SPILL / partial fills + occupancy.

`volume_overflow="spill"` fills the bar's REMAINING participation budget (occupancy shared across
concurrent fills), opens/extends the position (weighted-avg basis), and carries the unfilled remainder
forward as a working order. Default "truncate" == C1a (byte-identical). RealTest has no partial-fill
model => deliberate divergence with its own golden tests, not RealTest parity.
"""
from __future__ import annotations

import numpy as np

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _strat(name="s", limit="150", stop=None, qty=1000.0, exitr="0"):
    class _S:
        pass
    s = _S()
    s.name = name
    s.side = "long"
    s.max_positions = 1
    s.qty_type = "shares"
    s.quantity = qty
    s.entry_setup = "entry"
    s.setup_score = "1"
    s.entry_limit = limit
    s.entry_stop = stop
    s.exit_rule = exitr
    return s


def _mats(closes, n=1, vol=2000.0, signal_bar=1):  # D8: bar 0 has no previous bar's volume
    d = len(closes)
    C = np.array(closes, dtype=np.float64).reshape(d, n) if n == 1 else np.tile(
        np.array(closes, dtype=np.float64).reshape(d, 1), (1, n))
    entry = np.zeros((d, n), dtype=bool)
    entry[signal_bar, :] = True
    return {"O": C.copy(), "H": C + 1.0, "L": C - 1.0, "C": C.copy(),
            "V": np.full((d, n), vol, dtype=np.float64),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}


def _run(strats, mats, *, overflow=None, participation=0.1, eod=50, wom="creation_time", cost_bps=0.0,
         multi_same_symbol=False):
    p = compile_portfolio(strats, mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e8)
    opts = {"liquidate_on_end": True, "max_volume_participation": participation,
            "entry_order_days": eod, "working_orders_mode": wom}
    if overflow is not None:
        opts["volume_overflow"] = overflow
    if multi_same_symbol:
        opts["allow_multi_strategy_same_symbol"] = True
    return run_simulation(p, selector_mode="realtest", options=opts)


def _total(st, si=0):
    return sum(float(t.get("qty_out", 0.0)) for t in st.trades[si])


def test_truncate_off_byte_identical():
    # default / explicit "truncate" == no key (the existing C1a hard cap), bit-for-bit.
    flat = [100.0] * 12
    for kw in (dict(limit="150"), dict(limit=None)):  # limit + market
        m = _mats(flat)
        none_run = _run([_strat(**kw)], m, overflow=None)
        trunc_run = _run([_strat(**kw)], _mats(flat), overflow="truncate")
        np.testing.assert_array_equal(none_run.equity_curves, trunc_run.equity_curves)


def test_truncate_drops_remainder():
    # cap = 200/bar (2000*0.1); a 1000-share order fills 200 once and drops the rest.
    st = _run([_strat(limit="150", qty=1000.0)], _mats([100.0] * 12), overflow="truncate")
    assert abs(_total(st) - 200.0) < 1e-6


def test_spill_limit_carries_full_order():
    # spill fills 200/bar across bars until the full 1000 is in.
    st = _run([_strat(limit="150", qty=1000.0)], _mats([100.0] * 12), overflow="spill")
    assert abs(_total(st) - 1000.0) < 1e-6


def test_spill_market_carries_full_order():
    # a MARKET-entry remainder (no stop/limit) also carries (resolved as market in the resting loop).
    st = _run([_strat(limit=None, qty=1000.0)], _mats([100.0] * 12), overflow="spill")
    assert abs(_total(st) - 1000.0) < 1e-6


def test_spill_exit_cancels_remainder():
    # exit at BarsHeld>=3 must stop the remainder from buying further (3 bars * 200 = 600, then exit).
    st = _run([_strat(limit="150", qty=1000.0, exitr="BarsHeld >= 3")], _mats([100.0] * 12), overflow="spill")
    assert _total(st) < 1000.0
    assert abs(_total(st) - 600.0) < 200.0   # ~3 bars of fills before the exit


def test_spill_occupancy_shares_volume_across_strategies():
    # cap = 200/bar; two strategies each want 200 on the SAME symbol (allow_multi_strategy_same_symbol).
    # With the occupancy contract they fill on SEPARATE bars (A then B); without it both would consume
    # the full cap on bar 0 (2x over-consumption of the bar's volume).
    m = _mats([100.0] * 12)
    st = _run([_strat("a", qty=200.0), _strat("b", qty=200.0)], m, overflow="spill", multi_same_symbol=True)
    assert abs(_total(st, 0) - 200.0) < 1e-6 and abs(_total(st, 1) - 200.0) < 1e-6
    da = int(st.trades[0][0]["entry_date"])
    db = int(st.trades[1][0]["entry_date"])
    assert da != db   # occupancy forced them onto different bars (no same-bar over-consumption)


def test_spill_blends_cost_basis():
    # rising prices => each spill slice fills at a higher price => blended entry_price strictly between
    # the first and last fill price.
    closes = [100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 150.0, 150.0]
    st = _run([_strat(limit="200", qty=1000.0)], _mats(closes), overflow="spill")
    t = st.trades[0][0]
    assert 100.0 < float(t["entry_price"]) < 140.0   # weighted avg of the rising fills


def test_invalid_overflow_falls_back_to_truncate():
    st = _run([_strat(limit="150", qty=1000.0)], _mats([100.0] * 12), overflow="bogus")
    assert abs(_total(st) - 200.0) < 1e-6


def test_spill_remainder_not_blocked_by_category_cap():
    # Codex F1: the first partial counts the symbol's category (max_same_cat=1); the spill remainder
    # is an ADD to the already-open slot and must NOT be re-blocked by the category cap (else it would
    # fill only the first 200 forever). With the fix the full 1000 still fills.
    m = _mats([100.0] * 12)
    p = compile_portfolio([_strat(limit="150", qty=1000.0)], m,
                          options={"use_prev_bar_for_entries": False}, initial_capital=1e8)
    st = run_simulation(p, selector_mode="realtest", options={
        "liquidate_on_end": True, "max_volume_participation": 0.1,
        "volume_overflow": "spill", "entry_order_days": 50,
        "max_same_cat": 1, "symbol_categories": np.array([0], dtype=np.int32),
    })
    assert abs(_total(st) - 1000.0) < 1e-6


import pytest


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_spill_market_remainder_skips_a_missing_open(bar_core):
    # SPILL-2: a carried market remainder on a bar with a NaN open filled at NaN; cash went
    # NaN and the accounting audit raised. It now waits for the next priced bar.
    m = _mats([100.0] * 12)
    m["O"][2, 0] = np.nan
    p = compile_portfolio([_strat(limit=None, qty=1000.0)], m, options={"use_prev_bar_for_entries": False},
                          initial_capital=1e8)
    st = run_simulation(p, selector_mode="realtest", options={
        "liquidate_on_end": True, "max_volume_participation": 0.1, "entry_order_days": 50,
        "volume_overflow": "spill", "data_validation_mode": "warn",
        "bar_core": bar_core})
    assert abs(_total(st) - 1000.0) < 1e-6
    assert np.all(np.isfinite(st.equity_curves))


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_spill_close_phase_remainder_carries_on_its_bar(bar_core):
    # SPILL-3: a ThisClose fill's spill remainder is created in the close phase, after the
    # bar's carry, so for one bar it was neither pending nor filled: 250 shares at 100 a bar
    # took bars 1, 3 and 4 instead of 1, 2 and 3.
    from photontest import AdvancedStrategy

    d = 3
    px = np.full((d, 1), 100.0)
    m = {"O": px, "H": px.copy(), "L": px.copy(), "C": px.copy(), "V": np.full((d, 1), 1000.0),
         "is_in_universe": np.ones((d, 1), dtype=bool), "sig": np.asarray([[False], [True], [False]])}
    s = AdvancedStrategy(name="S", side="long", entry_setup="sig", entry_time="this_close", exit_rule="False",
                         max_positions=1, qty_type="shares", quantity=250.0)
    p = compile_portfolio([s], m, options={"use_prev_bar_for_entries": False}, initial_capital=1e8)
    st = run_simulation(p, selector_mode="realtest", options={
        "liquidate_on_end": False, "max_volume_participation": 0.1, "entry_order_days": 50,
        "volume_overflow": "spill", "bar_core": bar_core})
    assert float(st.shares[0, 0]) == 200.0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_spill_this_close_remainder_fills_in_the_close_phase(bar_core):
    # SPILL-4: under the RealTest ThisClose deferral a ThisClose remainder used to fill in
    # the pre-allocation resting pass at the bar's close price, so that bar's intrabar stop
    # already closed it (200 shares). It now fills in the close phase like the strategy's
    # other ThisClose fills: the stop closes the first 100-share slice and cancels the rest.
    from photontest import AdvancedStrategy

    o = np.asarray([[100.0], [100.0], [105.0], [100.0]])
    c = np.asarray([[100.0], [100.0], [110.0], [100.0]])
    m = {"O": o, "H": np.maximum(o, c) + 1.0, "L": np.asarray([[99.0], [99.0], [85.0], [99.0]]), "C": c,
         "V": np.full((4, 1), 1000.0), "is_in_universe": np.ones((4, 1), dtype=bool),
         "sig": np.asarray([[False], [True], [False], [False]])}
    s = AdvancedStrategy(name="S", side="long", entry_setup="sig", entry_time="this_close", exit_rule="False",
                         exit_stop="90", max_positions=1, qty_type="shares", quantity=250.0)
    p = compile_portfolio([s], m, options={"use_prev_bar_for_entries": False}, initial_capital=1e8)
    st = run_simulation(p, selector_mode="realtest", options={
        "liquidate_on_end": False, "max_volume_participation": 0.1, "entry_order_days": 50,
        "volume_overflow": "spill", "bar_core": bar_core})
    assert [float(t["qty_out"]) for t in st.trades[0]] == [100.0]
    assert not bool(st.active[0, 0])
    assert not bool(st.pend_entry[0, 0])


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_clocked_spill_remainder_keeps_its_limit_price(bar_core):
    # SPILL-8: a clocked limit order's spill remainder lost its stored prices (fill_time
    # stored none on the scheduled fill; the resting pass cleared them after a slice), so
    # it later filled as a market order at 200 although its limit is 150.
    import pandas as pd

    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest

    labels = pd.DatetimeIndex([f"2025-01-{d:02d} {h:02d}:00" for d in (6, 7, 8) for h in (9, 10, 11)])
    rows = []
    for label in labels:
        px = 200.0 if (label.day == 7 and label.hour >= 10) else 100.0
        rows.append((px, px + 1.0, px - 1.0, px, 1000.0, 1.0 if label.day == 6 else 0.0))
    frame = pd.DataFrame(rows, index=pd.MultiIndex.from_product([labels, ["A"]], names=["date", "symbol"]),
                         columns=["O", "H", "L", "C", "V", "sig"])
    frame.attrs.update(timeframe="1h", bar_label="end")
    strategy = AdvancedStrategy(name="S", side="long", decision_timeframe="1d", entry_setup="sig > 0",
                                entry_limit="150", exit_rule="False", qty_type="shares", quantity=250.0,
                                max_positions=1)
    result = run_backtest([strategy], frame, initial_capital=1e8, options={
        # three declared bars per day: day 6 completes at its own last bar (D17 Q6)
        "timeframe": "1h", "bars_per_session": 3, "liquidate_on_end": True, "time_index_guard": "off",
        "fee_bps": 0.0, "slippage_bps": 0.0, "allocator_mode": "realtest", "selector_mode": "realtest",
        "max_volume_participation": 0.1, "volume_overflow": "spill",
        "bar_core": bar_core})
    result = result[0] if isinstance(result, list) else result
    assert [(float(t["qty_in"]), float(t["entry_price"])) for t in result["trades"]] == [(100.0, 100.0)]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_spill_remainder_rounds_at_its_own_order_bar(bar_core):
    # SPILL-7: a remainder kept the slot's stale order metadata: its QtyRound row came from
    # the slot's last pending order (row 0 here, step 1000), so the 150-share remainder
    # rounded to 0 and never filled. It now rounds at its own order's bar (step 1).
    from photontest import AdvancedStrategy

    d = 4
    px = np.full((d, 1), 100.0)
    m = {"O": px, "H": px + 1.0, "L": px - 1.0, "C": px.copy(), "V": np.full((d, 1), 1000.0),
         "is_in_universe": np.ones((d, 1), dtype=bool), "sig": np.asarray([[False], [True], [False], [False]]),
         "qr": np.asarray([[1000.0], [1.0], [1.0], [1.0]])}
    s = AdvancedStrategy(name="S", side="long", entry_setup="sig", exit_rule="False", max_positions=1,
                         qty_type="shares", quantity=250.0, qty_round="qr")
    p = compile_portfolio([s], m, options={"use_prev_bar_for_entries": False}, initial_capital=1e8)
    st = run_simulation(p, selector_mode="realtest", options={
        "liquidate_on_end": False, "max_volume_participation": 0.1, "entry_order_days": 50,
        "volume_overflow": "spill", "bar_core": bar_core})
    assert float(st.shares[0, 0]) == 250.0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_spill_remainder_takes_no_fill_on_a_zero_volume_bar(bar_core):
    # SPILL-10: a zero-volume bar is a zero participation budget; it used to lift the cap,
    # so the 800-share remainder filled in full (RealTest takes no fill there). D8: the budget is the
    # previous bar's volume: 200 on bar 1, none on the zero-volume bar 2 nor on bar 3 (after it), 200 on bar 4.
    m = _mats([100.0] * 5)
    m["V"][2, 0] = 0.0
    p = compile_portfolio([_strat(limit=None)], m, options={"use_prev_bar_for_entries": False}, initial_capital=1e8)
    st = run_simulation(p, selector_mode="realtest", options={
        "liquidate_on_end": False, "max_volume_participation": 0.1, "entry_order_days": 50,
        "volume_overflow": "spill", "bar_core": bar_core})
    assert float(st.shares[0, 0]) == 400.0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_spill_limit_remainder_keeps_its_creation_limit_when_the_limit_row_goes_nan(bar_core):
    # SPILL-9: a limit order's remainder is the same working order: it keeps the limit it was
    # created with (150) and never turns into a market order, so a later NaN limit row does not
    # touch it: 200 a bar on bars 0-4 fill the 1000 shares.
    m = _mats([100.0] * 6)
    m["lim"] = np.full((6, 1), 150.0)
    m["lim"][2:5, 0] = np.nan
    p = compile_portfolio([_strat(limit="lim", qty=1000.0)], m, options={"use_prev_bar_for_entries": False},
                          initial_capital=1e8)
    st = run_simulation(p, selector_mode="realtest", options={
        "liquidate_on_end": False, "max_volume_participation": 0.1, "entry_order_days": 50,
        "volume_overflow": "spill", "bar_core": bar_core})
    assert st.shares[0, 0] == pytest.approx(1000.0)
    assert {t["entry_kind"] for t in st.trades[0]} <= {"limit"}
    assert st.core_path == ("core" if bar_core == "auto" else "loop") or bar_core == "off"
