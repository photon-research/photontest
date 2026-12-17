"""0.10.0 engine batch review fixes: scenario tests on both engines (loop and core)."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


class _S:
    pass


def _strat(name="s", setup="entry", qty=1000.0, **fields):
    s = _S()
    s.name = name
    s.side = "long"
    s.max_positions = 2
    s.qty_type = "shares"
    s.quantity = qty
    s.entry_setup = setup
    s.setup_score = "1"
    s.entry_limit = None
    s.entry_stop = None
    s.exit_rule = "0"
    s.entry_time = "next_open"
    for key, value in fields.items():
        setattr(s, key, value)
    return s


def _mats(d, n, *, volume=2000.0, entries=None):
    c = np.full((d, n), 100.0)
    mats = {"O": c.copy(), "H": c + 0.5, "L": c - 0.5, "C": c.copy(), "V": np.full((d, n), volume),
            "is_in_universe": np.ones((d, n), dtype=bool)}
    for name, cells in (entries or {}).items():
        m = np.zeros((d, n), bool)
        for row, col in cells:
            m[row, col] = True
        mats[name] = m
    return mats


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_fill_price_spill_remainder_fills_only_what_is_left(bar_core):
    # Codex 1: with QtyPrice FillPrice each remainder attempt re-sized the original 1,000 shares
    mats = _mats(12, 1, entries={"entry": [(0, 0)]})
    p = compile_portfolio([_strat(qty_price="fill_price")], mats,
                          options={"use_prev_bar_for_entries": False}, initial_capital=1e8)
    st = run_simulation(p, selector_mode="realtest", options={
        "liquidate_on_end": False, "max_volume_participation": 0.1, "volume_overflow": "spill",
        "entry_order_days": 50, "bar_core": bar_core})
    assert float(st.shares[0, 0]) == 1000.0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_resting_fill_price_order_keeps_qty_final(bar_core):
    # Codex 3: a resting FillPrice limit order re-sized at its fill dropped QtyFinal (100 not 10)
    mats = _mats(6, 1, entries={"entry": [(0, 0)]})
    mats["L"][3, 0] = 94.0
    s = _strat(qty=100.0, qty_price="fill_price", qty_final="10", entry_limit="95", entry_time=None)
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e6)
    st = run_simulation(p, selector_mode="realtest", options={
        "liquidate_on_end": False, "entry_order_days": 5, "bar_core": bar_core})
    assert (int(st.entry_bar_idx[0, 0]), float(st.shares[0, 0])) == (3, 10.0)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_money_cap_holds_a_carried_working_order(bar_core):
    # Claude carry_money: L's limit order (10 x 95 = 950) rests from bar 0; M (10 x 100) set up
    # on bar 1 must not pass MaxInvested 1,500 (the book ended at 1,950)
    mats = _mats(5, 2, volume=1e7, entries={"e0": [(0, 0)], "e1": [(1, 1)]})
    mats["L"][2, 0] = 94.0
    a = _strat("L", "e0", 10.0, max_positions=1, entry_limit="95", entry_time=None)
    b = _strat("M", "e1", 10.0, max_positions=1)
    p = compile_portfolio([a, b], mats, options={"use_prev_bar_for_entries": True}, initial_capital=1e5)
    st = run_simulation(p, selector_mode="realtest", options={
        "liquidate_on_end": False, "entry_order_days": 3, "max_invested": 1500.0, "bar_core": bar_core,
        "use_prev_bar_for_entries": True})
    assert st.active.astype(int).tolist() == [[1, 0], [0, 0]]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_money_cap_holds_a_spill_remainder(bar_core):
    # Claude spill_money: A (1,000 x 100) fills 200 a bar; its remainder holds money, so B
    # (another 100,000) must not pass MaxInvested 150,000 (the book ended at 200,000)
    mats = _mats(12, 2, entries={"entry": [(0, 0), (2, 1)]})
    p = compile_portfolio([_strat(max_positions=3)], mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=1e8)
    st = run_simulation(p, selector_mode="realtest", options={
        "liquidate_on_end": False, "max_volume_participation": 0.1, "volume_overflow": "spill",
        "max_invested": 150000.0, "bar_core": bar_core})
    assert st.shares[0].tolist() == [1000.0, 0.0]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_pyramid_room_values_a_queued_thisclose_limit_at_its_limit(bar_core):
    # the queued ThisClose limit order (100 x 130) reserves 13,000, not 10,000 at the close
    # mark: 10,000 held + 10,000 add + 13,000 > 31,000, so the add is refused
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from test_p5_pyramiding import _book, _strat as _pstrat

    closes = [[100.0, 100.0]] * 4
    p = _pstrat(max_pyramid=1)
    q = _pstrat()
    q.entry_time = "this_close"
    q.entry_limit = "130"
    entries = [[[1, 0], [0, 0], [1, 0], [0, 0]], [[0, 0], [0, 0], [0, 1], [0, 0]]]
    st = _book([p, q], closes, entries, max_long_invested=31_000.0, bar_core=bar_core)
    assert bool(st.active[1, 1])
    assert int(st.pyramid_level[0, 0]) == 0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_a_partial_position_and_its_remainder_take_one_slot(bar_core):
    # Claude spill_slots: A fills 200 a bar with its remainder working; under MaxPositions 2
    # B (set up on bar 2) must enter (the partial position took two slots)
    mats = _mats(12, 2, entries={"entry": [(0, 0), (2, 1)]})
    p = compile_portfolio([_strat(max_positions=2)], mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=1e8)
    st = run_simulation(p, selector_mode="realtest", options={
        "liquidate_on_end": False, "max_volume_participation": 0.1, "volume_overflow": "spill",
        "entry_order_days": 50, "bar_core": bar_core})
    assert st.shares[0].tolist() == [1000.0, 1000.0]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_ordersum_reads_a_zero_limit_leg_as_absent(bar_core):
    # Codex 4: a resting stop order with EntryLimit 0 is a stop order at 105 (defect C); the
    # core's OrderSum price read the 0 leg as no price, so the second symbol was not skipped
    mats = _mats(5, 2, volume=1e7, entries={"entry": [(0, 0), (1, 1)]})
    s = _strat(qty=100.0, entry_stop="105", entry_limit="0", entry_time=None,
               setup_skip="OrderSum(Side * FillFraction) > 0.05")
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e5)
    st = run_simulation(p, selector_mode="sequential", options={
        "liquidate_on_end": False, "entry_order_days": 10, "bar_core": bar_core})
    assert st.pend_entry.astype(int).tolist() == [[1, 0]]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("selector", ["sequential", "realtest"])
@pytest.mark.parametrize("qty_final, expected", [(None, 25.0), ("0.15", 37.0)])
def test_a_repriced_fill_price_order_keeps_its_fill_price_size(bar_core, selector, qty_final, expected):
    # A resting FillPrice limit order (10% of 10,000; the limit 50 sized it at 20) fills at the gapped open 40:
    # 25 shares (QtyFinal 15%: 37). Its size-priced slip (Shares * 0.01) prices it again; that keeps the
    # fill-price size, clipped again to the cash. The loop under Python selectors went back to the order's
    # 20 (30 with QtyFinal) and the core dropped QtyFinal (25).
    mats = _mats(6, 1, volume=1e9, entries={"entry": [(0, 0)]})
    mats["O"][3, 0], mats["L"][3, 0] = 40.0, 39.0
    s = _strat(qty=0.1, qty_type="percent", qty_price="fill_price", entry_limit="50", entry_time=None,
               max_positions=1, limit_slip="Shares * 0.01", open_slip="Shares * 0.01")
    if qty_final is not None:
        s.qty_final = qty_final
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e4)
    st = run_simulation(p, selector_mode=selector, options={
        "liquidate_on_end": False, "entry_order_days": 5, "qty_round_step": 1.0, "bar_core": bar_core})
    if bar_core == "auto":
        assert st.core_path == "core"
    assert (int(st.entry_bar_idx[0, 0]), float(st.shares[0, 0])) == (3, expected)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("selector", ["sequential", "realtest"])
def test_a_repriced_fill_price_order_is_clipped_on_its_fill_row_grid(bar_core, selector):
    # QtyRound 6 on the creation row and 1 on the fill row. The whole 10,000 buys 250 at the gapped open 40; the
    # size-priced slip prices them at 42.50, so the cash clip leaves 235.29, floored on the fill row's grid (as
    # the order was sized there): 235. Sequential selection floored it on the creation row's grid (234).
    mats = _mats(6, 1, volume=1e9, entries={"entry": [(0, 0)]})
    mats["O"][3, 0], mats["L"][3, 0] = 40.0, 39.0
    mats["qr"] = np.where(np.arange(6)[:, None] < 3, 6.0, 1.0)
    s = _strat(qty=1.0, qty_type="percent", qty_price="fill_price", entry_limit="50", entry_time=None,
               max_positions=1, qty_round="qr", limit_slip="Shares * 0.01", open_slip="Shares * 0.01")
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e4)
    st = run_simulation(p, selector_mode=selector, options={
        "liquidate_on_end": False, "entry_order_days": 5, "bar_core": bar_core})
    if bar_core == "auto":
        assert st.core_path == "core"
    assert (int(st.entry_bar_idx[0, 0]), float(st.shares[0, 0])) == (3, 235.0)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("selector, expected", [("sequential", 24.5), ("realtest", 25.0)])
def test_a_ceil_rounded_spill_remainder_never_passes_its_order(bar_core, selector, expected):
    # QtyFinal 25 shares, QtyRound 1 with ceil. The volume cap (10% of the previous bar's 125) fills 12.5 at the
    # gapped open 40; the 12.5 left fills on the next bar. Sequential selection rounded that remainder up to 13
    # (25.5 in all); rounded up past what is left of the order, it is floored to the grid instead (12). RealTest
    # keeps the frozen 12.5.
    mats = _mats(6, 1, volume=1e9, entries={"entry": [(0, 0)]})
    mats["O"][3:, 0] = mats["C"][3:, 0] = 40.0
    mats["H"][3:, 0], mats["L"][3:, 0] = 40.5, 39.5
    mats["V"][2, 0] = 125.0
    s = _strat(qty=100.0, qty_final="25", entry_limit="50", entry_time=None, max_positions=1)
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e4)
    st = run_simulation(p, selector_mode=selector, options={
        "liquidate_on_end": False, "entry_order_days": 5, "qty_round_step": 1.0, "qty_round_mode": "ceil",
        "max_volume_participation": 0.1, "volume_overflow": "spill", "bar_core": bar_core})
    if bar_core == "auto":
        assert st.core_path == "core"
    assert (int(st.entry_bar_idx[0, 0]), float(st.shares[0, 0])) == (3, expected)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("selector", ["sequential", "realtest"])
def test_a_leveraged_repriced_fill_leaves_room_for_its_commission(bar_core, selector):
    # 1,000 at 2x: a resting FillPrice buy fills at the gapped open 40, sized to the 2,000 of buying power (50). Its
    # size-priced slip (Shares * 0.02) prices it at 41, and the clip again there kept 48: 1,968 plus the 50
    # commission spent 2,018. The commission now counts against the buying power, as against the cash: 47.
    mats = _mats(6, 1, volume=1e9, entries={"entry": [(0, 0)]})
    mats["O"][3, 0], mats["L"][3, 0] = 40.0, 39.0
    s = _strat(qty=1000.0, qty_price="fill_price", entry_limit="50", entry_time=None, max_positions=1,
               limit_slip="Shares * 0.02", open_slip="Shares * 0.02")
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e3)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = run_simulation(p, selector_mode=selector, options={
            "liquidate_on_end": False, "entry_order_days": 5, "qty_round_step": 1.0, "enable_leverage": True,
            "max_leverage": 2.0, "fee_model": "commission", "commission_fixed": 50.0, "bar_core": bar_core})
    if bar_core == "auto":
        assert st.core_path == "core"
    assert (int(st.entry_bar_idx[0, 0]), float(st.shares[0, 0])) == (3, 47.0)
    assert float(st.fill_price_exec[0, 0]) * 47.0 + 50.0 <= 2000.0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("selector", ["sequential", "realtest"])
def test_a_route_slip_reprice_to_a_negative_price_refuses_the_fill(bar_core, selector):
    # The 25-share order of the test above with OpenSlip -2 * Shares: the gapped open 40 prices again at -10. The
    # long filled there and credited 250 to the cash; the fill is refused, as any fill a size-priced cost prices
    # at or below zero, and the order stays until it expires.
    mats = _mats(6, 1, volume=1e9, entries={"entry": [(0, 0)]})
    mats["O"][3, 0], mats["L"][3, 0] = 40.0, 39.0
    s = _strat(qty=0.1, qty_type="percent", qty_price="fill_price", entry_limit="50", entry_time=None,
               max_positions=1, limit_slip="-2 * Shares", open_slip="-2 * Shares")
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e4)
    st = run_simulation(p, selector_mode=selector, options={
        "liquidate_on_end": False, "entry_order_days": 5, "qty_round_step": 1.0, "bar_core": bar_core})
    assert not st.active[0, 0]
    assert float(st.shares[0, 0]) == 0.0
    assert float(st.cash[0]) == 1e4
    assert any(w.get("handler") == "nonpositive_fill_price" for w in st.runtime_warnings)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_a_leveraged_buying_power_clip_floors_to_the_quantity_grid(bar_core):
    # 1,000 at 2x: two RealTest market orders for 10 shares, sized at the close 100, both open at 150. The first
    # spends 1,500; the buying power left buys 500 / 150 = 3.33 of the second, a fraction the clip kept on the
    # 1-share QtyRound grid. It is floored to the grid, as the cash clip is: 3.
    mats = _mats(6, 2, volume=1e9, entries={"entry": [(2, 0), (2, 1)]})
    for k in ("O", "C", "H", "L"):
        mats[k][3:, :] = 150.0
    s = _strat(qty=10.0, max_positions=2)
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e3)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = run_simulation(p, selector_mode="realtest", options={
            "liquidate_on_end": False, "qty_round_step": 1.0, "enable_leverage": True, "max_leverage": 2.0,
            "bar_core": bar_core})
    if bar_core == "auto":
        assert st.core_path == "core"
    assert st.entry_bar_idx[0].tolist() == [3, 3]
    assert st.shares[0].tolist() == [10.0, 3.0]


def _leveraged(bar_core, **options):
    return {"bar_core": bar_core, "liquidate_on_end": False, "qty_round_step": 1.0, "enable_leverage": True,
            "max_leverage": 2.0, "fee_model": "commission", **options}


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("selector", ["sequential", "realtest"])
def test_same_bar_commissions_come_off_the_leveraged_buying_power(bar_core, selector):
    # 1,000 at 2x, two buys of 10 at 100 on one bar, 60 commission each. The first spends 1,060; the 940 left buys
    # 8 with its own 60 (860). The buying power counted only the first one's principal, so the second bought 9
    # (2,020 in all).
    mats = _mats(5, 2, volume=1e9, entries={"entry": [(0, 0), (0, 1)]})
    p = compile_portfolio([_strat(qty=10.0)], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e3)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = run_simulation(p, selector_mode=selector, options=_leveraged(bar_core, commission_fixed=60.0))
    if bar_core == "auto":
        assert st.core_path == "core"
    assert st.entry_bar_idx[0].tolist() == [1, 1]
    assert st.shares[0].tolist() == [10.0, 8.0]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("selector", ["sequential", "realtest"])
def test_a_capital_sized_leveraged_fill_leaves_room_for_its_commission(bar_core, selector):
    # 1,000 with capital_factor 1.5 at 2x buys up to 3,000: 30 at 100 and the 50 commission spent 3,050; 29 fit.
    mats = _mats(5, 1, volume=1e9, entries={"entry": [(0, 0)]})
    p = compile_portfolio([_strat(qty=30.0, max_positions=1)], mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=1e3)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = run_simulation(p, selector_mode=selector, options=_leveraged(
            bar_core, commission_fixed=50.0, capital_factor=1.5))
    if bar_core == "auto":
        assert st.core_path == "core"
    assert (int(st.entry_bar_idx[0, 0]), float(st.shares[0, 0])) == (1, 29.0)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_a_leveraged_pyramid_add_leaves_room_for_its_commission(bar_core):
    # 1,000 at 2x, 50 commission: 10 at 100 opens on bar 1 (1,050). The add on bar 3's signal has 1,900 less the
    # 1,000 held: 900 buys 9, and its commission took the spending to 950. With the commission it buys 8.
    mats = _mats(6, 1, volume=1e9, entries={"entry": [(0, 0), (3, 0)]})
    s = _strat(qty=10.0, max_positions=1, allow_pyramid=True, max_pyramid=1)
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e3)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = run_simulation(p, selector_mode="realtest", options=_leveraged(bar_core, commission_fixed=50.0))
    if bar_core == "auto":
        assert st.core_path == "core"
    assert (int(st.pyramid_level[0, 0]), float(st.shares[0, 0])) == (1, 18.0)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("selector", ["sequential", "realtest"])
def test_a_route_slip_estimate_at_a_negative_price_refuses_the_fill(bar_core, selector):
    # A percent-sized FillPrice buy with OpenSlip -50 opens at 40: the price before sizing is already -10. It sized
    # to zero and reported qty_zero_after_sizing; it is a nonpositive fill price, warned (raised when strict).
    mats = _mats(6, 1, volume=1e9, entries={"entry": [(0, 0)]})
    mats["O"][3, 0], mats["L"][3, 0] = 40.0, 39.0
    s = _strat(qty=0.1, qty_type="percent", qty_price="fill_price", entry_limit="50", entry_time=None,
               max_positions=1, limit_slip="-50", open_slip="-50")
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e4)
    options = {"liquidate_on_end": False, "entry_order_days": 5, "qty_round_step": 1.0, "bar_core": bar_core}
    st = run_simulation(p, selector_mode=selector, options=options)
    assert float(st.shares[0, 0]) == 0.0 and float(st.cash[0]) == 1e4
    assert any(w.get("handler") == "nonpositive_fill_price" for w in st.runtime_warnings)
    with pytest.raises(RuntimeError, match="nonpositive_fill_price"):
        run_simulation(compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e4),
                       selector_mode=selector, options={**options, "strict_exceptions": True})


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_caps_read_the_fill_price_of_earlier_fills(bar_core):
    # 3,000 cash, MaxInvested 2,200: two OrderPrice buys of 10 at 100 both open at 150. The first committed 1,500,
    # what it cost; the second (1,000 at its order price) would pass the cap, so it is rejected. Read at the order
    # price (2,000), both filled.
    mats = _mats(5, 2, volume=1e9, entries={"entry": [(0, 0), (0, 1)]})
    for k in ("O", "C", "H", "L"):
        mats[k][1:, :] = 150.0
    p = compile_portfolio([_strat(qty=10.0, qty_price="order_price")], mats,
                          options={"use_prev_bar_for_entries": False}, initial_capital=3e3)
    st = run_simulation(p, selector_mode="sequential", options={
        "liquidate_on_end": False, "max_invested": 2200.0, "bar_core": bar_core})
    if bar_core == "auto":
        assert st.core_path == "core"
    assert st.shares[0].tolist() == [10.0, 0.0]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_a_refused_close_exit_keeps_its_slot(bar_core):
    # MaxPositions 1, ThisClose entries and a static ThisClose ExitRule, RealTest turns. A, held from bar 0, exits at
    # bar 1's close, but CloseSlip 110 prices that exit at -10: refused, A is held. Its slot was released before the
    # exit was priced, so B entered at the same close and both stayed open.
    mats = _mats(5, 2, volume=1e9, entries={"entry": [(0, 0), (1, 1)], "xr": [(r, 0) for r in range(1, 5)]})
    s = _strat(qty=10.0, max_positions=1, entry_time="this_close", exit_rule="xr", exit_time="this_close",
               close_slip="110")
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e5)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = run_simulation(p, selector_mode="realtest", options={
            "liquidate_on_end": False, "rt_selection_mode": "turns", "bar_core": bar_core})
    assert st.active[0].tolist() == [True, False]
    assert st.entry_bar_idx[0].tolist() == [0, -1]
    assert any(w.get("handler") == "nonpositive_fill_price" for w in st.runtime_warnings)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("open_2, low_2, fill", [(103.0, 99.5, 101.0), (95.0, 94.0, 96.0)])
def test_a_resting_limit_order_slips_from_its_own_stored_level(bar_core, open_2, low_2, fill):
    # EntryLimit If(BarNum == 1, 100, 105) rests the bar 1 order at 100 for 5 days; LimitSlip = OpenSlip =
    # FillPrice / 100, where FillPrice is the order price. It fills on bar 2 at 100 (or the gap open 95) and slips 1.00
    # from its stored 100. The slip read today's formula output, 105: 101.05 and 96.05.
    import pandas as pd
    import warnings
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest
    o, c = [100.0, 102.0, open_2, 100.0, 100.0, 100.0], [100.0, 102.0, 100.0, 100.0, 100.0, 100.0]
    h = [max(a, b) + 1 for a, b in zip(o, c)]
    lo = [min(a, b) - 1 for a, b in zip(o, c)]
    lo[1], lo[2] = 101.0, low_2
    frame = pd.DataFrame(dict(O=o, H=h, L=lo, C=c, V=1e9), index=pd.MultiIndex.from_product(
        [pd.bdate_range("2024-01-02", periods=6), ["A"]], names=["date", "symbol"]))
    s = AdvancedStrategy(name="S", side="long", entry_setup="BarNum == 1", entry_time="intraday",
                         entry_limit="If(BarNum == 1, 100, 105)", exit_rule="BarsHeld >= 9", qty_type="shares",
                         quantity=1.0, max_positions=1, limit_slip="FillPrice / 100", open_slip="FillPrice / 100")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_backtest([s], frame, 10_000.0, {
            "timeframe": "1d", "allocator_mode": "realtest", "selector_mode": "realtest", "liquidate_on_end": True,
            "bar_core": bar_core, "entry_order_days": 5, "core": "python"})
    assert [(t["entry_date"], t["entry_price"]) for t in r["trades"]] == [(2, pytest.approx(fill, abs=1e-9))]


def _er_mats(mats):
    d, n = mats["C"].shape
    zeros = np.zeros((d, n))
    return {**mats, "SpreadBps": zeros.copy(), "HaltState": zeros.copy(), "LuldState": zeros.copy(),
            "CanShort": np.ones((d, n)), "BorrowFee": zeros.copy(), "SsrActive": zeros.copy()}


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_a_halted_close_exit_keeps_its_slot_without_pricing(bar_core):
    # The refused-close-exit fixture under event realism: A is halted at bar 1 with no spread. Its close exit is held
    # by the halt before it is priced, so it keeps its slot and B does not enter. The slot check priced the exit
    # anyway and raised on the missing spread.
    mats = _er_mats(_mats(5, 2, volume=1e9, entries={"entry": [(0, 0), (1, 1)], "xr": [(r, 0) for r in range(1, 5)]}))
    mats["HaltState"][1, 0], mats["SpreadBps"][1, 0] = 1.0, np.nan
    s = _strat(qty=10.0, max_positions=1, entry_time="this_close", exit_rule="xr", exit_time="this_close")
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e5)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = run_simulation(p, selector_mode="realtest", options={
            "liquidate_on_end": False, "rt_selection_mode": "turns", "event_realism": True, "bar_core": bar_core})
    assert [int(r["symbol_idx"]) for r in st.trades[0]] == [0]  # B never entered (it does without the halt)
    assert st.active[0].tolist() == [False, False]  # A exits at bar 2's close, after the halt


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_a_pyramid_add_commission_comes_off_the_next_add(bar_core):
    # 1,000 at 2x, 60 commission: two 5-share longs at 100 open on bar 1 (equity 880, buying power 760). Both add 5
    # on bar 3's close: the first spends 560, leaving 200 for the second, 1 with its commission. The second saw 260
    # and bought 2 (820 in all).
    mats = _mats(5, 2, volume=1e9, entries={"entry": [(0, 0), (0, 1), (2, 0), (2, 1)]})
    s = _strat(qty=5.0, max_positions=2, allow_pyramid=True, max_pyramid=1)
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e3)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = run_simulation(p, selector_mode="realtest", options=_leveraged(bar_core, commission_fixed=60.0))
    if bar_core == "auto":
        assert st.core_path == "core"
    assert st.shares[0].tolist() == [10.0, 6.0]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_separate_account_capital_sizing_sees_same_bar_commissions(bar_core):
    # Separate accounts, 2,000 cash, 1,000 fixed sizing capital, 60 commission: two 5-share buys at 100 on one bar.
    # The first spends 560; the 440 left buys 3 with its commission. The budget subtracted only the first one's
    # marks (500), so the second bought 4 (1,020 in all).
    mats = _mats(5, 2, volume=1e9, entries={"entry": [(0, 0), (0, 1)]})
    p = compile_portfolio([_strat(qty=5.0)], mats, options={"use_prev_bar_for_entries": False}, initial_capital=2e3)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = run_simulation(p, selector_mode="realtest", options={
            "liquidate_on_end": False, "qty_round_step": 1.0, "shared_cash": False, "fixed_sizing_capital": 1000.0,
            "fee_model": "commission", "commission_fixed": 60.0, "bar_core": bar_core})
    if bar_core == "auto":
        assert st.core_path == "core"
    assert st.shares[0].tolist() == [5.0, 3.0]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_a_pyramid_add_priced_below_zero_is_a_nonpositive_fill_price(bar_core):
    # A long held from bar 1 adds on bar 3's close 40 (its setup on bar 2) with CloseSlip -50: the price before sizing
    # is -10. The add was skipped silently; it is a nonpositive fill price, warned (raised when strict).
    mats = _mats(5, 1, volume=1e9, entries={"entry": [(0, 0), (2, 0)]})
    mats["C"][3, 0], mats["L"][3, 0] = 40.0, 39.5
    s = _strat(qty=5.0, max_positions=1, allow_pyramid=True, max_pyramid=1, close_slip="-50")
    options = {"liquidate_on_end": False, "bar_core": bar_core}
    st = run_simulation(compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e4),
                        selector_mode="realtest", options=options)
    assert float(st.shares[0, 0]) == 5.0
    assert any(w.get("handler") == "nonpositive_fill_price" for w in st.runtime_warnings)
    with pytest.raises(RuntimeError, match="nonpositive_fill_price"):
        run_simulation(compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e4),
                       selector_mode="realtest", options={**options, "strict_exceptions": True})
