"""P2-C3 Slice 1: opt-in fill latency for MARKET entries (byte-identity-preserving).

A market entry decided on bar t fills on bar t+fill_latency_bars at that bar's open, via a dedicated
latent queue (separate from pend_entry). Default 0 => off => byte-identical. Stop/limit unaffected.
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _mats(d=6, n=1):
    closes = np.array([[100.0 + i] for i in range(d)], dtype=np.float64)  # rising, distinct per bar
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    return {"O": closes.copy(), "H": closes + 0.5, "L": closes - 0.5, "C": closes.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry,
            "V": np.full((d, n), 1e6, dtype=np.float64)}


def _strat(side="long"):
    class _S:
        name = "s"; max_positions = 1
        qty_type = "shares"; quantity = 1.0
        entry_setup = "entry"; setup_score = "1"
        entry_limit = None; entry_stop = None; exit_rule = "0"
    _S.side = side
    return _S()


def _run(*, latency=None, d=6, mats=None):
    mats = mats if mats is not None else _mats(d=d)
    p = compile_portfolio([_strat()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e7)
    opts = {"liquidate_on_end": True}
    if latency is not None:
        opts["fill_latency_bars"] = latency
    return run_simulation(p, selector_mode="realtest", options=opts)


def _first_trade(st):
    t = st.trades[0]
    return t[0] if t else None


def test_off_is_byte_identical():
    on = _run(latency=0)
    bare = _run(latency=None)  # option absent
    np.testing.assert_array_equal(on.equity_curves, bare.equity_curves)
    t_on, t_bare = _first_trade(on), _first_trade(bare)
    assert (t_on is None) == (t_bare is None)
    if t_on is not None:
        assert t_on["entry_date"] == t_bare["entry_date"]
        assert t_on["entry_price"] == t_bare["entry_price"]


def test_negative_and_garbage_latency_behave_as_off():
    base = _first_trade(_run(latency=0))
    for bad in (-3, "abc", None):
        # None means option absent (handled by _run); -3/"abc" coerce/clamp to 0
        if bad is None:
            continue
        t = _first_trade(_run(latency=bad))
        assert t["entry_date"] == base["entry_date"]


def test_latency_shifts_fill_bar_by_n():
    base = _first_trade(_run(latency=0))
    assert base is not None, "baseline market entry should fill"
    base_bar = int(base["entry_date"])
    for n in (1, 2, 3):
        t = _first_trade(_run(latency=n, d=8))
        assert t is not None, f"latency={n} entry should still fill within the run"
        assert int(t["entry_date"]) == base_bar + n  # fill bar = signal-fill bar + N


def test_latency_fills_at_later_bars_price():
    # rising prices => a later fill bar means a higher entry price
    base = _first_trade(_run(latency=0))
    lagged = _first_trade(_run(latency=3, d=8))
    assert lagged["entry_price"] > base["entry_price"]


def test_latency_longer_than_backtest_no_fill():
    # latency window extends past the run => latent order flushed at end-of-backtest, no trade
    st = _run(latency=10, d=4)
    assert _first_trade(st) is None
    # and no dangling latent state
    assert not bool(st.latent_entry.any())


def test_equity_curve_finite_with_latency():
    st = _run(latency=2, d=8)
    assert np.all(np.isfinite(st.equity_curves))


def _latency_run(mats, latency, **strategy):
    s = _strat()
    for key, value in strategy.items():
        setattr(s, key, value)
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e7)
    return run_simulation(p, selector_mode="realtest",
                          options={"liquidate_on_end": True, "fill_latency_bars": latency})


def test_latent_fill_is_held_on_its_fill_bar():
    # The latent order fills at the fill bar's open before that bar's intrabar exits,
    # so a stop hit on the fill bar exits there (it used to be booked after the bar's exits).
    base_bar = int(_first_trade(_run(latency=0))["entry_date"])
    mats = _mats(d=8)
    fill_bar = base_bar + 1
    mats["L"][fill_bar, 0] = 90.0
    st = _latency_run(mats, 1, exit_stop="FillPrice - 5", exit_stop_time="intraday")
    t = _first_trade(st)
    assert int(t["entry_date"]) == fill_bar
    assert int(t["exit_date"]) == fill_bar
    assert t["exit_kind"] == "stop"


def test_repeated_signal_waits_for_the_latent_order():
    # A signal repeated while the slot holds a latent order must not fill at once.
    base_bar = int(_first_trade(_run(latency=0))["entry_date"])
    mats = _mats(d=8)
    mats["entry"][0:3, 0] = True
    st = _latency_run(mats, 2)
    assert [int(t["entry_date"]) for t in st.trades[0]] == [base_bar + 2]


def test_latent_orders_count_against_max_positions():
    # A's latent order holds the only slot, so B's signal on the next bar is not admitted.
    mats = _mats(d=8, n=2)
    for key in ("O", "H", "L", "C"):
        mats[key] = np.repeat(mats[key][:, :1], 2, axis=1)
    mats["entry"] = np.zeros((8, 2), dtype=bool)
    mats["entry"][0, 0] = True
    mats["entry"][1, 1] = True
    mats["is_in_universe"] = np.ones((8, 2), dtype=bool)
    mats["V"] = np.full((8, 2), 1e6)
    st = _latency_run(mats, 2)
    assert [int(t["symbol_idx"]) for t in st.trades[0]] == [0]


import pytest


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_this_close_latent_order_waits_n_bars(bar_core):
    # Under RealTest a ThisClose market entry goes to the latent queue in the close
    # phase, after the queue had aged for the bar, so it waited N+1 bars (N under the Python
    # selectors). It now fills at the open N bars after its signal bar.
    from photontest import AdvancedStrategy

    d = 6
    px = np.full((d, 1), 100.0)
    mats = {"O": px, "H": px.copy(), "L": px.copy(), "C": px.copy(), "V": np.full((d, 1), 1e6),
            "is_in_universe": np.ones((d, 1), dtype=bool),
            "sig": np.asarray([[False], [True], [False], [False], [False], [False]])}
    s = AdvancedStrategy(name="S", side="long", entry_setup="sig", entry_time="this_close", exit_rule="False",
                         max_positions=1, qty_type="shares", quantity=10.0)
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e6)
    st = run_simulation(p, selector_mode="realtest",
                        options={"liquidate_on_end": True, "fill_latency_bars": 1, "bar_core": bar_core})
    assert [int(t["entry_date"]) for t in st.trades[0]] == [2]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_latent_filled_position_keeps_its_category(bar_core):
    # The category reserved at a latent order's signal was released on that bar and
    # never reserved again, so the filled position held category 0 and a second symbol of
    # the same category entered under MaxSameCategory 1.
    from photontest import AdvancedStrategy

    d, n = 8, 2
    px = np.full((d, n), 100.0)
    sig = np.zeros((d, n), dtype=bool)
    sig[0, 0] = True
    sig[4, 1] = True
    mats = {"O": px, "H": px.copy(), "L": px.copy(), "C": px.copy(), "V": np.full((d, n), 1e6),
            "is_in_universe": np.ones((d, n), dtype=bool), "sig": sig}
    s = AdvancedStrategy(name="A", side="long", entry_setup="sig", exit_rule="False", max_positions=5,
                         qty_type="shares", quantity=10.0, category="1", max_same_cat=1)
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e6)
    st = run_simulation(p, selector_mode="realtest",
                        options={"liquidate_on_end": False, "fill_latency_bars": 2, "bar_core": bar_core})
    assert st.active[0].tolist() == [True, False]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_latent_order_price_reference_is_its_signal_bar_price(bar_core):
    # Under QtyPrice OrderPrice a latent order is sized at its signal bar's order
    # price (100) but its commit had no reference, so the position's order price (here its
    # ordered fraction) used the fill bar's open (101).
    strategy = _strat()
    type(strategy).qty_price = "order_price"
    p = compile_portfolio([strategy], _mats(), options={"use_prev_bar_for_entries": False}, initial_capital=1e7)
    st = run_simulation(p, selector_mode="realtest", options={
        "liquidate_on_end": True, "fill_latency_bars": 1, "bar_core": bar_core})
    trade = _first_trade(st)
    assert trade["entry_price"] == 101.0
    assert trade["fraction"] == pytest.approx(100.0 / 1e7, rel=1e-12)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_liquidate_on_end_clears_the_whole_latent_order(bar_core):
    # The end of the run cleared only the latent flag; the order's age, shares,
    # signal bar and price reference stayed in the final state.
    mats = _mats(d=6)
    mats["entry"][4, 0] = True  # signal on the last-but-one bar: latency 2 runs past the end
    mats["entry"][0, 0] = False
    p = compile_portfolio([_strat()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e7)
    st = run_simulation(p, selector_mode="realtest",
                        options={"liquidate_on_end": True, "fill_latency_bars": 2, "bar_core": bar_core})
    assert st.trades[0] == []
    assert not st.latent_entry.any()
    assert (st.latent_entry_age == 0).all()
    assert (st.latent_entry_shares == 0.0).all()
    assert (st.latent_signal_bar == -1).all()
    assert np.isnan(st.latent_entry_qref).all()



@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_a_leveraged_latent_fill_spends_the_buying_power_at_its_fill_bar_open(bar_core):
    """The book holds 15 A from bar 1; B's market order, decided on bar 3, waits one bar and fills at bar 4's open
    under 2x leverage. A opens bar 4 at 90 (closed at 100), so the buying power there is the open equity 1,350 x 2
    less the longs at the open (1,350): 1,350, 13 B at 100. The loop used bar 3's open marks for the held longs
    (2,700 - 1,500 = 1,200: 12)."""
    d, n = 8, 2
    o = np.full((d, n), 100.0)
    o[4:, 0] = 90.0
    mats = {"O": o.copy(), "H": o + 0.01, "L": o - 0.01, "C": o.copy(), "V": np.full((d, n), 1e9),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": np.zeros((d, n), dtype=bool)}
    mats["entry"][0, 0] = mats["entry"][3, 1] = True
    s = _strat()
    s.max_positions, s.quantity = 2, 15.0
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1500.0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = run_simulation(p, selector_mode="realtest", options={
            "liquidate_on_end": True, "enable_leverage": True, "max_leverage": 2.0, "fill_latency_bars": 1,
            "qty_round_step": 1.0, "bar_core": bar_core})
    if bar_core == "auto":
        assert st.core_path == "core"
    assert [(int(t["entry_date"]), float(t["shares"])) for t in st.trades[0]] == [(1, 15.0), (4, 13.0)]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_a_latent_order_price_fill_commits_its_fill_price_to_the_buying_power(bar_core):
    """1,000 at 2x leverage: two QtyPrice: OrderPrice market orders for 10 shares, decided at the close 100, wait one
    bar and both open at 150. The first spends 1,500 of the 2,000 of buying power; the second buys what is left, 500
    at 150: 3. The commit added the first at its order price (1,000), so the second bought 6 (2,400 of longs)."""
    d, n = 6, 2
    o = np.full((d, n), 100.0)
    o[3:, :] = 150.0
    c = o.copy()
    c[2, :] = 100.0
    mats = {"O": o, "H": np.maximum(o, c) + 0.01, "L": np.minimum(o, c) - 0.01, "C": c, "V": np.full((d, n), 1e9),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": np.zeros((d, n), dtype=bool)}
    mats["entry"][2, :] = True
    s = _strat()
    s.max_positions, s.quantity, s.qty_price = 2, 10.0, "order_price"
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000.0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = run_simulation(p, selector_mode="realtest", options={
            "liquidate_on_end": False, "enable_leverage": True, "max_leverage": 2.0, "fill_latency_bars": 1,
            "qty_round_step": 1.0, "bar_core": bar_core})
    if bar_core == "auto":
        assert st.core_path == "core"
    assert st.entry_bar_idx[0].tolist() == [3, 3]
    assert st.shares[0].tolist() == [10.0, 3.0]
