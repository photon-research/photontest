from __future__ import annotations

import numpy as np

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


RUNTIME_OPTS = {
    "exit_time",
    "liquidate_on_end",
    "entry_order_days",
    "working_orders_mode",
    "price_on_market",
}


def _make_strategy(**overrides):
    defaults = dict(
        name="s",
        side="long",
        max_positions=5,
        qty_type="shares",
        quantity=1.0,
        entry_setup="entry",
        setup_score="1",
        entry_limit=None,
        entry_stop=None,
        entry_time=None,
        exit_rule="exit",
    )
    defaults.update(overrides)
    return type("_S", (), defaults)()


def _run(mats, strategy, *, initial_capital=10000.0, **all_opts):
    compile_opts = {"use_prev_bar_for_entries": False}
    runtime_opts = {}
    for key, value in all_opts.items():
        if key in RUNTIME_OPTS:
            runtime_opts[key] = value
        else:
            compile_opts[key] = value
    portfolio = compile_portfolio([strategy], mats, options=compile_opts, initial_capital=initial_capital)
    return run_simulation(portfolio, selector_mode="sequential", options=runtime_opts)


def _build_mats(o, h, l, c, entry=None, exit_=None, **extra):
    d, n = o.shape
    mats = {
        "O": o,
        "H": h,
        "L": l,
        "C": c,
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": np.zeros((d, n), dtype=bool) if entry is None else entry,
        "exit": np.zeros((d, n), dtype=bool) if exit_ is None else exit_,
    }
    mats.update(extra)
    return mats


def test_entry_time_this_close_market_fills_same_day_close():
    d, n = 3, 1
    o = np.asarray([[10.0], [11.0], [12.0]], dtype=np.float64)
    h = np.asarray([[10.5], [11.5], [12.5]], dtype=np.float64)
    l = np.asarray([[9.5], [10.5], [11.5]], dtype=np.float64)
    c = np.asarray([[10.4], [11.4], [12.4]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[1, 0] = True

    st = _run(
        _build_mats(o, h, l, c, entry, exit_),
        _make_strategy(entry_time="this_close"),
        exit_time="this_close",
    )

    assert len(st.trades[0]) == 1
    tr = st.trades[0][0]
    assert tr["entry_date"] == 0
    assert tr["raw_entry_price"] == 10.4
    assert tr["entry_kind"] == "market"


def test_entry_time_next_open_shifts_entry_signal_even_when_compile_override_is_false():
    d, n = 4, 1
    o = np.asarray([[10.0], [11.0], [12.0], [13.0]], dtype=np.float64)
    h = o.copy()
    l = o.copy()
    c = np.asarray([[10.2], [11.2], [12.2], [13.2]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[2, 0] = True

    st = _run(
        _build_mats(o, h, l, c, entry, exit_),
        _make_strategy(entry_time="next_open"),
        exit_time="this_close",
    )

    assert len(st.trades[0]) == 1
    tr = st.trades[0][0]
    assert tr["entry_date"] == 1
    assert tr["raw_entry_price"] == 11.0


def test_entry_time_next_close_shifts_signal_and_fills_next_close():
    d, n = 4, 1
    o = np.asarray([[10.0], [11.0], [12.0], [13.0]], dtype=np.float64)
    h = np.asarray([[10.5], [11.5], [12.5], [13.5]], dtype=np.float64)
    l = np.asarray([[9.5], [10.5], [11.5], [12.5]], dtype=np.float64)
    c = np.asarray([[10.4], [11.4], [12.4], [13.4]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[2, 0] = True

    st = _run(
        _build_mats(o, h, l, c, entry, exit_),
        _make_strategy(entry_time="next_close"),
        exit_time="this_close",
    )

    assert len(st.trades[0]) == 1
    tr = st.trades[0][0]
    assert tr["entry_date"] == 1
    assert tr["raw_entry_price"] == 11.4


def test_realtest_omitted_market_entry_defaults_to_next_open_and_ignores_legacy_close_knob():
    d, n = 4, 1
    o = np.asarray([[10.0], [11.0], [12.0], [13.0]], dtype=np.float64)
    h = np.asarray([[10.5], [11.5], [12.5], [13.5]], dtype=np.float64)
    l = np.asarray([[9.5], [10.5], [11.5], [12.5]], dtype=np.float64)
    c = np.asarray([[10.4], [11.4], [12.4], [13.4]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[2, 0] = True

    st = _run(
        _build_mats(o, h, l, c, entry, exit_),
        _make_strategy(),
        allocator_mode="realtest",
        price_on_market="close",
        exit_time="this_close",
    )

    assert len(st.trades[0]) == 1
    tr = st.trades[0][0]
    assert tr["entry_date"] == 1
    assert tr["raw_entry_price"] == 11.0


def test_realtest_omitted_limit_entry_defaults_to_intraday_even_when_compile_shift_knob_is_off():
    d, n = 3, 1
    o = np.asarray([[12.0], [11.0], [11.0]], dtype=np.float64)
    h = np.asarray([[12.5], [11.5], [11.0]], dtype=np.float64)
    l = np.asarray([[11.5], [9.0], [11.0]], dtype=np.float64)
    c = np.asarray([[12.2], [9.5], [11.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    limit_px = np.full((d, n), 10.0, dtype=np.float64)

    st = _run(
        _build_mats(o, h, l, c, entry, None, limit_px=limit_px),
        _make_strategy(entry_limit="limit_px", exit_rule="0"),
        allocator_mode="realtest",
        entry_order_days=0,
        exit_time="this_close",
    )

    assert bool(st.active[0, 0]) is True
    assert st.entry_bar_idx[0, 0] == 1
    assert st.fill_price[0, 0] == 10.0


def test_fast_mode_keeps_legacy_omitted_market_behavior_when_entry_time_is_absent():
    d, n = 3, 1
    o = np.asarray([[10.0], [11.0], [12.0]], dtype=np.float64)
    h = np.asarray([[10.5], [11.5], [12.5]], dtype=np.float64)
    l = np.asarray([[9.5], [10.5], [11.5]], dtype=np.float64)
    c = np.asarray([[10.4], [11.4], [12.4]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[1, 0] = True

    st = _run(
        _build_mats(o, h, l, c, entry, exit_),
        _make_strategy(),
        price_on_market="close",
        exit_time="this_close",
    )

    assert len(st.trades[0]) == 1
    tr = st.trades[0][0]
    assert tr["entry_date"] == 0
    assert tr["raw_entry_price"] == 10.4


def test_entry_time_next_open_limit_does_not_fill_on_intraday_touch_only():
    d, n = 3, 1
    o = np.asarray([[11.0], [11.0], [11.0]], dtype=np.float64)
    h = np.asarray([[11.5], [11.5], [11.0]], dtype=np.float64)
    l = np.asarray([[10.8], [9.0], [11.0]], dtype=np.float64)
    c = np.asarray([[11.2], [9.5], [11.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    limit_px = np.full((d, n), 10.0, dtype=np.float64)

    st = _run(
        _build_mats(o, h, l, c, entry, None, limit_px=limit_px),
        _make_strategy(entry_limit="limit_px", entry_time="next_open", exit_rule="0"),
        working_orders_mode="creation_time",
        entry_order_days=3,
        exit_time="this_close",
    )

    assert len(st.trades[0]) == 0
    assert not bool(st.active[0, 0])
    assert not bool(st.pend_entry[0, 0])


def test_entry_time_next_open_limit_fills_only_when_open_is_marketable():
    d, n = 3, 1
    o = np.asarray([[11.0], [9.5], [11.0]], dtype=np.float64)
    h = np.asarray([[11.5], [10.2], [11.0]], dtype=np.float64)
    l = np.asarray([[10.8], [9.0], [11.0]], dtype=np.float64)
    c = np.asarray([[11.2], [9.8], [11.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    limit_px = np.full((d, n), 10.0, dtype=np.float64)

    st = _run(
        _build_mats(o, h, l, c, entry, None, limit_px=limit_px),
        _make_strategy(entry_limit="limit_px", entry_time="next_open", exit_rule="0"),
        exit_time="this_close",
    )

    assert bool(st.active[0, 0]) is True
    assert st.entry_bar_idx[0, 0] == 1
    assert st.fill_price[0, 0] == 9.5


def test_entry_time_next_open_stop_does_not_fill_on_intraday_touch_only():
    d, n = 3, 1
    o = np.asarray([[9.0], [9.0], [9.0]], dtype=np.float64)
    h = np.asarray([[9.5], [11.5], [9.0]], dtype=np.float64)
    l = np.asarray([[8.8], [8.5], [9.0]], dtype=np.float64)
    c = np.asarray([[9.2], [11.0], [9.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    stop_px = np.full((d, n), 10.0, dtype=np.float64)

    st = _run(
        _build_mats(o, h, l, c, entry, None, stop_px=stop_px),
        _make_strategy(entry_stop="stop_px", entry_time="next_open", exit_rule="0"),
        working_orders_mode="creation_time",
        entry_order_days=3,
        exit_time="this_close",
    )

    assert len(st.trades[0]) == 0
    assert not bool(st.active[0, 0])
    assert not bool(st.pend_entry[0, 0])


def test_entry_time_next_close_limit_uses_close_only_qualification():
    d, n = 3, 1
    o = np.asarray([[11.0], [11.0], [11.0]], dtype=np.float64)
    h = np.asarray([[11.5], [11.5], [11.0]], dtype=np.float64)
    l = np.asarray([[10.8], [9.0], [11.0]], dtype=np.float64)
    c = np.asarray([[11.2], [10.8], [11.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    limit_px = np.full((d, n), 10.0, dtype=np.float64)

    st = _run(
        _build_mats(o, h, l, c, entry, None, limit_px=limit_px),
        _make_strategy(entry_limit="limit_px", entry_time="next_close", exit_rule="0"),
        exit_time="this_close",
    )

    assert len(st.trades[0]) == 0
    assert not bool(st.active[0, 0])
    assert not bool(st.pend_entry[0, 0])


def test_entry_time_next_close_stop_uses_close_only_qualification():
    d, n = 3, 1
    o = np.asarray([[9.0], [9.0], [9.0]], dtype=np.float64)
    h = np.asarray([[9.5], [11.5], [9.0]], dtype=np.float64)
    l = np.asarray([[8.8], [8.5], [9.0]], dtype=np.float64)
    c = np.asarray([[9.2], [9.5], [9.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    stop_px = np.full((d, n), 10.0, dtype=np.float64)

    st = _run(
        _build_mats(o, h, l, c, entry, None, stop_px=stop_px),
        _make_strategy(entry_stop="stop_px", entry_time="next_close", exit_rule="0"),
        exit_time="this_close",
    )

    assert len(st.trades[0]) == 0
    assert not bool(st.active[0, 0])
    assert not bool(st.pend_entry[0, 0])


def test_entry_time_this_close_limit_uses_close_qualification_not_low_touch():
    d, n = 2, 1
    o = np.asarray([[11.0], [11.0]], dtype=np.float64)
    h = np.asarray([[11.4], [11.0]], dtype=np.float64)
    l = np.asarray([[9.0], [11.0]], dtype=np.float64)
    c = np.asarray([[10.8], [11.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    limit_px = np.full((d, n), 10.0, dtype=np.float64)

    st = _run(
        _build_mats(o, h, l, c, entry, None, limit_px=limit_px),
        _make_strategy(entry_limit="limit_px", entry_time="this_close", exit_rule="0"),
        exit_time="this_close",
    )

    assert len(st.trades[0]) == 0
    assert not bool(st.pend_entry[0, 0])

def test_realtest_next_close_entry_is_not_stopped_by_its_fill_bar_range():
    # NC-1: under RealTest a NextClose entry fills in the close phase (like a deferred
    # ThisClose), so the fill bar's intrabar stop does not act on it with the bar's
    # pre-entry range. It used to fill in the open pass: bought at 11.4 and stopped at 10.8
    # (a level set from the setup bar) on the same bar's low.
    o = np.asarray([[10.0], [11.0], [12.0], [13.0]], dtype=np.float64)
    h = np.asarray([[10.5], [11.5], [12.5], [13.5]], dtype=np.float64)
    l = np.asarray([[9.5], [10.5], [11.9], [12.9]], dtype=np.float64)
    c = np.asarray([[10.4], [11.4], [12.4], [13.4]], dtype=np.float64)
    entry = np.zeros((4, 1), dtype=bool)
    entry[0, 0] = True
    strategy = _make_strategy(entry_time="next_close", exit_rule="0",
                              exit_stop="10.8", exit_stop_time="intraday")
    portfolio = compile_portfolio([strategy], _build_mats(o, h, l, c, entry),
                                  options={"use_prev_bar_for_entries": False}, initial_capital=10000.0)
    st = run_simulation(portfolio, selector_mode="realtest", options={"liquidate_on_end": True})

    [trade] = st.trades[0]
    assert (trade["entry_date"], trade["raw_entry_price"]) == (1, 11.4)
    assert trade["exit_kind"] != "stop"
    assert trade["exit_date"] == 3


import pytest


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_unresolved_next_close_limit_is_not_sized_under_creation_time(bar_core):
    # NC-9: a NextClose limit the close does not reach never rests, so creation_time must not
    # size it (the sizing warned about a quantity for an order that was then dropped).
    d, n = 3, 1
    o = np.asarray([[11.0], [11.0], [11.0]], dtype=np.float64)
    h = np.asarray([[11.5], [11.5], [11.0]], dtype=np.float64)
    l = np.asarray([[10.8], [9.0], [11.0]], dtype=np.float64)
    c = np.asarray([[11.2], [10.8], [11.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = _build_mats(o, h, l, c, entry, None, limit_px=np.full((d, n), 10.0), q=np.full((d, n), np.nan))
    strategy = _make_strategy(entry_limit="limit_px", entry_time="next_close", exit_rule="0",
                              quantity_expr="q + Equity * 0")
    portfolio = compile_portfolio([strategy], mats, options={"use_prev_bar_for_entries": False},
                                  initial_capital=10000.0)
    st = run_simulation(portfolio, selector_mode="sequential",
                        options={"exit_time": "this_close", "working_orders_mode": "creation_time",
                                 "bar_core": bar_core})

    assert len(st.trades[0]) == 0
    assert st.runtime_warnings == []
