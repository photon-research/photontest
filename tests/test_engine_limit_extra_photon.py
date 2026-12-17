from __future__ import annotations

import numpy as np

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _make_strategy(**overrides):
    defaults = dict(
        name="s",
        side="long",
        max_positions=5,
        qty_type="shares",
        quantity=1.0,
        entry_setup="entry",
        setup_score="1",
        entry_limit="limit_px",
        entry_stop=None,
        exit_rule="exit",
        limit_extra=None,
    )
    defaults.update(overrides)
    return type("_S", (), defaults)()


def _build_mats(o, h, l, c, entry, exit_, **extra):
    d, n = o.shape
    mats = {
        "O": o,
        "H": h,
        "L": l,
        "C": c,
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": entry,
        "exit": exit_,
    }
    mats.update(extra)
    return mats


def _run(mats, strategy, *, use_prev_bar_for_entries=False, initial_capital=10_000.0, **runtime_opts):
    runtime_opts.setdefault("liquidate_on_end", True)
    p = compile_portfolio(
        [strategy],
        mats,
        options={"use_prev_bar_for_entries": use_prev_bar_for_entries},
        initial_capital=initial_capital,
    )
    return run_simulation(p, selector_mode="sequential", options=runtime_opts)


def test_long_limit_exact_touch_rejected_with_positive_limit_extra():
    d, n = 2, 1
    o = np.asarray([[10.2], [10.2]], dtype=np.float64)
    h = np.asarray([[10.4], [10.4]], dtype=np.float64)
    l = np.asarray([[10.0], [10.0]], dtype=np.float64)
    c = np.asarray([[10.2], [10.2]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    limit_px = np.full((d, n), 10.0, dtype=np.float64)
    limit_extra = np.full((d, n), 0.1, dtype=np.float64)

    st = _run(
        _build_mats(o, h, l, c, entry, exit_, limit_px=limit_px, limit_extra=limit_extra),
        _make_strategy(limit_extra="limit_extra"),
    )

    assert len(st.trades[0]) == 0


def test_long_limit_beyond_touch_accepts_with_positive_limit_extra():
    d, n = 2, 1
    o = np.asarray([[10.2], [10.2]], dtype=np.float64)
    h = np.asarray([[10.4], [10.4]], dtype=np.float64)
    l = np.asarray([[9.8], [10.0]], dtype=np.float64)
    c = np.asarray([[10.2], [10.2]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    limit_px = np.full((d, n), 10.0, dtype=np.float64)
    limit_extra = np.full((d, n), 0.1, dtype=np.float64)

    st = _run(
        _build_mats(o, h, l, c, entry, exit_, limit_px=limit_px, limit_extra=limit_extra),
        _make_strategy(limit_extra="limit_extra"),
    )

    assert len(st.trades[0]) == 1
    assert st.trades[0][0]["entry_kind"] == "limit"
    assert st.trades[0][0]["raw_entry_price"] == 10.0


def test_short_limit_symmetry_for_limit_extra():
    d, n = 2, 1
    o = np.asarray([[9.8], [9.8]], dtype=np.float64)
    h = np.asarray([[10.1], [10.3]], dtype=np.float64)
    l = np.asarray([[9.6], [9.6]], dtype=np.float64)
    c = np.asarray([[9.8], [9.8]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    limit_px = np.full((d, n), 10.0, dtype=np.float64)
    limit_extra = np.full((d, n), 0.2, dtype=np.float64)

    st = _run(
        _build_mats(o, h, l, c, entry, np.zeros((d, n), dtype=bool), limit_px=limit_px, limit_extra=limit_extra),
        _make_strategy(side="short", limit_extra="limit_extra"),
    )
    assert len(st.trades[0]) == 0

    h[0, 0] = 10.2
    st2 = _run(
        _build_mats(o, h, l, c, entry, np.zeros((d, n), dtype=bool), limit_px=limit_px, limit_extra=limit_extra),
        _make_strategy(side="short", limit_extra="limit_extra"),
    )
    assert len(st2.trades[0]) == 1
    assert st2.trades[0][0]["entry_kind"] == "limit"


def test_open_through_limit_fill_ignores_limit_extra():
    d, n = 2, 1
    o = np.asarray([[9.5], [9.5]], dtype=np.float64)
    h = np.asarray([[10.1], [10.1]], dtype=np.float64)
    l = np.asarray([[9.4], [9.4]], dtype=np.float64)
    c = np.asarray([[9.8], [9.8]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    limit_px = np.full((d, n), 10.0, dtype=np.float64)
    limit_extra = np.full((d, n), 5.0, dtype=np.float64)

    st = _run(
        _build_mats(o, h, l, c, entry, exit_, limit_px=limit_px, limit_extra=limit_extra),
        _make_strategy(limit_extra="limit_extra"),
    )

    assert len(st.trades[0]) == 1
    assert st.trades[0][0]["raw_entry_price"] == 9.5


def test_limit_extra_uses_adjusted_threshold_without_rounding_extra():
    d, n = 2, 1
    o = np.asarray([[10.2], [10.2]], dtype=np.float64)
    h = np.asarray([[10.4], [10.4]], dtype=np.float64)
    l = np.asarray([[9.93], [10.2]], dtype=np.float64)
    c = np.asarray([[10.2], [10.2]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    limit_px = np.full((d, n), 10.03, dtype=np.float64)
    limit_extra = np.full((d, n), 0.07, dtype=np.float64)

    st = _run(
        _build_mats(o, h, l, c, entry, exit_, limit_px=limit_px, limit_extra=limit_extra),
        _make_strategy(limit_extra="limit_extra"),
        price_round_step_ge1=0.05,
    )

    assert len(st.trades[0]) == 1
    assert st.trades[0][0]["raw_entry_price"] == 10.0


def test_limit_extra_absent_or_zero_preserves_inclusive_touch():
    d, n = 2, 1
    o = np.asarray([[10.2], [10.2]], dtype=np.float64)
    h = np.asarray([[10.4], [10.4]], dtype=np.float64)
    l = np.asarray([[10.0], [10.0]], dtype=np.float64)
    c = np.asarray([[10.2], [10.2]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    limit_px = np.full((d, n), 10.0, dtype=np.float64)
    zero_extra = np.zeros((d, n), dtype=np.float64)

    st_no_field = _run(
        _build_mats(o, h, l, c, entry, exit_, limit_px=limit_px),
        _make_strategy(limit_extra=None),
    )
    assert len(st_no_field.trades[0]) == 1

    st_zero = _run(
        _build_mats(o, h, l, c, entry, exit_, limit_px=limit_px, limit_extra=zero_extra),
        _make_strategy(limit_extra="limit_extra"),
    )
    assert len(st_zero.trades[0]) == 1


def test_limit_extra_nan_or_inf_is_no_op():
    d, n = 2, 1
    o = np.asarray([[10.2], [10.2]], dtype=np.float64)
    h = np.asarray([[10.4], [10.4]], dtype=np.float64)
    l = np.asarray([[10.0], [10.0]], dtype=np.float64)
    c = np.asarray([[10.2], [10.2]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    limit_px = np.full((d, n), 10.0, dtype=np.float64)

    for bad_value in (np.nan, np.inf):
        limit_extra = np.full((d, n), bad_value, dtype=np.float64)
        st = _run(
            _build_mats(o, h, l, c, entry, exit_, limit_px=limit_px, limit_extra=limit_extra),
            _make_strategy(limit_extra="limit_extra"),
        )
        assert len(st.trades[0]) == 1


def test_creation_time_pending_order_freezes_limit_extra():
    d, n = 3, 1
    o = np.asarray([[10.2], [10.2], [10.2]], dtype=np.float64)
    h = np.asarray([[10.3], [10.3], [10.3]], dtype=np.float64)
    l = np.asarray([[10.1], [9.95], [10.2]], dtype=np.float64)
    c = np.asarray([[10.2], [10.2], [10.2]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    limit_px = np.full((d, n), 10.0, dtype=np.float64)
    limit_extra = np.asarray([[0.2], [0.0], [0.0]], dtype=np.float64)

    st = _run(
        _build_mats(o, h, l, c, entry, exit_, limit_px=limit_px, limit_extra=limit_extra),
        _make_strategy(limit_extra="limit_extra"),
        working_orders_mode="creation_time",
        entry_order_days=3,
    )

    assert len(st.trades[0]) == 0


def test_stop_only_and_market_only_entries_ignore_limit_extra():
    d, n = 2, 1
    o = np.asarray([[10.0], [10.0]], dtype=np.float64)
    h = np.asarray([[10.3], [10.3]], dtype=np.float64)
    l = np.asarray([[9.8], [9.8]], dtype=np.float64)
    c = np.asarray([[10.1], [10.1]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    stop_px = np.full((d, n), 10.2, dtype=np.float64)
    limit_extra = np.full((d, n), 99.0, dtype=np.float64)

    stop_trade = _run(
        _build_mats(o, h, l, c, entry, exit_, stop_px=stop_px, limit_extra=limit_extra),
        _make_strategy(entry_limit=None, entry_stop="stop_px", limit_extra="limit_extra"),
    )
    assert len(stop_trade.trades[0]) == 1
    assert stop_trade.trades[0][0]["entry_kind"] == "stop"

    market_trade = _run(
        _build_mats(o, h, l, c, entry, exit_, limit_extra=limit_extra),
        _make_strategy(entry_limit=None, entry_stop=None, limit_extra="limit_extra"),
    )
    assert len(market_trade.trades[0]) == 1
    assert market_trade.trades[0][0]["entry_kind"] == "market"


def test_pending_limit_extra_scales_with_split_adjustment():
    d, n = 3, 1
    o = np.asarray([[100.0], [50.0], [50.0]], dtype=np.float64)
    h = np.asarray([[101.0], [51.0], [51.0]], dtype=np.float64)
    l = np.asarray([[95.0], [43.0], [50.0]], dtype=np.float64)
    c = np.asarray([[100.0], [50.0], [50.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    limit_px = np.full((d, n), 45.0, dtype=np.float64)
    limit_px[0, 0] = 90.0
    limit_extra = np.full((d, n), 2.0, dtype=np.float64)
    limit_extra[0, 0] = 4.0
    split = np.ones((d, n), dtype=np.float64)
    split[1, 0] = 2.0

    st = _run(
        _build_mats(o, h, l, c, entry, exit_, limit_px=limit_px, limit_extra=limit_extra),
        _make_strategy(limit_extra="limit_extra"),
        working_orders_mode="creation_time",
        entry_order_days=3,
        split_matrix=split,
    )

    assert len(st.trades[0]) == 1
    assert st.trades[0][0]["entry_date"] == 1
    assert st.trades[0][0]["raw_entry_price"] == 45.0


def test_limit_extra_uses_same_prior_bar_shift_as_entry_limit():
    d, n = 3, 1
    o = np.asarray([[10.2], [10.2], [10.2]], dtype=np.float64)
    h = np.asarray([[10.3], [10.3], [10.3]], dtype=np.float64)
    l = np.asarray([[10.2], [9.5], [10.2]], dtype=np.float64)
    c = np.asarray([[10.2], [10.2], [10.2]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    limit_px = np.full((d, n), 10.0, dtype=np.float64)
    limit_extra = np.asarray([[0.5], [2.0], [2.0]], dtype=np.float64)

    st = _run(
        _build_mats(o, h, l, c, entry, exit_, limit_px=limit_px, limit_extra=limit_extra),
        _make_strategy(limit_extra="limit_extra"),
        use_prev_bar_for_entries=True,
    )

    assert len(st.trades[0]) == 1
    assert st.trades[0][0]["entry_date"] == 1