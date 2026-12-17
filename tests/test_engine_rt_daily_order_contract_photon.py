from __future__ import annotations

import numpy as np
import pytest

from photontest.engine import codes
from photontest.engine.allocator import allocate_entries_realtest
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _make_strategy(**overrides):
    defaults = dict(
        name="rt_contract",
        side="long",
        max_positions=5,
        qty_type="shares",
        quantity=1.0,
        entry_setup="entry",
        setup_score="1",
        entry_limit=None,
        entry_stop=None,
        exit_rule="exit",
    )
    defaults.update(overrides)
    return type("_S", (), defaults)()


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


def _run(mats, strategy, *, initial_capital=10_000.0, compile_options=None, selector_mode="sequential", **runtime_options):
    options = {"use_prev_bar_for_entries": False}
    if compile_options:
        options.update(compile_options)
    strategies = strategy if isinstance(strategy, list) else [strategy]
    portfolio = compile_portfolio(strategies, mats, options=options, initial_capital=initial_capital)
    return run_simulation(portfolio, selector_mode=selector_mode, options=runtime_options)


def test_rt_limit_open_through_and_intraday_touch_use_distinct_fill_prices():
    d, n = 2, 2
    o = np.asarray([[9.0, 10.5], [9.0, 10.5]], dtype=np.float64)
    h = np.asarray([[9.4, 11.0], [9.0, 10.5]], dtype=np.float64)
    l = np.asarray([[8.8, 9.5], [9.0, 10.5]], dtype=np.float64)
    c = np.asarray([[9.2, 10.7], [9.0, 10.5]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, :] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[1, :] = True
    limit_px = np.full((d, n), 10.0, dtype=np.float64)

    state = _run(
        _build_mats(o, h, l, c, entry, exit_, limit_px=limit_px),
        _make_strategy(entry_limit="limit_px"),
        working_orders_mode="creation_time",
        exit_time="this_close",
    )

    trades_by_symbol = {trade["symbol_idx"]: trade for trade in state.trades[0]}
    assert len(trades_by_symbol) == 2
    assert trades_by_symbol[0]["entry_kind"] == "limit"
    assert trades_by_symbol[0]["raw_entry_price"] == 9.0
    assert trades_by_symbol[1]["entry_kind"] == "limit"
    assert trades_by_symbol[1]["raw_entry_price"] == 10.0


def test_rt_stop_open_through_and_intraday_touch_use_distinct_fill_prices():
    d, n = 2, 2
    o = np.asarray([[11.0, 10.0], [11.0, 10.0]], dtype=np.float64)
    h = np.asarray([[11.5, 11.0], [11.0, 10.0]], dtype=np.float64)
    l = np.asarray([[10.8, 9.8], [11.0, 10.0]], dtype=np.float64)
    c = np.asarray([[11.1, 10.6], [11.0, 10.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, :] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[1, :] = True
    stop_px = np.full((d, n), 10.5, dtype=np.float64)

    state = _run(
        _build_mats(o, h, l, c, entry, exit_, stop_px=stop_px),
        _make_strategy(entry_stop="stop_px"),
        working_orders_mode="creation_time",
        exit_time="this_close",
    )

    trades_by_symbol = {trade["symbol_idx"]: trade for trade in state.trades[0]}
    assert len(trades_by_symbol) == 2
    assert trades_by_symbol[0]["entry_kind"] == "stop"
    assert trades_by_symbol[0]["raw_entry_price"] == 11.0
    assert trades_by_symbol[1]["entry_kind"] == "stop"
    assert trades_by_symbol[1]["raw_entry_price"] == 10.5


def test_rt_open_marketable_entry_beats_intraday_touch_when_cash_binds():
    d, n = 2, 2
    o = np.asarray([[9.5, 11.0], [9.5, 11.0]], dtype=np.float64)
    h = np.asarray([[9.8, 11.2], [9.5, 11.0]], dtype=np.float64)
    l = np.asarray([[9.5, 10.0], [9.5, 11.0]], dtype=np.float64)
    c = np.asarray([[9.7, 10.4], [9.5, 11.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, :] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[1, :] = True
    limit_px = np.full((d, n), 10.0, dtype=np.float64)
    score = np.asarray([[1.0, 50.0], [0.0, 0.0]], dtype=np.float64)

    state = _run(
        _build_mats(o, h, l, c, entry, exit_, limit_px=limit_px, score=score),
        _make_strategy(entry_limit="limit_px", setup_score="score"),
        initial_capital=10.0,
        working_orders_mode="creation_time",
        working_order_priority="score",
        qty_round_step=1.0,
        exit_time="this_close",
        liquidate_on_end=True,
    )

    assert len(state.trades[0]) == 1
    trade = state.trades[0][0]
    assert trade["symbol_idx"] == 0
    assert trade["entry_kind"] == "limit"
    assert trade["raw_entry_price"] == 9.5


def test_rt_next_open_exit_releases_capacity_before_same_bar_new_entry():
    d, n = 3, 2
    o = np.asarray([[10.0, 20.0], [11.0, 20.0], [11.0, 21.0]], dtype=np.float64)
    h = o.copy()
    l = o.copy()
    c = o.copy()
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    entry[1, 1] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[0, 0] = True

    state = _run(
        _build_mats(o, h, l, c, entry, exit_),
        _make_strategy(max_positions=1),
        working_orders_mode="creation_time",
        exit_time="next_open",
        liquidate_on_end=True,
    )

    assert len(state.trades[0]) == 2
    first_trade, second_trade = state.trades[0]
    assert first_trade["symbol_idx"] == 0
    assert first_trade["entry_date"] == 0
    assert first_trade["exit_date"] == 1
    assert first_trade["raw_exit_price"] == 11.0
    assert second_trade["symbol_idx"] == 1
    assert second_trade["entry_date"] == 1


def test_rt_creation_time_pending_order_counts_toward_stats_group_max_same_symbol() -> None:
    d, n = 2, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.full((d, n), 10.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    leader_entry = np.zeros((d, n), dtype=bool)
    leader_entry[0, 0] = True
    follower_entry = np.zeros((d, n), dtype=bool)
    follower_entry[1, 0] = True
    false_mat = np.zeros((d, n), dtype=bool)

    state = _run(
        _build_mats(
            o,
            h,
            l,
            c,
            leader_entry=leader_entry,
            follower_entry=follower_entry,
            false_mat=false_mat,
        ),
        [
            _make_strategy(
                name="leader",
                entry_setup="leader_entry",
                entry_limit="9.5",
                exit_rule="false_mat",
                max_positions=2,
            ),
            _make_strategy(
                name="follower",
                entry_setup="follower_entry",
                exit_rule="false_mat",
                max_positions=2,
            ),
        ],
        selector_mode="realtest",
        compile_options={
            "stats_groups": {
                "Combined": {"members": "ALL", "max_same_symbol": 1},
            },
        },
        working_orders_mode="creation_time",
        entry_order_days=999999,
        allow_multi_strategy_same_symbol=True,
        trace_strategies=["leader", "follower"],
    )

    assert len(state.trades[0]) == 0
    assert len(state.trades[1]) == 0
    assert bool(state.pend_entry[0, 0]) is True
    assert bool(state.pend_entry[1, 0]) is False

    follower_allocation = next(
        rec
        for rec in state.allocator_trace
        if rec.get("event_type") == "allocation"
        and rec.get("strategy") == "follower"
        and int(rec.get("bar", -1)) == 1
    )
    candidate = next(
        cand
        for cand in follower_allocation.get("candidates", [])
        if int(cand.get("symbol_index", -1)) == 0
    )
    assert candidate["reason"] == "max_same_symbol"
    assert candidate["max_same_symbol_pending_blockers"] == ["leader"]


def test_rt_creation_time_accepted_not_hit_same_symbol_competitors_block_later_materialization() -> None:
    d, n = 2, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 11.0, dtype=np.float64)
    l = np.full((d, n), 10.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    false_mat = np.zeros((d, n), dtype=bool)

    state = _run(
        _build_mats(o, h, l, c, entry=entry, false_mat=false_mat),
        [
            _make_strategy(
                name="bargain_limit_not_hit",
                side="long",
                entry_limit="9.5",
                exit_rule="false_mat",
                max_positions=1,
                setup_score="3",
            ),
            _make_strategy(
                name="second_limit_not_hit",
                side="long",
                entry_limit="9.5",
                exit_rule="false_mat",
                max_positions=1,
                setup_score="2",
            ),
            _make_strategy(
                name="bearish_bulldozer",
                side="short",
                exit_rule="false_mat",
                max_positions=1,
                setup_score="1",
            ),
        ],
        selector_mode="realtest",
        compile_options={
            "stats_groups": {
                "Combined": {"members": "ALL", "max_same_symbol": 2},
            },
        },
        working_orders_mode="creation_time",
        entry_order_days=2,
        allow_multi_strategy_same_symbol=True,
        allow_opposite_same_sym=True,
        trace_strategies=[
            "bargain_limit_not_hit",
            "second_limit_not_hit",
            "bearish_bulldozer",
        ],
        liquidate_on_end=True,
        exit_time="this_close",
    )

    assert len(state.trades[0]) == 0
    assert len(state.trades[1]) == 0
    assert len(state.trades[2]) == 0

    target_allocation = next(
        rec
        for rec in state.allocator_trace
        if rec.get("event_type") == "allocation"
        and rec.get("strategy") == "bearish_bulldozer"
        and int(rec.get("bar", -1)) == 0
        and rec.get("phase") == "main"
    )
    target_candidate = next(
        cand
        for cand in target_allocation.get("candidates", [])
        if int(cand.get("symbol_index", -1)) == 0
    )
    assert target_candidate["reason"] == "max_same_symbol"


def test_rt_creation_time_capacity_rejected_same_symbol_competitor_does_not_block_later_materialization() -> None:
    d, n = 2, 2
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 11.0, dtype=np.float64)
    l = np.full((d, n), 10.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, :] = True
    false_mat = np.zeros((d, n), dtype=bool)
    later_short_score = np.asarray(
        [
            [2.0, 3.0],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )

    state = _run(
        _build_mats(
            o,
            h,
            l,
            c,
            entry=entry,
            false_mat=false_mat,
            later_short_score=later_short_score,
        ),
        [
            _make_strategy(
                name="bargain_limit_not_hit",
                side="long",
                entry_limit="9.5",
                exit_rule="false_mat",
                max_positions=1,
                setup_score="4",
            ),
            _make_strategy(
                name="later_short_capacity_rejected",
                side="long",
                exit_rule="false_mat",
                max_positions=1,
                setup_score="later_short_score",
            ),
            _make_strategy(
                name="bearish_bulldozer",
                side="short",
                exit_rule="false_mat",
                max_positions=1,
                setup_score="1",
            ),
        ],
        selector_mode="realtest",
        compile_options={
            "stats_groups": {
                "Combined": {"members": "ALL", "max_same_symbol": 2},
            },
        },
        working_orders_mode="creation_time",
        entry_order_days=2,
        allow_multi_strategy_same_symbol=True,
        allow_opposite_same_sym=True,
        trace_strategies=[
            "bargain_limit_not_hit",
            "later_short_capacity_rejected",
            "bearish_bulldozer",
        ],
        liquidate_on_end=True,
        exit_time="this_close",
    )

    assert len(state.trades[0]) == 0
    assert len(state.trades[1]) == 1
    assert state.trades[1][0]["symbol_idx"] == 1
    assert len(state.trades[2]) == 1
    assert state.trades[2][0]["symbol_idx"] == 0

    later_short_allocation = next(
        rec
        for rec in state.allocator_trace
        if rec.get("event_type") == "allocation"
        and rec.get("strategy") == "later_short_capacity_rejected"
        and int(rec.get("bar", -1)) == 0
        and rec.get("phase") == "main"
    )
    later_short_same_symbol_candidate = next(
        cand
        for cand in later_short_allocation.get("candidates", [])
        if int(cand.get("symbol_index", -1)) == 0
    )
    assert later_short_same_symbol_candidate["reason"] == "max positions"

    target_allocation = next(
        rec
        for rec in state.allocator_trace
        if rec.get("event_type") == "allocation"
        and rec.get("strategy") == "bearish_bulldozer"
        and int(rec.get("bar", -1)) == 0
        and rec.get("phase") == "main"
    )
    target_candidate = next(
        cand
        for cand in target_allocation.get("candidates", [])
        if int(cand.get("symbol_index", -1)) == 0
    )
    assert target_candidate["reason"] == "scheduled"


def test_rt_creation_time_nonfinite_price_order_does_not_block_later_same_symbol() -> None:
    d, n = 2, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 11.0, dtype=np.float64)
    l = np.full((d, n), 10.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    false_mat = np.zeros((d, n), dtype=bool)
    missing_stop = np.full((d, n), np.nan, dtype=np.float64)

    def run():
        return _run(
            _build_mats(
                o,
                h,
                l,
                c,
                entry=entry,
                false_mat=false_mat,
                missing_stop=missing_stop,
            ),
            [
                _make_strategy(
                    name="source_missing_stop",
                    side="long",
                    entry_stop="missing_stop",
                    exit_rule="false_mat",
                    setup_score="2",
                ),
                _make_strategy(
                    name="target_market",
                    side="short",
                    exit_rule="false_mat",
                    setup_score="1",
                ),
            ],
            selector_mode="realtest",
            compile_options={
                "stats_groups": {
                    "Combined": {"members": "ALL", "max_same_symbol": 1},
                },
            },
            working_orders_mode="creation_time",
            allow_multi_strategy_same_symbol=True,
            allow_opposite_same_sym=True,
            trace_strategies=["source_missing_stop", "target_market"],
            liquidate_on_end=True,
            exit_time="this_close",
        )

    enabled = run()

    assert len(enabled.trades[0]) == 0
    assert len(enabled.trades[1]) == 1
    enabled_source = next(
        cand
        for rec in enabled.allocator_trace
        if rec.get("event_type") == "allocation" and rec.get("strategy") == "source_missing_stop"
        for cand in rec.get("candidates", [])
    )
    assert enabled_source["scheduled"] is False
    assert int(enabled_source["reason_code"]) == int(codes.REJ_NONE)


def test_rt_creation_time_carried_stop_orders_count_toward_next_bar_max_positions() -> None:
    d, n = 3, 3
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.full((d, n), 10.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    entry[0, 1] = True
    entry[1, 2] = True
    false_mat = np.zeros((d, n), dtype=bool)
    stop_px = np.full((d, n), 9.5, dtype=np.float64)
    score = np.asarray(
        [
            [3.0, 2.0, 1.0],
            [3.0, 2.0, 1.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )

    state = _run(
        _build_mats(o, h, l, c, entry=entry, false_mat=false_mat, stop_px=stop_px, score=score),
        _make_strategy(
            side="short",
            max_positions=2,
            entry_stop="stop_px",
            setup_score="score",
            exit_rule="false_mat",
        ),
        selector_mode="realtest",
        working_orders_mode="creation_time",
        entry_order_days=2,
        trace_strategies=["rt_contract"],
    )

    bar1_allocation = next(
        rec
        for rec in state.allocator_trace
        if rec.get("event_type") == "allocation"
        and rec.get("strategy") == "rt_contract"
        and int(rec.get("bar", -1)) == 1
    )
    candidate = next(
        cand
        for cand in bar1_allocation.get("candidates", [])
        if int(cand.get("symbol_index", -1)) == 2
    )

    assert int(bar1_allocation.get("pending_count", -1)) == 2
    assert candidate["reason"] == "max positions"
    assert bool(state.pend_entry[0, 2]) is False


@pytest.mark.xfail(
    strict=True,
    reason=(
        "RealTest evaluates selected stops accepted on the previous date. "
        "PhotonTest does not reproduce this capacity rule."
    ),
)
def test_rt_creation_time_one_day_prior_setup_stop_counts_on_next_date_even_without_same_day_setup() -> None:
    d, n = 3, 2
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.full((d, n), 10.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    entry[1, 1] = True
    false_mat = np.zeros((d, n), dtype=bool)
    stop_px = np.full((d, n), 9.5, dtype=np.float64)
    score = np.asarray(
        [
            [2.0, 1.0],
            [0.0, 1.0],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )

    state = _run(
        _build_mats(o, h, l, c, entry=entry, false_mat=false_mat, stop_px=stop_px, score=score),
        _make_strategy(
            side="short",
            max_positions=1,
            entry_stop="stop_px",
            setup_score="score",
            exit_rule="false_mat",
        ),
        selector_mode="realtest",
        working_orders_mode="creation_time",
        entry_order_days=1,
        trace_strategies=["rt_contract"],
    )

    bar1_allocation = next(
        rec
        for rec in state.allocator_trace
        if rec.get("event_type") == "allocation"
        and rec.get("strategy") == "rt_contract"
        and int(rec.get("bar", -1)) == 1
    )
    candidate = next(
        cand
        for cand in bar1_allocation.get("candidates", [])
        if int(cand.get("symbol_index", -1)) == 1
    )

    assert int(bar1_allocation.get("pending_count", -1)) == 1
    assert candidate["reason"] == "capacity"
    assert bool(state.pend_entry[0, 1]) is False


def test_rt_creation_time_same_symbol_fresh_next_day_setup_is_not_stale_carried_pending() -> None:
    d, n = 3, 2
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.full((d, n), 10.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    entry[1, 0] = True
    entry[1, 1] = True
    false_mat = np.zeros((d, n), dtype=bool)
    stop_px = np.full((d, n), 9.5, dtype=np.float64)
    score = np.asarray(
        [
            [2.0, 1.0],
            [2.0, 1.0],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )

    state = _run(
        _build_mats(o, h, l, c, entry=entry, false_mat=false_mat, stop_px=stop_px, score=score),
        _make_strategy(
            side="short",
            max_positions=1,
            entry_stop="stop_px",
            setup_score="score",
            exit_rule="false_mat",
        ),
        selector_mode="realtest",
        working_orders_mode="creation_time",
        entry_order_days=1,
        trace_strategies=["rt_contract"],
    )

    bar1_allocation = next(
        rec
        for rec in state.allocator_trace
        if rec.get("event_type") == "allocation"
        and rec.get("strategy") == "rt_contract"
        and int(rec.get("bar", -1)) == 1
    )
    refreshed_candidate = next(
        cand
        for cand in bar1_allocation.get("candidates", [])
        if int(cand.get("symbol_index", -1)) == 0
    )

    assert int(bar1_allocation.get("pending_count", -1)) == 0
    assert refreshed_candidate["reason"] == "scheduled"


def test_rt_creation_time_pending_limit_uses_creation_bar_price_until_fill():
    d, n = 4, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.asarray([[10.0], [9.4], [10.0], [10.0]], dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[3, 0] = True
    entry_limit = np.asarray([[9.5], [8.0], [8.0], [8.0]], dtype=np.float64)

    mats = _build_mats(o, h, l, c, entry, exit_, entry_limit=entry_limit)
    strategy = _make_strategy(entry_limit="entry_limit")

    creation_time_state = _run(
        mats,
        strategy,
        working_orders_mode="creation_time",
        entry_order_days=3,
        exit_time="this_close",
    )
    assert len(creation_time_state.trades[0]) == 1
    creation_trade = creation_time_state.trades[0][0]
    assert creation_trade["entry_date"] == 1
    assert creation_trade["raw_entry_price"] == 9.5


def test_rt_creation_time_shifted_setup_limit_uses_setup_bar_price_for_scheduled_fill():
    d, n = 3, 1
    o = np.asarray([[12.0], [12.0], [12.0]], dtype=np.float64)
    h = np.asarray([[12.0], [12.0], [12.0]], dtype=np.float64)
    l = np.asarray([[12.0], [10.5], [12.0]], dtype=np.float64)
    c = np.asarray([[12.0], [12.0], [12.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[2, 0] = True
    # Setup-bar limit is 9.5 and should not fill on bar 1. If the fill path
    # incorrectly recomputes the order price on bar 1, the 11.0 limit fills.
    entry_limit = np.asarray([[9.5], [11.0], [11.0]], dtype=np.float64)

    state = _run(
        _build_mats(o, h, l, c, entry, exit_, entry_limit=entry_limit),
        _make_strategy(entry_limit="entry_limit"),
        compile_options={"use_prev_bar_for_entries": True},
        selector_mode="realtest",
        working_orders_mode="creation_time",
        entry_order_days=2,
        exit_time="this_close",
    )

    assert state.trades[0] == []


def test_rt_next_open_market_entries_keep_order_price_sizing_without_fill_time_cap_rejection() -> None:
    d, n = 3, 2
    o = np.asarray([[100.0, 200.0], [104.0, 208.0], [104.0, 208.0]], dtype=np.float64)
    h = o.copy()
    l = o.copy()
    c = np.asarray([[100.0, 200.0], [100.0, 200.0], [104.0, 208.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, :] = True
    score = np.asarray([[2.0, 1.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float64)

    state = _run(
        _build_mats(o, h, l, c, entry, score=score),
        _make_strategy(
            max_positions=2,
            qty_type="money",
            quantity=50_000.0,
            setup_score="score",
            entry_time="next_open",
            exit_rule="False",
        ),
        initial_capital=200_000.0,
        selector_mode="realtest",
        working_orders_mode="creation_time",
        trace_strategies=["rt_contract"],
        exposure_mode="weight",
        max_net_exposure=0.51,
        max_gross_exposure=float("inf"),
        slippage_bps=0.0,
        fee_bps=0.0,
        liquidate_on_end=True,
        exit_time="this_close",
    )

    assert len(state.trades[0]) == 2
    trades_by_symbol = {trade["symbol_idx"]: trade for trade in state.trades[0]}
    assert trades_by_symbol[0]["raw_entry_price"] == 104.0
    assert np.isclose(trades_by_symbol[0]["shares"], 500.0)
    assert trades_by_symbol[1]["raw_entry_price"] == 208.0
    assert np.isclose(trades_by_symbol[1]["shares"], 250.0)

    fill_events = [rec for rec in state.allocator_trace if rec.get("event_type") == "fill"]
    assert not any(
        rec.get("symbol_index") == 1 and rec.get("outcome") == "exposure_cap"
        for rec in fill_events
    )


def test_rt_allocator_can_keep_exited_slots_for_max_positions_during_reentry() -> None:
    entry_signals = np.ones((1, 1, 1), dtype=bool)
    setup_scores = np.ones((1, 1, 1), dtype=np.float64)
    setup_skip = np.zeros((1, 1, 1), dtype=bool)
    is_in_universe = np.ones((1, 1), dtype=bool)
    state_active = np.zeros((1, 1), dtype=bool)
    state_pend_entry = np.zeros((1, 1), dtype=bool)
    state_exited_this_bar = np.ones((1, 1), dtype=bool)
    state_was_active_prev_close = np.zeros((1, 1), dtype=bool)

    sched_mask, sched_shares, sched_reason = allocate_entries_realtest(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip,
        is_in_universe=is_in_universe,
        state_active=state_active,
        state_pend_entry=state_pend_entry,
        state_exited_this_bar=state_exited_this_bar,
        state_was_active_prev_close=state_was_active_prev_close,
        sides=np.asarray([1], dtype=np.int8),
        max_positions=np.asarray([1], dtype=np.int32),
        max_setups=np.asarray([1], dtype=np.int32),
        strat_order=np.asarray([0], dtype=np.int32),
        max_per_turn=np.asarray([1], dtype=np.int32),
        long_val=0.0,
        short_val=0.0,
        eq_mtm=10_000.0,
        max_long_exposure=float("inf"),
        max_short_exposure=float("inf"),
        max_net_exposure=float("inf"),
        max_gross_exposure=float("inf"),
        group_long=None,
        group_short=None,
        group_caps=None,
        group_members=None,
        cat_counts=None,
        cat_ids=None,
        max_same_cat=0,
        max_invested=float("inf"),
        max_long_invested=float("inf"),
        max_short_invested=float("inf"),
        max_new_entries=10,
        sizing_fn=lambda si, j, px: 1.0,
        prices=np.asarray([100.0], dtype=np.float64),
        constraint_price_fn=None,
        qty_round_step=1.0,
        reduce_flags=None,
        qty_min=0.0,
        stats_group_members=np.zeros((0, 1), dtype=bool),
        stats_group_max_same_symbol=np.zeros((0,), dtype=np.int32),
        block_same_bar_reentry=False,
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=True,
        allow_opposite_same_sym=True,
        count_exited_this_bar_in_capacity=True,
    )

    assert not bool(sched_mask[0, 0])
    assert float(sched_shares[0, 0]) == 0.0
    assert int(sched_reason[0, 0]) == int(codes.REJ_CAPACITY)


def test_rt_blocked_reentry_keeps_exited_slots_for_statsgroup_same_symbol() -> None:
    d, n = 2, 1
    o = np.asarray([[100.0], [100.0]], dtype=np.float64)
    h = np.asarray([[100.0], [100.0]], dtype=np.float64)
    l = np.asarray([[100.0], [80.0]], dtype=np.float64)
    c = np.asarray([[100.0], [85.0]], dtype=np.float64)
    leader_entry = np.zeros((d, n), dtype=bool)
    leader_entry[0, 0] = True
    follower_entry = np.zeros((d, n), dtype=bool)
    follower_entry[1, 0] = True
    false_mat = np.zeros((d, n), dtype=bool)

    state = _run(
        _build_mats(o, h, l, c, leader_entry=leader_entry, follower_entry=follower_entry, false_mat=false_mat),
        [
            _make_strategy(name="leader", entry_setup="leader_entry", exit_stop="90.0", exit_rule="false_mat", max_positions=2),
            _make_strategy(name="follower", entry_setup="follower_entry", exit_stop=None, exit_rule="false_mat", max_positions=2),
        ],
        selector_mode="realtest",
        compile_options={
            "stats_groups": {
                "Combined": {"members": "ALL", "max_same_symbol": 1},
            },
        },
        working_orders_mode="creation_time",
        statsgroup_exited_this_bar_mode="blocked",
        block_same_bar_reentry=True,
        allow_multi_strategy_same_symbol=True,
        trace_strategies=["leader", "follower"],
    )

    follower_events = [
        rec for rec in state.allocator_trace
        if rec.get("event_type") == "fill" and rec.get("strategy") == "follower" and rec.get("symbol_index") == 0
    ]
    assert not any(rec.get("phase") == "reentry" and rec.get("outcome") == "filled" for rec in follower_events)
    assert len(state.trades[0]) == 1
    assert bool(np.any(state.active[1])) is False


def test_rt_reentry_created_pending_order_expires_same_day_when_entry_order_days_is_one() -> None:
    d, n = 4, 1
    o = np.asarray([[100.0], [100.0], [100.0], [100.0]], dtype=np.float64)
    h = np.asarray([[100.0], [100.0], [100.0], [100.0]], dtype=np.float64)
    l = np.asarray([[100.0], [80.0], [69.0], [100.0]], dtype=np.float64)
    c = np.asarray([[100.0], [85.0], [100.0], [100.0]], dtype=np.float64)
    leader_entry = np.zeros((d, n), dtype=bool)
    leader_entry[0, 0] = True
    follower_entry = np.zeros((d, n), dtype=bool)
    follower_entry[1, 0] = True
    false_mat = np.zeros((d, n), dtype=bool)
    limit_px = np.asarray([[np.nan], [70.0], [70.0], [70.0]], dtype=np.float64)

    state = _run(
        _build_mats(o, h, l, c, leader_entry=leader_entry, follower_entry=follower_entry, false_mat=false_mat, limit_px=limit_px),
        [
            _make_strategy(name="leader", entry_setup="leader_entry", exit_stop="90.0", exit_rule="false_mat", max_positions=2),
            _make_strategy(name="follower", entry_setup="follower_entry", entry_limit="limit_px", exit_stop=None, exit_rule="false_mat", max_positions=2),
        ],
        selector_mode="realtest",
        compile_options={
            "stats_groups": {
                "Combined": {"members": "ALL", "max_same_symbol": 1},
            },
        },
        working_orders_mode="creation_time",
        entry_order_days=1,
        statsgroup_exited_this_bar_mode="free",
        block_same_bar_reentry=True,
        allow_multi_strategy_same_symbol=True,
        trace_strategies=["leader", "follower"],
    )

    follower_events = [
        rec
        for rec in state.allocator_trace
        if rec.get("strategy") == "follower"
    ]
    follower_fill_events = [
        rec
        for rec in follower_events
        if rec.get("event_type") == "fill" and rec.get("symbol_index") == 0
    ]
    follower_bar2_main = next(
        rec
        for rec in follower_events
        if rec.get("event_type") == "allocation" and rec.get("bar") == 2 and rec.get("phase") == "main"
    )

    assert any(rec.get("phase") == "reentry" and rec.get("outcome") == "pending_order_created" for rec in follower_fill_events)
    assert int(follower_bar2_main.get("pending_count", -1)) == 0
    assert not any(rec.get("bar") == 2 and rec.get("outcome") == "filled" for rec in follower_fill_events)
    assert len(state.trades[1]) == 0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("exit_qty, partial", [("0.5", True), ("1", False), (None, False)])
def test_rt_next_open_exit_decided_at_the_close_does_not_release_capacity(bar_core, exit_qty, partial):
    # A next-open exit is known at bar 1's close, so it frees nothing for bar 1's entry
    # (defect A, native a_exit_lookahead); a partial exit also keeps half the position.
    d, n = 4, 2
    o = np.asarray([[10.0, 20.0], [11.0, 20.0], [11.0, 21.0], [11.0, 21.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    entry[1, 1] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[1, 0] = True  # known on bar 1, fills at bar 2's open
    state = _run(
        _build_mats(o, o.copy(), o.copy(), o.copy(), entry, exit_),
        _make_strategy(max_positions=1, quantity=10.0, exit_qty=exit_qty),
        selector_mode="realtest",
        working_orders_mode="creation_time",
        exit_time="next_open",
        rt_selection_mode="turns",
        bar_core=bar_core,
    )
    assert bool(state.active[0, 1]) is False
    assert bool(state.active[0, 0]) is partial
