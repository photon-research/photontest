from __future__ import annotations

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _build_mats(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, **extra: np.ndarray) -> dict[str, np.ndarray]:
    d, n = o.shape
    mats = {
        "O": o,
        "H": h,
        "L": l,
        "C": c,
        "is_in_universe": np.ones((d, n), dtype=bool),
    }
    mats.update(extra)
    return mats


def _strategy(**overrides) -> AdvancedStrategy:
    defaults = dict(
        name="samebar",
        side="long",
        entry_setup="entry_sig",
        setup_score="1",
        exit_rule="false_mat",
        exit_stop="90.0",
        max_positions=1,
        qty_type="shares",
        quantity=1.0,
    )
    defaults.update(overrides)
    return AdvancedStrategy(**defaults)


def _run(
    mats: dict[str, np.ndarray],
    strategies: AdvancedStrategy | list[AdvancedStrategy],
    *,
    compile_options: dict[str, object] | None = None,
    symbols: list[str] | None = None,
    **runtime_opts,
):
    if not isinstance(strategies, list):
        strategies = [strategies]
    options = {"use_prev_bar_for_entries": False}
    if compile_options:
        options.update(compile_options)
    portfolio = compile_portfolio(
        strategies,
        mats,
        options=options,
        initial_capital=1_000.0,
        symbols=symbols,
    )
    return run_simulation(portfolio, selector_mode="sequential", options=runtime_opts)


def _fill_events(state, *, strategy: str, symbol_index: int) -> list[dict[str, object]]:
    return [
        rec
        for rec in state.allocator_trace
        if rec.get("event_type") == "fill"
        and rec.get("strategy") == strategy
        and rec.get("symbol_index") == symbol_index
    ]


def test_exit_before_alloc_is_a_refused_look_ahead_option() -> None:
    # exit_before_alloc (and rt_stage_cap_to_free_slots) let the opening allocation use slots freed by exits
    # later in the bar; refused since Wave Q4.
    o = np.asarray([[100.0, 100.0], [80.0, 100.0]], dtype=np.float64)
    entry_sig = np.zeros((2, 2), dtype=bool)
    entry_sig[0, 0] = True
    false_mat = np.zeros((2, 2), dtype=bool)
    for options in ({"exit_before_alloc": True}, {"rt_stage_cap_to_free_slots": True}):
        with pytest.raises(ValueError, match="Look-ahead options are refused"):
            _run(_build_mats(o, o, o, o, entry_sig=entry_sig, false_mat=false_mat), _strategy(),
                 symbols=["AAA", "BBB"], **options)


def test_intraday_exit_does_not_reopen_capacity_for_an_open_entry() -> None:
    # Wave Q1: the leader's stop trades later in bar 1 than the follower's opening fill, so the
    # capacity it frees cannot admit that fill (this test used to expect the re-entry fill).
    o = np.asarray([[100.0], [100.0]], dtype=np.float64)
    h = np.asarray([[100.0], [100.0]], dtype=np.float64)
    l = np.asarray([[100.0], [80.0]], dtype=np.float64)
    c = np.asarray([[100.0], [85.0]], dtype=np.float64)
    entry_leader = np.zeros((2, 1), dtype=bool)
    entry_leader[0, 0] = True
    entry_follower = np.zeros((2, 1), dtype=bool)
    entry_follower[1, 0] = True
    false_mat = np.zeros((2, 1), dtype=bool)

    state = _run(
        _build_mats(o, h, l, c, entry_leader=entry_leader, entry_follower=entry_follower, false_mat=false_mat),
        [
            _strategy(name="leader", entry_setup="entry_leader"),
            _strategy(name="follower", entry_setup="entry_follower", exit_stop=None),
        ],
        compile_options={
            "stats_groups": {
                "Combined": {"members": "ALL", "max_same_symbol": 1},
            },
        },
        symbols=["AAA"],
        statsgroup_exited_this_bar_mode="blocked",
        block_same_bar_reentry=True,
        working_orders_mode="creation_time",
        allow_multi_strategy_same_symbol=True,
        trace_strategies=["leader", "follower"],
    )

    follower_events = _fill_events(state, strategy="follower", symbol_index=0)
    assert not any(rec.get("outcome") == "filled" for rec in follower_events)
    assert bool(state.active[1, 0]) is False


def test_reentry_phase_rechecks_fill_time_for_post_exit_candidate() -> None:
    o = np.asarray([[100.0], [100.0]], dtype=np.float64)
    h = np.asarray([[100.0], [100.0]], dtype=np.float64)
    l = np.asarray([[100.0], [80.0]], dtype=np.float64)
    c = np.asarray([[100.0], [85.0]], dtype=np.float64)
    entry_leader = np.zeros((2, 1), dtype=bool)
    entry_leader[0, 0] = True
    entry_follower = np.zeros((2, 1), dtype=bool)
    entry_follower[1, 0] = True
    false_mat = np.zeros((2, 1), dtype=bool)
    limit_px = np.asarray([[np.nan], [50.0]], dtype=np.float64)

    state = _run(
        _build_mats(o, h, l, c, entry_leader=entry_leader, entry_follower=entry_follower, false_mat=false_mat, limit_px=limit_px),
        [
            _strategy(name="leader", entry_setup="entry_leader"),
            _strategy(name="follower", entry_setup="entry_follower", entry_limit="limit_px", exit_stop=None),
        ],
        compile_options={
            "stats_groups": {
                "Combined": {"members": "ALL", "max_same_symbol": 1},
            },
        },
        symbols=["AAA"],
        entry_order_days=0,
        statsgroup_exited_this_bar_mode="blocked",
        block_same_bar_reentry=True,
        working_orders_mode="creation_time",
        allow_multi_strategy_same_symbol=True,
        trace_strategies=["leader", "follower"],
    )

    follower_events = _fill_events(state, strategy="follower", symbol_index=0)
    # The limit cannot rest (EntryOrderDays 0) and an intrabar touch may precede the stop
    # (Wave Q1), so the re-entry pass cannot use it: it is not allocated there at all.
    assert not any(rec.get("phase") == "reentry" for rec in follower_events)
    assert not any(rec.get("outcome") == "filled" for rec in follower_events)
    assert bool(np.any(state.active[1])) is False


def test_failed_main_candidate_does_not_resurrect_blocked_competitor() -> None:
    o = np.asarray([[100.0, 100.0]], dtype=np.float64)
    h = np.asarray([[100.0, 100.0]], dtype=np.float64)
    l = np.asarray([[100.0, 100.0]], dtype=np.float64)
    c = np.asarray([[100.0, 100.0]], dtype=np.float64)
    entry_sig = np.ones((1, 2), dtype=bool)
    false_mat = np.zeros((1, 2), dtype=bool)
    score = np.asarray([[2.0, 1.0]], dtype=np.float64)
    limit_px = np.asarray([[50.0, np.nan]], dtype=np.float64)

    state = _run(
        _build_mats(o, h, l, c, entry_sig=entry_sig, false_mat=false_mat, score=score, limit_px=limit_px),
        _strategy(entry_limit="limit_px", setup_score="score", exit_stop=None),
        symbols=["AAA", "BBB"],
        entry_order_days=0,
        working_orders_mode="creation_time",
        trace_strategies=["samebar"],
    )

    symbol_a_events = _fill_events(state, strategy="samebar", symbol_index=0)
    symbol_b_events = _fill_events(state, strategy="samebar", symbol_index=1)
    assert any(rec.get("phase") == "main" and rec.get("outcome") == "unresolved_order_no_working_order" for rec in symbol_a_events)
    assert not symbol_b_events
    assert not bool(np.any(state.active))
    assert len(state.trades[0]) == 0
