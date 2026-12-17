"""Wave Q1: the same-bar re-entry pass must not fill at the bar's open (or at an earlier
intrabar touch) with capacity that a later intrabar exit freed. Controls change only the
bar's later low (the exit happens or not) and assert that the earlier decisions stay put."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _run(low_bar1: float, *, bar_core: str, follower: dict | None = None, close_1: float = 85.0):
    o = np.asarray([[100.0], [100.0], [85.0]])
    h = np.asarray([[101.0], [101.0], [86.0]])
    low = np.asarray([[99.0], [low_bar1], [84.0]])
    c = np.asarray([[100.0], [close_1], [85.0]])
    e_lead = np.zeros((3, 1), dtype=bool)
    e_lead[0, 0] = True
    e_fol = np.zeros((3, 1), dtype=bool)
    e_fol[1, 0] = True
    mats = {"O": o, "H": h, "L": low, "C": c, "V": np.full((3, 1), 1e6),
            "is_in_universe": np.ones((3, 1), dtype=bool),
            "e_lead": e_lead, "e_fol": e_fol, "false_mat": np.zeros((3, 1), dtype=bool)}
    base = dict(side="long", setup_score="1", exit_rule="false_mat", max_positions=1,
                qty_type="shares", quantity=1.0)
    strategies = [
        AdvancedStrategy(name="leader", entry_setup="e_lead", exit_stop="90.0", **base),
        AdvancedStrategy(name="follower", entry_setup="e_fol", exit_stop=None, **{**base, **(follower or {})}),
    ]
    portfolio = compile_portfolio(
        strategies, mats,
        options={"use_prev_bar_for_entries": False,
                 "stats_groups": {"Combined": {"members": "ALL", "max_same_symbol": 1}}},
        initial_capital=1_000.0, symbols=["AAA"],
    )
    paths = []
    state = run_simulation(portfolio, selector_mode="sequential", options={
        "statsgroup_exited_this_bar_mode": "blocked", "block_same_bar_reentry": True,
        "working_orders_mode": "creation_time", "allow_multi_strategy_same_symbol": True,
        "entry_order_days": 5, "bar_core": bar_core})
    paths.append(state.core_path)
    assert state.core_path == ("core" if bar_core == "auto" else None)
    return state


def _follower_trades(state):
    return [(t["entry_date"], t["entry_price"]) for t in state.trades[1]] + (
        [("open", 1)] if bool(state.active[1, 0]) else [])


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_open_entry_does_not_use_capacity_freed_by_a_later_intrabar_stop(bar_core):
    # bar 1 opens at 100; the follower's market order is for that open. The leader's stop at
    # 90 is touched only later in the bar (low 80) or not at all (low 95). The follower's
    # opening decision must be the same in both: MaxSameSym was full at the open.
    hit = _run(80.0, bar_core=bar_core)
    miss = _run(95.0, bar_core=bar_core, close_1=96.0)
    assert [(t["exit_date"], t["exit_kind"]) for t in hit.trades[0]] == [(1, "stop")]
    assert not bool(hit.active[1, 0]) and not hit.trades[1]
    assert not bool(miss.active[1, 0]) and not miss.trades[1]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_new_price_order_does_not_use_an_earlier_touch_after_a_later_exit(bar_core):
    # A follower buy limit at 99 is touched at the open-side range before the stop; with the
    # freed slot known only after the stop, it may rest but not fill on this bar.
    lim = {"entry_limit": "99.0"}
    hit = _run(80.0, bar_core=bar_core, follower=lim)
    assert not any(t["entry_date"] == 1 for t in hit.trades[1])
    assert not (bool(hit.active[1, 0]) and int(hit.entry_bar_idx[1, 0]) == 1)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_close_entry_may_use_capacity_freed_by_an_intrabar_stop(bar_core):
    # A ThisClose follower executes after the stop: the re-entry pass still admits it.
    hit = _run(80.0, bar_core=bar_core, follower={"entry_time": "this_close"})
    assert bool(hit.active[1, 0]) or hit.trades[1]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_discarded_opening_candidate_does_not_take_the_close_entrys_capacity(bar_core):
    # After the leader's intrabar stop frees MaxSameSym, the re-entry pass can use only the
    # ThisClose entry. The opening market candidate listed before it would fill at the open,
    # which came before the stop: it must not reserve the slot and then be thrown away.
    o = np.asarray([[100.0], [100.0], [85.0]])
    h = np.asarray([[101.0], [101.0], [86.0]])
    low = np.asarray([[99.0], [80.0], [84.0]])
    c = np.asarray([[100.0], [85.0], [85.0]])
    e_lead = np.zeros((3, 1), dtype=bool)
    e_lead[0, 0] = True
    e_fol = np.zeros((3, 1), dtype=bool)
    e_fol[1, 0] = True
    mats = {"O": o, "H": h, "L": low, "C": c, "V": np.full((3, 1), 1e6),
            "is_in_universe": np.ones((3, 1), dtype=bool),
            "e_lead": e_lead, "e_fol": e_fol, "false_mat": np.zeros((3, 1), dtype=bool)}
    base = dict(side="long", setup_score="1", exit_rule="false_mat", max_positions=1,
                qty_type="shares", quantity=1.0)
    strategies = [
        AdvancedStrategy(name="leader", entry_setup="e_lead", exit_stop="90.0", **base),
        AdvancedStrategy(name="opener", entry_setup="e_fol", **base),
        AdvancedStrategy(name="closer", entry_setup="e_fol", entry_time="this_close", **base),
    ]
    portfolio = compile_portfolio(
        strategies, mats,
        options={"use_prev_bar_for_entries": False,
                 "stats_groups": {"Combined": {"members": "ALL", "max_same_symbol": 1}}},
        initial_capital=1_000.0, symbols=["AAA"],
    )
    state = run_simulation(portfolio, selector_mode="sequential", options={
        "statsgroup_exited_this_bar_mode": "blocked", "block_same_bar_reentry": True,
        "working_orders_mode": "creation_time", "allow_multi_strategy_same_symbol": True,
        "entry_order_days": 5, "bar_core": bar_core})
    assert state.core_path == ("core" if bar_core == "auto" else None)
    assert [(t["exit_date"], t["exit_kind"]) for t in state.trades[0]] == [(1, "stop")]
    assert not state.trades[1] and not bool(state.active[1, 0])
    entries = [t["entry_date"] for t in state.trades[2]] + (
        [int(state.entry_bar_idx[2, 0])] if bool(state.active[2, 0]) else [])
    assert entries == [1]
