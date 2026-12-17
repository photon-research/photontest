"""Wave Q2: a resting intrabar stop is set before the bar trades. Its formula must read the
runtime scalars (equity, exposure) and the since-entry watermarks of the last completed bar,
never the current bar's later high, low or close. Controls change only bar 2's later prices
and assert that the stop decision on bar 2 does not move (bar 3 may react to them)."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _run(exit_stop: str, *, bar_core: str, high2: float = 101.0, close2: float = 100.0,
         quantity: float = 5.0, side: str = "long", low2: float = 99.0, **opts):
    d = 4
    o = np.full((d, 1), 100.0)
    h = np.full((d, 1), 101.0)
    low = np.full((d, 1), 99.0)
    c = np.full((d, 1), 100.0)
    h[2, 0] = high2
    c[2, 0] = close2
    low[2, 0] = low2
    if side == "short":
        low[2, 0] = 200.0 - high2
        h[2, 0] = 101.0
        c[2, 0] = 200.0 - close2
    entry = np.zeros((d, 1), dtype=bool)
    entry[0, 0] = True
    mats = {"O": o, "H": h, "L": low, "C": c, "V": np.full((d, 1), 1e6),
            "is_in_universe": np.ones((d, 1), dtype=bool), "entry": entry,
            "false_mat": np.zeros((d, 1), dtype=bool)}
    strategy = AdvancedStrategy(name="s", side=side, entry_setup="entry", setup_score="1",
                                exit_rule="false_mat", exit_stop=exit_stop, max_positions=1,
                                qty_type="shares", quantity=quantity)
    portfolio = compile_portfolio([strategy], mats, options={"use_prev_bar_for_entries": False},
                                  initial_capital=1_000.0, symbols=["AAA"])
    state = run_simulation(portfolio, selector_mode="sequential", options={"bar_core": bar_core, **opts})
    assert state.core_path == ("core" if bar_core == "auto" else None)
    return [(t["exit_date"], t["exit_kind"], t["exit_price"]) for t in state.trades[0]
            if t["exit_date"] <= 2]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_trailing_stop_does_not_read_the_current_bar_high(bar_core):
    # previous high 101 -> stop 90.9; a later high of 120 on bar 2 must not lift it to 108
    # (which then "gaps" through the earlier open at 100)
    plain = _run("high_since_entry * 0.9", bar_core=bar_core)
    spike = _run("high_since_entry * 0.9", bar_core=bar_core, high2=120.0)
    assert plain == []
    assert spike == plain


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_short_trailing_stop_does_not_read_the_current_bar_low(bar_core):
    plain = _run("low_since_entry * 1.1", bar_core=bar_core, side="short")
    spike = _run("low_since_entry * 1.1", bar_core=bar_core, side="short", high2=120.0)
    assert plain == []
    assert spike == plain


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_stop_does_not_read_the_current_close_equity(bar_core):
    # 5 shares: equity 1,000 at the close of 100, 1,100 at a close of 120 on bar 2
    rule = "if(equity > 1050, 99.5, 50)"
    plain = _run(rule, bar_core=bar_core)
    rally = _run(rule, bar_core=bar_core, close2=120.0)
    assert plain == []
    assert rally == plain


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_stop_does_not_read_the_current_close_exposure(bar_core):
    rule = "if(netexp > 0.52, 99.5, 50)"
    plain = _run(rule, bar_core=bar_core)
    rally = _run(rule, bar_core=bar_core, close2=120.0)
    assert plain == []
    assert rally == plain


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_stop_does_not_read_the_current_bar_excursion(bar_core):
    # MAE through bar 1 is -1%; bar 2's later low of 92 (-8%) must not set the stop it trades
    rule = "if(mae < -0.05, 99.5, 50)"
    plain = _run(rule, bar_core=bar_core, track_excursions=True)
    drop = _run(rule, bar_core=bar_core, low2=92.0, track_excursions=True)
    assert plain == []
    assert drop == plain


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_stop_attached_to_an_intrabar_entry_starts_at_the_entry(bar_core):
    # a buy limit at 99 fills on bar 1; its same-bar trailing stop starts at the fill (94.05),
    # not at bar 1's later high of 120 (114, which the bar's low of 95 then "touches")
    def run(high1):
        d = 3
        o, h, low, c = (np.full((d, 1), 100.0) for _ in range(4))
        h += 1.0
        low -= 1.0
        h[1, 0], low[1, 0] = high1, 95.0
        entry = np.zeros((d, 1), dtype=bool)
        entry[1, 0] = True
        mats = {"O": o, "H": h, "L": low, "C": c, "V": np.full((d, 1), 1e6),
                "is_in_universe": np.ones((d, 1), dtype=bool), "entry": entry,
                "false_mat": np.zeros((d, 1), dtype=bool)}
        strategy = AdvancedStrategy(name="s", side="long", entry_setup="entry", setup_score="1",
                                    entry_limit="99.0", exit_rule="false_mat",
                                    exit_stop="high_since_entry * 0.95", max_positions=1,
                                    qty_type="shares", quantity=1.0)
        portfolio = compile_portfolio([strategy], mats, options={"use_prev_bar_for_entries": False},
                                      initial_capital=1_000.0, symbols=["AAA"])
        state = run_simulation(portfolio, selector_mode="sequential", options={"bar_core": bar_core})
        assert state.core_path == ("core" if bar_core == "auto" else None)
        return [(t["entry_date"], t["exit_date"], t["exit_kind"]) for t in state.trades[0]
                if t["exit_date"] <= 1]
    assert run(101.0) == []
    assert run(120.0) == []


def _two_symbol_run(strategies, *, bar_core, low_a: float):
    # A and B are held from bar 0; on bar 2 only A's later low differs between the runs
    d = 4
    o, h, low, c = (np.full((d, 2), 100.0) for _ in range(4))
    h += 1.0
    low -= 1.0
    low[2, 0] = low_a
    entry = np.zeros((d, 2), dtype=bool)
    entry[0] = True
    mats = {"O": o, "H": h, "L": low, "C": c, "V": np.full((d, 2), 1e6),
            "is_in_universe": np.ones((d, 2), dtype=bool), "entry": entry,
            "entry_a": entry & np.array([True, False]), "entry_b": entry & np.array([False, True]),
            "false_mat": np.zeros((d, 2), dtype=bool)}
    portfolio = compile_portfolio(strategies, mats, options={"use_prev_bar_for_entries": False},
                                  initial_capital=10_000.0, symbols=["AAA", "BBB"])
    state = run_simulation(portfolio, selector_mode="sequential",
                           options={"bar_core": bar_core, "fee_bps": 0.0, "slippage_bps": 0.0})
    assert state.core_path == ("core" if bar_core == "auto" else None)
    return [(si, t["symbol_idx"], t["exit_date"], t["exit_kind"]) for si, rows in enumerate(state.trades)
            for t in rows if t["exit_date"] <= 2]


def _holder(name, entry, exit_stop):
    return AdvancedStrategy(name=name, side="long", entry_setup=entry, setup_score="1",
                            exit_rule="false_mat", exit_stop=exit_stop, max_positions=2,
                            qty_type="shares", quantity=10.0)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_another_symbols_intrabar_exit_does_not_move_a_resting_stop_through_own_equity(bar_core):
    # A's stop at 95 fills on bar 2 only when A's later low reaches it (realized -50). B's
    # resting stop was set before the bar traded: OwnEquity 10,000 keeps it at 95 either way
    rule = "if(OwnEquity < 9970, 99.5, 95)"
    calm = _two_symbol_run([_holder("s", "entry", rule)], bar_core=bar_core, low_a=99.0)
    drop = _two_symbol_run([_holder("s", "entry", rule)], bar_core=bar_core, low_a=90.0)
    assert calm == []
    assert drop == [(0, 0, 2, "stop")]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_another_strategys_intrabar_exit_does_not_move_a_resting_stop_through_account_equity(bar_core):
    strategies = [_holder("a", "entry_a", "95"),
                  _holder("b", "entry_b", "if(AccountEquity < 9970, 99.5, 95)")]
    calm = _two_symbol_run(strategies, bar_core=bar_core, low_a=99.0)
    drop = _two_symbol_run(strategies, bar_core=bar_core, low_a=90.0)
    assert calm == []
    assert drop == [(0, 0, 2, "stop")]
