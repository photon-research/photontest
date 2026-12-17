"""Extern(name) dependencies under StrategyScore ordering.

With StrategyScore the sequential and turns allocators run over permuted strategy rows;
an Extern dependency must still name the same strategy, whatever the order, and a
tracker's score must not move real strategies' Extern checks (E.4).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _matrices(days: int, symbols: int, **extra):
    px = np.full((days, symbols), 100.0)
    matrices = {key: px.copy() for key in ("O", "H", "L", "C")}
    matrices["is_in_universe"] = np.ones((days, symbols), dtype=bool)
    matrices.update(extra)
    return matrices


def _strategy(name: str, entry: str, **overrides):
    values = dict(name=name, side="long", entry_setup=entry, setup_score="1", exit_rule="False",
                  max_positions=3, qty_type="shares", quantity=1.0)
    values.update(overrides)
    return AdvancedStrategy(**values)


def _run(strategies, matrices, selector_mode: str):
    portfolio = compile_portfolio(strategies, matrices, options={"use_prev_bar_for_entries": False},
                                  initial_capital=100_000.0,
                                  symbols=[f"S{i}" for i in range(matrices["C"].shape[1])])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_simulation(portfolio, selector_mode=selector_mode,
                              options={"fee_bps": 0.0, "slippage_bps": 0.0,
                                       "allow_multi_strategy_same_symbol": True})


@pytest.mark.parametrize("selector_mode", ["sequential", "turns"])
def test_extern_gate_holds_when_the_dependent_strategy_sorts_first(selector_mode: str) -> None:
    # alpha never signals, so beta's Extern(alpha) gate must keep beta flat, also when
    # beta's higher StrategyScore puts it first (it used to read its own row and pass).
    matrices = _matrices(3, 1, sig_a=np.zeros((3, 1), dtype=bool), sig_b=np.ones((3, 1), dtype=bool))
    for beta_score in (0.0, 2.0):
        state = _run([_strategy("alpha", "sig_a", strategy_score=1.0),
                      _strategy("beta", "sig_b & Extern(alpha)", strategy_score=beta_score)],
                     matrices, selector_mode)
        assert state.trades[1] == [], beta_score
        assert not state.active[1].any(), beta_score


@pytest.mark.parametrize("selector_mode", ["sequential", "turns"])
@pytest.mark.parametrize(("real_scores", "tracker_score"), [((0.0, 0.0), 1.0), ((2.0, 1.0), 3.0)])
def test_tracker_score_leaves_real_extern_checks_unchanged(
    selector_mode: str, real_scores: tuple[float, float], tracker_score: float
) -> None:
    matrices = _matrices(3, 2, sig_a=np.ones((3, 2), dtype=bool), sig_b=np.ones((3, 2), dtype=bool),
                         sig_t=np.array([[False, True]] * 3))
    real = [_strategy("alpha", "sig_a", strategy_score=real_scores[0]),
            _strategy("beta", "sig_b & Extern(alpha)", strategy_score=real_scores[1])]
    tracker = _strategy("shadow", "sig_t", is_tracker=True, strategy_score=tracker_score)

    alone = _run(real, matrices, selector_mode)
    together = _run(real + [tracker], matrices, selector_mode)

    assert alone.active[1].all()
    for row in range(2):
        assert alone.trades[row] == together.trades[row]
        np.testing.assert_array_equal(alone.shares[row], together.shares[row])
    np.testing.assert_array_equal(alone.equity_curves[:, 0], together.equity_curves[:, 0])


@pytest.mark.parametrize("selector_mode", ["sequential", "realtest"])
def test_unclocked_strategy_score_reads_the_strategys_own_symbol(selector_mode: str) -> None:
    # SSS-1: a StrategyScore formula reads the strategy's first candidate symbol. Unclocked
    # strategies used to read symbol 0, so "C" scored beta (trading S1, close 120) with S0's
    # close 100, tied it with alpha, and alpha took the bar's only new entry.
    matrices = _matrices(3, 2, sig_a=np.array([[True, False]] * 3), sig_b=np.array([[False, True]] * 3))
    matrices["C"] = np.array([[100.0, 120.0]] * 3)
    strategies = [_strategy("alpha", "sig_a", strategy_score="C", symbols=["S0"], entry_time="this_close"),
                  _strategy("beta", "sig_b", strategy_score="C", symbols=["S1"], entry_time="this_close")]
    portfolio = compile_portfolio(strategies, matrices, options={"use_prev_bar_for_entries": False},
                                  initial_capital=100_000.0, symbols=["S0", "S1"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        state = run_simulation(portfolio, selector_mode=selector_mode,
                               options={"max_new_entries": 1, "liquidate_on_end": True})

    first_entry = {name: min(int(t["entry_date"]) for t in state.trades[si])
                   for si, name in enumerate(("alpha", "beta"))}
    assert first_entry["beta"] < first_entry["alpha"]


@pytest.mark.parametrize("selector_mode", ["realtest", "sequential"])
def test_strategy_score_sets_the_cash_priority_of_fills(selector_mode: str) -> None:
    # SSS-3: fills materialise in StrategyScore order, so the higher-score strategy (beta,
    # listed second) takes the cash first: 600 shares, and alpha gets the 400 left (the
    # RealTest selector's fill is clipped to the cash left). The Python selectors' fills went
    # by strategy row instead.
    matrices = _matrices(3, 2, sig=np.array([[True, False], [False, False], [False, False]]))
    strategies = [_strategy(name, "sig", strategy_score=score, symbols=[symbol], qty_type="percent",
                            quantity=0.6)
                  for name, score, symbol in (("alpha", 1.0, "S0"), ("beta", 2.0, "S1"))]
    matrices["sig"] = np.array([[True, True], [False, False], [False, False]])
    portfolio = compile_portfolio(strategies, matrices, options={"use_prev_bar_for_entries": False},
                                  initial_capital=100_000.0, symbols=["S0", "S1"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        state = run_simulation(portfolio, selector_mode=selector_mode,
                               options={"fee_bps": 0.0, "slippage_bps": 0.0, "qty_round_step": 1.0,
                                        "liquidate_on_end": False})

    assert (float(state.shares[0, 0]), float(state.shares[1, 1])) == (400.0, 600.0)


def test_open_fills_take_cash_before_next_close_fills() -> None:
    # NC-2: the main pass fills open-class entries before close-class ones, so a NextOpen
    # entry is not starved by a NextClose entry of a
    # lower strategy row that fills later, at the close.
    matrices = _matrices(4, 2, sig=np.array([[True, True]] + [[False, False]] * 3))
    strategies = [_strategy("closer", "sig", symbols=["S0"], entry_time="next_close",
                            qty_type="percent", quantity=0.6),
                  _strategy("opener", "sig", symbols=["S1"], entry_time="next_open",
                            qty_type="percent", quantity=0.6)]
    portfolio = compile_portfolio(strategies, matrices, options={"use_prev_bar_for_entries": False},
                                  initial_capital=100_000.0, symbols=["S0", "S1"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        state = run_simulation(portfolio, selector_mode="sequential",
                               options={"fee_bps": 0.0, "slippage_bps": 0.0, "qty_round_step": 1.0,
                                        "liquidate_on_end": False})

    assert (float(state.shares[0, 0]), float(state.shares[1, 1])) == (400.0, 600.0)
