"""Tracker isolation in the result layer (E.4).

Dense ``build_results`` and the sparse stitcher decide whether a lone real strategy
covers the account, and whether an UNALLOCATED_CASH row is needed, from a strategy
count. A tracker observes the book and must not enter that count: the real row
(headline curve, final equity, curve role, account summary), the account summary
and the list of non-tracker result rows must match the same run with the tracker
removed. Each case charges commission, so the net account curve and the gross
attribution curve differ and a wrong choice between them shows.
"""

from __future__ import annotations

from copy import deepcopy
import warnings

import numpy as np
import pytest

from examples.strategy_library.intraday.selector_first_premarket_gap_and_go import (
    ENGINE_OPTIONS as M2_ENGINE_OPTIONS,
    build_demo_data as build_m2_demo_data,
    create_strategy as create_m2_strategy,
)
from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.results import build_results
from photontest.engine.run import run_backtest


def _matrices():
    closes = np.array(
        [[100.0, 50.0], [101.0, 51.0], [103.0, 49.0], [102.0, 52.0], [104.0, 53.0]]
    )
    matrices = {
        "C": closes.copy(),
        "O": closes.copy(),
        "H": closes * 1.01,
        "L": closes * 0.99,
        "V": np.full_like(closes, 1e7),
        "is_in_universe": np.ones(closes.shape, dtype=bool),
        "never": np.zeros(closes.shape, dtype=bool),
    }
    for name, (bar, column) in (("RealEntry", (0, 0)), ("TrackerEntry", (1, 1))):
        matrices[name] = np.zeros(closes.shape, dtype=bool)
        matrices[name][bar, column] = True
    return matrices


def _strategy(name: str, entry_setup: str, exit_rule: str, *, is_tracker: bool = False, **overrides):
    return AdvancedStrategy(
        name=name,
        side="long",
        entry_setup=entry_setup,
        setup_score="1",
        exit_rule=exit_rule,
        max_positions=3,
        qty_type="percent",
        quantity=0.1,
        is_tracker=is_tracker,
        **overrides,
    )


# The real strategy closes its only trade; the "open" tracker still holds a position at the end.
# A half-allocated real strategy does not cover the account, so its row stays attribution.
REALS = {
    "full": _strategy("Real", "RealEntry", "BarsHeld >= 2"),
    "half": _strategy("Real", "RealEntry", "BarsHeld >= 2", allocation=0.5),
}
REAL = REALS["full"]
TRACKERS = {
    "idle": _strategy("Shadow", "never", "False", is_tracker=True),
    "open": _strategy("Shadow", "TrackerEntry", "False", is_tracker=True),
}


def _dense(strategies, bar_core: str):
    portfolio = compile_portfolio(
        strategies,
        _matrices(),
        options={"use_prev_bar_for_entries": False},
        initial_capital=100_000.0,
        symbols=["S0", "S1"],
    )
    state = run_simulation(
        portfolio,
        options={
            "slippage_bps": 0.0,
            "liquidate_on_end": False,
            "fee_model": "commission",
            "commission_fixed": 5.0,
            "bar_core": bar_core,
        },
    )
    return state, build_results(state, portfolio)


def _names(results) -> list[str]:
    return [row["strategy_name"] for row in results if not row.get("is_tracker", False)]


@pytest.mark.parametrize("tracker_first", [False, True])
@pytest.mark.parametrize("tracker_kind", sorted(TRACKERS))
@pytest.mark.parametrize("real_kind", sorted(REALS))
@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_dense_solo_real_row_ignores_tracker(bar_core, real_kind, tracker_kind, tracker_first):
    real_strategy, tracker = REALS[real_kind], TRACKERS[tracker_kind]
    alone_state, alone = _dense([real_strategy], bar_core)
    together_state, together = _dense(
        [tracker, real_strategy] if tracker_first else [real_strategy, tracker], bar_core
    )
    if bar_core == "auto":
        assert together_state.core_path == "core"
    # The simulation is already tracker-free; only the result layer is under test.
    np.testing.assert_array_equal(alone_state.equity_curves[:, 0], together_state.equity_curves[:, 0])
    alone_rows = {row["strategy_name"]: row for row in alone}
    together_rows = {row["strategy_name"]: row for row in together}
    real = alone_rows["Real"]
    if real_kind == "full":
        assert real["equity_curve_role"] == "account"
        assert real["equity_curve"] != real["equity_curve_alloc"]

    assert together_rows["Real"] == real
    assert together_rows["PORTFOLIO"]["account_summary"] == alone_rows["PORTFOLIO"]["account_summary"]
    assert _names(together) == _names(alone)
    if tracker_kind == "open":
        assert together_state.active[0 if tracker_first else 1].any()
        assert alone_rows["PORTFOLIO"]["account_summary"]["position_mark_value"] == 0.0


@pytest.mark.parametrize("tracker_first", [False, True])
@pytest.mark.parametrize("tracker_kind", sorted(TRACKERS))
def test_dense_results_core_matches_loop(tracker_kind, tracker_first):
    tracker = TRACKERS[tracker_kind]
    strategies = [tracker, REAL] if tracker_first else [REAL, tracker]
    _, loop = _dense(strategies, "off")
    core_state, core = _dense(strategies, "auto")
    assert core_state.core_path == "core"
    assert core == loop


@pytest.mark.parametrize("tracker_first", [False, True])
@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_public_run_solo_real_row_ignores_tracker(bar_core, tracker_first):
    data = build_m2_demo_data(symbols=["ALPHA", "BETA"])
    options = {
        **M2_ENGINE_OPTIONS,
        "exit_time": "this_close",
        "selector_mode": "realtest",
        "fee_model": "commission",
        "commission_fixed": 25.0,
        "bar_core": bar_core,
    }
    real = create_m2_strategy(["ALPHA", "BETA"])
    tracker = deepcopy(real)
    tracker.name = "Shadow"
    tracker.is_tracker = True
    strategies = [tracker, deepcopy(real)] if tracker_first else [deepcopy(real), tracker]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alone = run_backtest([deepcopy(real)], data, options=options)
        together = run_backtest(strategies, data, options=options)
    assert alone["equity_curve"] != alone["equity_curve_alloc"]
    assert next(row for row in together if row["strategy_name"] == real.name) == alone
    assert _names(together) == [real.name, "PORTFOLIO"]
