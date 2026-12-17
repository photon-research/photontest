"""Tracker isolation for the per-strategy and combined sizing bases (E.4).

A real strategy's sizing base must not depend on tracker rows: the cash split
of ``alloc_base_mode="cash"``, the share of ``fixed_sizing_capital`` and the
working-order notional taken off by ``alloc_minus_orders``. Tracker rows keep
their own bases unchanged.
"""

from __future__ import annotations

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.state_digest import state_digest


def _matrices(days: int, symbols: int, *, price: float = 100.0, **extra):
    px = np.full((days, symbols), price, dtype=np.float64)
    matrices = {key: px.copy() for key in ("O", "H", "L", "C")}
    matrices["is_in_universe"] = np.ones((days, symbols), dtype=bool)
    matrices.update(extra)
    return matrices


def _strategy(name: str, entry_setup: str, *, is_tracker: bool = False, **overrides):
    values = dict(
        name=name,
        side="long",
        entry_setup=entry_setup,
        setup_score="1",
        exit_rule="False",
        max_positions=3,
        qty_type="percent",
        quantity=0.1,
        is_tracker=is_tracker,
    )
    values.update(overrides)
    return AdvancedStrategy(**values)


def _run(strategies, matrices, *, selector_mode: str = "sequential", **options):
    portfolio = compile_portfolio(
        strategies,
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=100_000.0,
        symbols=[f"S{i}" for i in range(matrices["C"].shape[1])],
    )
    return run_simulation(
        portfolio,
        selector_mode=selector_mode,
        options={"fee_bps": 0.0, "slippage_bps": 0.0, **options},
    )


def _assert_real_unchanged(baseline, together, real_row: int) -> None:
    """The contract: trades, shares, active flags and account equity."""
    assert baseline.trades[0] == together.trades[real_row]
    np.testing.assert_array_equal(baseline.shares[0], together.shares[real_row])
    np.testing.assert_array_equal(baseline.active[0], together.active[real_row])
    np.testing.assert_array_equal(baseline.equity_curves[:, 0], together.equity_curves[:, 0])


def _digest(state) -> str:
    return state_digest(
        state.trades, state.shares, state.active, state.pend_entry, state.equity_curves
    )


def _run_core_and_loop(strategies, matrices, **options):
    """Run the loop and the compiled core; the core must run and match the loop."""
    loop = _run(strategies, matrices, bar_core="off", **options)
    core = _run(strategies, matrices, bar_core="auto", **options)
    assert core.core_path == "core", core.core_path
    assert _digest(core) == _digest(loop)
    return loop


def _first_bar_entry(days: int = 3) -> np.ndarray:
    entry = np.zeros((days, 1), dtype=bool)
    entry[0, 0] = True
    return entry


@pytest.mark.parametrize("tracker_setup", ["entry", "False"], ids=["trading", "idle"])
def test_cash_base_splits_cash_among_real_strategies_only(tracker_setup: str) -> None:
    # alloc_base_mode="cash": each real strategy sizes from cash / (real strategies).
    # Alone the real row buys 10% of 100k = 100 shares; a tracker row must not halve it.
    matrices = _matrices(3, 1, entry=_first_bar_entry())
    real = _strategy("Real", "entry")
    tracker = _strategy("Shadow", tracker_setup, is_tracker=True)
    options = {"alloc_base_mode": "cash", "use_combined_equity": False}

    baseline = _run_core_and_loop([real], matrices, **options)
    together = _run_core_and_loop([tracker, real], matrices, **options)

    assert baseline.shares[0, 0] == 100.0
    _assert_real_unchanged(baseline, together, real_row=1)
    # the tracker keeps its own base, cash / S (100k / 2 at 10%)
    assert together.shares[0, 0] == (50.0 if tracker_setup == "entry" else 0.0)


def test_cash_base_setupskip_equity_ignores_tracker_rows() -> None:
    # SetupSkip reads the same per-strategy base: 10% of 100k passes the 6000 floor,
    # 10% of 100k / 2 would not. Loop only (the core declines FlatExpr SetupSkip).
    matrices = _matrices(3, 1, entry=_first_bar_entry())
    real = _strategy(
        "Real", "entry", qty_type="shares", quantity=1.0, setup_skip="Equity * 0.1 < 6000"
    )
    tracker = _strategy("Shadow", "False", is_tracker=True)
    options = {"alloc_base_mode": "cash", "use_combined_equity": False, "bar_core": "off"}

    baseline = _run([real], matrices, **options)
    together = _run([real, tracker], matrices, **options)

    assert baseline.shares[0, 0] == 1.0
    _assert_real_unchanged(baseline, together, real_row=0)


@pytest.mark.parametrize("tracker_setup", ["entry", "False"], ids=["trading", "idle"])
def test_fixed_capital_is_shared_among_real_strategies_only(tracker_setup: str) -> None:
    # fixed_sizing_capital with strategy-equity sizing: the real row owns all of the
    # 50k fixed capital (10% = 50 shares); a tracker's basis must not take a share.
    matrices = _matrices(3, 1, entry=_first_bar_entry())
    real = _strategy("Real", "entry")
    tracker = _strategy("Shadow", tracker_setup, is_tracker=True)
    options = {"fixed_sizing_capital": 50_000.0, "use_combined_equity": False}

    baseline = _run_core_and_loop([real], matrices, **options)
    together = _run_core_and_loop([tracker, real], matrices, **options)

    assert baseline.shares[0, 0] == 50.0
    _assert_real_unchanged(baseline, together, real_row=1)
    # the tracker keeps its share of the total basis: 50k * 100k / 200k at 10%
    assert together.shares[0, 0] == (25.0 if tracker_setup == "entry" else 0.0)


def test_fixed_capital_per_strategy_cash_budget_ignores_tracker_rows() -> None:
    # shared_cash=False clips each entry to the strategy's share of the fixed capital.
    # Alone: 90% of 50k = 450 shares fits the 50k budget. The core runs separate
    # accounts too and must match the loop.
    matrices = _matrices(3, 1, entry=_first_bar_entry())
    real = _strategy("Real", "entry", quantity=0.9)
    tracker = _strategy("Shadow", "False", is_tracker=True)
    options = {"fixed_sizing_capital": 50_000.0, "shared_cash": False}

    baseline = _run_core_and_loop([real], matrices, **options)
    together = _run_core_and_loop([real, tracker], matrices, **options)

    assert baseline.shares[0, 0] == 450.0
    _assert_real_unchanged(baseline, together, real_row=0)


def test_fixed_capital_pyramid_add_budget_ignores_tracker_rows() -> None:
    # A pyramid add under shared_cash=False is clipped by the strategy's share of the
    # fixed capital marked at the close. Loop only (the core declines pyramiding).
    entry = np.zeros((4, 1), dtype=bool)
    entry[[0, 2], 0] = True
    matrices = _matrices(4, 1, entry=entry)
    real = _strategy(
        "Real", "entry", qty_type="shares", quantity=200.0, max_positions=1,
        allow_pyramid=True, max_pyramid=1,
    )
    tracker = _strategy("Shadow", "False", is_tracker=True)
    options = {
        "fixed_sizing_capital": 50_000.0,
        "shared_cash": False,
        "use_combined_equity": False,
        "bar_core": "off",
    }

    baseline = _run([real], matrices, **options)
    together = _run([real, tracker], matrices, **options)

    # 200 shares fit the 50k budget either way; the 200-share add fits the 30k left
    # alone, but would be clipped if a tracker took a share of the fixed capital
    assert baseline.shares[0, 0] == 400.0
    _assert_real_unchanged(baseline, together, real_row=0)


@pytest.mark.parametrize("tracker_first", [True, False])
def test_alloc_minus_orders_ignores_tracker_working_orders(tracker_first: bool) -> None:
    # The tracker rests a 500-share limit at 50 (never fills) from bar 0. The real
    # strategy enters S1 at bar 1 with 10% of the combined base: 100 shares alone.
    # The tracker's order notional must not come off the real base. The core
    # declines alloc_minus_orders, so this runs in the loop only.
    tracker_entry = np.zeros((4, 2), dtype=bool)
    tracker_entry[0, 0] = True
    real_entry = np.zeros((4, 2), dtype=bool)
    real_entry[1, 1] = True
    matrices = _matrices(
        4, 2, tracker_entry=tracker_entry, real_entry=real_entry,
        limit_px=np.full((4, 2), 50.0),
    )
    real = _strategy("Real", "real_entry")
    tracker = _strategy(
        "Shadow", "tracker_entry", is_tracker=True, qty_type="shares", quantity=500.0,
        entry_limit="limit_px",
    )
    options = {
        "alloc_minus_orders": True,
        "working_orders_mode": "creation_time",
        "entry_order_days": 5,
        "bar_core": "off",
    }
    strategies = [tracker, real] if tracker_first else [real, tracker]
    real_row = 1 if tracker_first else 0

    baseline = _run([real], matrices, **options)
    together = _run(strategies, matrices, **options)

    assert baseline.shares[0, 1] == 100.0
    _assert_real_unchanged(baseline, together, real_row=real_row)
    # the tracker's own order is untouched: still resting, nothing filled
    tracker_row = 1 - real_row
    assert bool(together.pend_entry[tracker_row, 0]) is True
    assert together.trades[tracker_row] == []


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_cash_base_reads_the_strategy_cash_bucket_under_separate_accounts(bar_core: str) -> None:
    # CASH-5: with shared_cash=False each strategy sizes from its own cash bucket (its
    # allocation), not cash / S. A holds 75k and B 25k, so 10% buys 75 and 25 shares.
    entry = np.zeros((3, 2), dtype=bool)
    entry[0, :] = True
    matrices = _matrices(3, 2, entry_a=entry[:, [0, 0]] & np.array([True, False]),
                         entry_b=entry[:, [1, 1]] & np.array([False, True]))
    a = _strategy("A", "entry_a", allocation=0.75)
    b = _strategy("B", "entry_b", allocation=0.25)
    options = {"alloc_base_mode": "cash", "use_combined_equity": False, "shared_cash": False}
    state = _run([a, b], matrices, bar_core=bar_core, **options)
    assert state.shares[0, 0] == 75.0
    assert state.shares[1, 1] == 25.0
    if bar_core == "auto":
        assert state.core_path == "core", state.core_path
        assert _digest(state) == _digest(_run([a, b], matrices, bar_core="off", **options))
