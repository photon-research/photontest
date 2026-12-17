"""Focused tracker isolation regressions at driver state boundaries."""

from __future__ import annotations

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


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
        qty_type="shares",
        quantity=1.0,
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


def test_tracker_exit_does_not_trigger_unrelated_real_reentry_attempt() -> None:
    tracker_entry = np.array([[True], [False]], dtype=bool)
    real_entry = np.array([[False], [True]], dtype=bool)
    limit_px = np.array([[50.0], [50.0]], dtype=np.float64)
    matrices = _matrices(
        2,
        1,
        tracker_entry=tracker_entry,
        real_entry=real_entry,
        limit_px=limit_px,
    )
    matrices["L"][1, 0] = 80.0
    tracker = _strategy(
        "Shadow",
        "tracker_entry",
        is_tracker=True,
        exit_stop="90",
    )
    real = _strategy(
        "Real",
        "real_entry",
        entry_limit="limit_px",
    )

    state = _run(
        [real, tracker],
        matrices,
        block_same_bar_reentry=False,
        entry_order_days=0,
        working_orders_mode="creation_time",
        trace_strategies=["Real"],
    )

    real_attempts = [
        event
        for event in state.allocator_trace
        if event.get("event_type") == "fill"
        and event.get("strategy") == "Real"
        and event.get("outcome") == "unresolved_order_no_working_order"
    ]
    assert [event.get("phase") for event in real_attempts] == ["main"]


def test_real_reentry_is_identical_with_independent_tracker() -> None:
    entry = np.ones((2, 1), dtype=bool)
    matrices = _matrices(2, 1, entry=entry)
    matrices["L"][1, 0] = 80.0
    # A same-bar re-entry executes only after the stop, at the close (Wave Q1).
    real = _strategy("Real", "entry", exit_stop="90", entry_time="this_close")
    tracker = _strategy("Shadow", "entry", is_tracker=True, exit_stop="90", entry_time="this_close")

    baseline = _run([real], matrices, block_same_bar_reentry=False)
    together = _run([tracker, real], matrices, block_same_bar_reentry=False)

    assert baseline.trades[0] == together.trades[1]
    assert bool(baseline.active[0, 0]) is True
    assert bool(together.active[1, 0]) is True


def test_tracker_can_reenter_its_own_symbol_after_exit() -> None:
    entry = np.ones((2, 1), dtype=bool)
    matrices = _matrices(2, 1, entry=entry)
    matrices["L"][1, 0] = 80.0
    # A same-bar re-entry executes only after the stop, at the close (Wave Q1).
    tracker = _strategy("Shadow", "entry", is_tracker=True, exit_stop="90", entry_time="this_close")

    state = _run([tracker], matrices, block_same_bar_reentry=False)

    assert len(state.trades[0]) == 1
    assert state.trades[0][0]["exit_date"] == 1
    assert bool(state.active[0, 0]) is True


def test_position_counts_use_account_totals_for_real_and_local_totals_for_tracker() -> None:
    tracker_entry = np.zeros((3, 3), dtype=bool)
    tracker_entry[0, 0] = True
    tracker_entry[1, 1] = True
    real_entry = np.zeros((3, 3), dtype=bool)
    real_entry[1, 2] = True
    matrices = _matrices(
        3,
        3,
        tracker_entry=tracker_entry,
        real_entry=real_entry,
    )
    tracker = _strategy(
        "Shadow",
        "tracker_entry",
        is_tracker=True,
        quantity_expr="PosCount + 1",
    )
    real = _strategy(
        "Real",
        "real_entry",
        quantity_expr="PosCount + 1",
    )

    state = _run([tracker, real], matrices)

    np.testing.assert_array_equal(state.shares[0], np.array([1.0, 2.0, 0.0]))
    np.testing.assert_array_equal(state.shares[1], np.array([0.0, 0.0, 1.0]))


def test_pending_counts_use_account_totals_for_real_and_local_totals_for_tracker() -> None:
    tracker_entry = np.zeros((3, 3), dtype=bool)
    tracker_entry[0, 0] = True
    tracker_entry[1, 1] = True
    real_entry = np.zeros((3, 3), dtype=bool)
    real_entry[1, 2] = True
    limit_px = np.full((3, 3), np.nan, dtype=np.float64)
    limit_px[:, 0] = 50.0
    limit_px[1, 1] = 100.0
    matrices = _matrices(
        3,
        3,
        tracker_entry=tracker_entry,
        real_entry=real_entry,
        limit_px=limit_px,
    )
    tracker = _strategy(
        "Shadow",
        "tracker_entry",
        is_tracker=True,
        entry_limit="limit_px",
        quantity_expr="PendingCount + 1",
    )
    real = _strategy(
        "Real",
        "real_entry",
        quantity_expr="PendingCount + 1",
    )

    state = _run([tracker, real], matrices, entry_order_days=5)

    assert bool(state.pend_entry[0, 0]) is True
    assert state.shares[0, 1] == 2.0
    assert state.shares[1, 2] == 1.0


@pytest.mark.parametrize(
    ("selector_mode", "working_orders_mode"),
    [("sequential", None), ("realtest", "creation_time")],
)
def test_idle_tracker_does_not_change_real_reentry_allocation(
    selector_mode: str, working_orders_mode: str | None
) -> None:
    # The real strategy holds S0; S1 scores higher but is not held. S0's stop
    # hits on bar 1, freeing the only slot. Without a tracker the re-entry
    # allocator sees every signal, schedules S1 (not re-enterable this bar),
    # and the strategy ends flat. An idle tracker must not change that.
    entry = np.array([[True, False], [True, True]], dtype=bool)
    score = np.array([[1.0, 2.0], [1.0, 2.0]], dtype=np.float64)
    matrices = _matrices(2, 2, entry=entry, score=score)
    matrices["L"][1, 0] = 80.0
    real = _strategy(
        "Real", "entry", setup_score="score", max_positions=1, exit_stop="90"
    )
    tracker = _strategy("Shadow", "False", is_tracker=True)
    options = {"block_same_bar_reentry": False}
    if working_orders_mode is not None:
        options["working_orders_mode"] = working_orders_mode

    baseline = _run([real], matrices, selector_mode=selector_mode, **options)
    together = _run([real, tracker], matrices, selector_mode=selector_mode, **options)

    assert not baseline.active[0].any()
    assert baseline.trades[0] == together.trades[0]
    np.testing.assert_array_equal(baseline.active[0], together.active[0])
    np.testing.assert_array_equal(baseline.shares[0], together.shares[0])
