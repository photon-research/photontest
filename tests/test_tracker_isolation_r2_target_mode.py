"""Tracker isolation in target mode (E.4).

A real target strategy's quantity formula must read NetExp/LongExp/ShortExp/GrossExp
from the account's positions only, like the orders path does. And a tracker target
batch must not rebuild the account's StatsGroup cap book mid bar: a tracker that is in
no cap group never reads or reserves that book, so a real re-entry checked later in
the bar must see the same book as in the run without the tracker.

The compiled core declines target mode, so ``bar_core="auto"`` falls back to the loop;
the tests still check that it matches ``bar_core="off"``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.state_digest import state_digest


def _matrices(close: np.ndarray, **extra):
    close = np.asarray(close, dtype=np.float64)
    matrices = {key: close.copy() for key in ("O", "H", "L", "C")}
    matrices["V"] = np.full_like(close, 1e7)
    matrices["is_in_universe"] = np.ones(close.shape, dtype=bool)
    matrices.update(extra)
    return matrices


def _orders_strategy(name: str, *, side: str = "long", quantity: float, is_tracker: bool):
    return AdvancedStrategy(
        name=name,
        side=side,
        entry_setup="True",
        setup_score="1",
        exit_rule="False",
        max_positions=3,
        qty_type="percent",
        quantity=quantity,
        is_tracker=is_tracker,
    )


def _target_strategy(
    name: str, quantity_expr: str, *, timing: str = "this_close", is_tracker: bool = False
):
    return AdvancedStrategy(
        name=name,
        position_mode="target",
        side="long",
        entry_setup="",
        exit_rule="",
        quantity_expr=quantity_expr,
        qty_type="shares",
        entry_time=timing,
        exit_time=timing,
        is_tracker=is_tracker,
    )


def _run(strategies, matrices, *, bar_core: str, compile_options=None):
    options = {"use_prev_bar_for_entries": False, "liquidate_on_end": False}
    options.update(compile_options or {})
    portfolio = compile_portfolio(
        strategies,
        matrices,
        options=options,
        initial_capital=100_000.0,
        symbols=[f"S{i}" for i in range(matrices["C"].shape[1])],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_simulation(
            portfolio,
            selector_mode="realtest",
            options={"fee_bps": 0.0, "slippage_bps": 0.0, "bar_core": bar_core, **options},
        )


def _digest(state) -> str:
    return state_digest(
        state.trades, state.shares, state.active, state.pend_entry, state.equity_curves
    )


def _run_auto_and_loop(strategies, matrices, **kwargs):
    """Run the loop and bar_core='auto' (a fallback here); both must agree."""
    loop = _run(strategies, matrices, bar_core="off", **kwargs)
    auto = _run(strategies, matrices, bar_core="auto", **kwargs)
    assert _digest(auto) == _digest(loop)
    return loop


def _assert_real_unchanged(baseline, together, real_row: int, baseline_row: int = 0) -> None:
    """The contract: trades, shares, active flags and account equity."""
    assert baseline.trades[baseline_row] == together.trades[real_row]
    np.testing.assert_array_equal(baseline.shares[baseline_row], together.shares[real_row])
    np.testing.assert_array_equal(baseline.active[baseline_row], together.active[real_row])
    np.testing.assert_array_equal(baseline.equity_curves[:, 0], together.equity_curves[:, 0])


_MOVING = np.column_stack(
    [[100.0, 102.0, 99.0, 105.0, 110.0, 108.0], [50.0, 49.0, 51.0, 53.0, 52.0, 55.0]]
)


@pytest.mark.parametrize(
    ("quantity_expr", "tracker_side"),
    [
        ("1 + LongExp * 100", "long"),
        ("1 + NetExp * 100", "long"),
        ("1 + GrossExp * 100", "long"),
        ("1 - ShortExp * 100", "short"),
    ],
)
@pytest.mark.parametrize("tracker_first", [True, False])
def test_target_quantity_exposure_ignores_tracker_positions(
    quantity_expr: str, tracker_side: str, tracker_first: bool
) -> None:
    # Alone, the real target strategy holds 1 share (its own exposure rounds away).
    # A tracker holding 50% of its own capital must not add ~50 shares to the formula.
    matrices = _matrices(np.full((6, 1), 100.0))
    real = _target_strategy("Real", quantity_expr)
    tracker = _orders_strategy("Shadow", side=tracker_side, quantity=0.5, is_tracker=True)
    strategies = [tracker, real] if tracker_first else [real, tracker]
    real_row = 1 if tracker_first else 0

    baseline = _run_auto_and_loop([real], matrices)
    together = _run_auto_and_loop(strategies, matrices)

    assert baseline.shares[0, 0] == 1.0
    assert together.shares[1 - real_row, 0] != 0.0  # the tracker does hold a position
    _assert_real_unchanged(baseline, together, real_row=real_row)


@pytest.mark.parametrize("timing", ["this_close", "next_open"])
def test_target_quantity_exposure_ignores_target_tracker(timing: str) -> None:
    # Moving prices, two symbols: the tracker is itself a target strategy holding 200
    # shares per symbol; the real formula reads GrossExp of the account only.
    matrices = _matrices(_MOVING)
    real = _target_strategy("Real", "1 + GrossExp * 100", timing=timing)
    tracker = _target_strategy("Shadow", "200", is_tracker=True)

    baseline = _run_auto_and_loop([real], matrices)
    together = _run_auto_and_loop([tracker, real], matrices)

    np.testing.assert_array_equal(together.shares[0], [200.0, 200.0])
    _assert_real_unchanged(baseline, together, real_row=1)


# StatsGroup cap book: 4 bars, symbols A, B, C at 100. The real orders strategy enters
# B at bar 0; at bar 1 it enters A and B trades through its 99 stop (low 98), so B
# closes. The same-bar re-entry into B is then checked against max_new_positions=1,
# which A's entry already used: alone, B stays flat. B rallies to 110 afterwards, so a
# wrongly admitted re-entry also moves account equity.


def _cap_matrices(tracker_quantity: float):
    matrices = _matrices(np.full((4, 3), 100.0))
    for key in ("O", "H", "C"):
        matrices[key][2:, 1] = 110.0
    matrices["L"][2:, 1] = 105.0
    matrices["L"][1, 1] = 98.0
    entry = np.zeros((4, 3), dtype=bool)
    entry[0, 1] = True
    entry[1, 0] = True
    entry[1, 1] = True
    stop = np.full((4, 3), 50.0)
    stop[0:2, 1] = 99.0
    tracker_target = np.zeros((4, 3))
    tracker_target[:, 2] = tracker_quantity
    matrices.update(
        ent=entry,
        score=np.tile(np.array([3.0, 2.0, 1.0]), (4, 1)),
        stp=stop,
        tq=tracker_target,
        zero=np.zeros((4, 3)),
    )
    return matrices


def _cap_real():
    return AdvancedStrategy(
        name="Real",
        side="long",
        entry_setup="ent",
        setup_score="score",
        exit_rule="False",
        exit_stop="stp",
        max_positions=10,
        qty_type="shares",
        quantity=1.0,
    )


@pytest.mark.parametrize("group_strategies", [["Real"], "ALL"], ids=["explicit", "wildcard"])
@pytest.mark.parametrize("tracker_quantity", [0.0, 1.0], ids=["idle", "trading"])
@pytest.mark.parametrize(
    "real_target_timing",
    [None, "next_open", "this_close"],
    ids=["no-real-target", "real-target-next-open", "real-target-this-close"],
)
def test_tracker_target_batch_keeps_real_stats_group_book(
    group_strategies, tracker_quantity: float, real_target_timing: str | None
) -> None:
    # The tracker is due at this_close. With real_target_timing None or "next_open" no
    # real target strategy is due at that boundary, so only the tracker batch runs there.
    matrices = _cap_matrices(tracker_quantity)
    reals = [_cap_real()]
    if real_target_timing is not None:
        reals.append(_target_strategy("RealTarget", "zero", timing=real_target_timing))
    tracker = _target_strategy("Shadow", "tq", is_tracker=True)
    compile_options = {
        "block_same_bar_reentry": False,
        "stats_groups": [
            {"name": "acct", "strategies": group_strategies, "max_new_positions": 1}
        ],
    }

    baseline = _run_auto_and_loop(reals, matrices, compile_options=compile_options)
    together = _run_auto_and_loop(
        [tracker, *reals], matrices, compile_options=compile_options
    )

    if real_target_timing != "this_close":
        # (a same-boundary real target batch rebuilds the book in both runs)
        np.testing.assert_array_equal(baseline.shares[0], [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(together.shares[0], [0.0, 0.0, tracker_quantity])
    for row in range(len(reals)):
        _assert_real_unchanged(baseline, together, real_row=row + 1, baseline_row=row)
