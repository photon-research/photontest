"""Tracker isolation for the strategy runtime-snapshot memo (E.4).

StrategyM2M/MAE/MFE/Equity/Drawdown snapshots are memoized per (strategy, formula
bar). A tracker close drops only tracker snapshots, and a real strategy must read
the same snapshot as in the tracker-free run. Each case compares the real strategy alone with
the same run plus a tracker. StrategyM2M is outside the compiled core, so
bar_core='auto' runs the loop and must match 'off'.
"""

from __future__ import annotations

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation

A, B, C = 0, 1, 2


def _cells(days: int, *cells):
    out = np.zeros((days, 3), dtype=bool)
    for bar, symbol in cells:
        out[bar, symbol] = True
    return out


def _matrices(days: int, **extra):
    px = np.full((days, 3), 100.0, dtype=np.float64)
    matrices = {key: px.copy() for key in ("O", "H", "L", "C")}
    matrices["is_in_universe"] = np.ones(px.shape, dtype=bool)
    matrices["never"] = np.zeros(px.shape, dtype=bool)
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


def _run(strategies, matrices, *, selector_mode: str = "sequential", bar_core="off", **options):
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
        options={"fee_bps": 0.0, "slippage_bps": 0.0, "bar_core": bar_core, **options},
    )


def _trades(state, row: int):
    return [
        (t["entry_date"], t["exit_date"], t["symbol_idx"], t["exit_price"], t["exit_kind"])
        for t in state.trades[row]
    ]


def _assert_same_row(first, first_row: int, second, second_row: int) -> None:
    assert first.trades[first_row] == second.trades[second_row]
    np.testing.assert_array_equal(first.shares[first_row], second.shares[second_row])
    np.testing.assert_array_equal(first.active[first_row], second.active[second_row])


def _assert_real_unchanged(alone, together, row: int) -> None:
    """The real strategy (row 0 alone) and the account equity match the tracker run."""
    _assert_same_row(alone, 0, together, row)
    np.testing.assert_array_equal(alone.equity_curves[:, 0], together.equity_curves[:, 0])


def _assert_auto_matches_off(off, strategies, matrices, **kwargs) -> None:
    auto = _run(strategies, matrices, bar_core="auto", **kwargs)
    assert auto.core_path == "core"  # StrategyM2M exit rules run on the core
    for row in range(len(strategies)):
        _assert_same_row(off, row, auto, row)
    np.testing.assert_array_equal(off.equity_curves, auto.equity_curves)


# R stops out of A on bar 1 while its stop check on B caches R's snapshot, then
# re-enters A at the bar-1 close of 95 (a same-bar re-entry may only execute after the
# exit, at the close: Wave Q1). The re-entry fill refreshes R's snapshot, so R's
# next_close rule reads M2M 5 and exits A on bar 1. A tracker close in that window must
# leave R's decision as it is without the tracker.
_REAL = _strategy(
    "Real", "entR", exit_stop="90", exit_rule="StrategyM2M > 1", exit_time="next_close",
    entry_time="this_close",
)
_REAL_ALONE_TRADES = [
    (0, 1, A, 90.0, "stop"),
    (1, 1, A, 95.0, "market"),
]
_NO_REENTRY_BLOCK = {"block_same_bar_reentry": False}


def _reentry_matrices():
    matrices = _matrices(3, entR=_cells(3, (0, A), (0, B), (1, A)), entT=_cells(3, (0, C)))
    matrices["C"][1, A] = 95.0
    matrices["L"][1, A] = 80.0
    matrices["L"][1, C] = 80.0
    matrices["C"][2, A] = 110.0
    return matrices


@pytest.mark.parametrize("working_orders_mode", ["creation_time"])
@pytest.mark.parametrize("selector_mode", ["sequential", "realtest"])
def test_tracker_intrabar_stop_keeps_real_snapshot(selector_mode, working_orders_mode) -> None:
    matrices = _reentry_matrices()
    tracker = _strategy("Shadow", "entT", is_tracker=True, exit_stop="90")
    kwargs = dict(
        selector_mode=selector_mode, working_orders_mode=working_orders_mode, **_NO_REENTRY_BLOCK
    )

    alone = _run([_REAL], matrices, **kwargs)
    together = _run([_REAL, tracker], matrices, **kwargs)

    # The realtest selector defers a ThisClose re-entry to the close phase, after the rule.
    expected = _REAL_ALONE_TRADES if selector_mode == "sequential" else _REAL_ALONE_TRADES[:1]
    assert _trades(alone, 0) == expected
    assert _trades(together, 1) == [(0, 1, C, 90.0, "stop")]
    _assert_real_unchanged(alone, together, 0)
    _assert_auto_matches_off(together, [_REAL, tracker], matrices, **kwargs)


def test_tracker_close_phase_exit_keeps_real_snapshot() -> None:
    # The tracker is listed first, so its next_close exit closes C between R's
    # re-entry and R's own next_close rule.
    matrices = _reentry_matrices()
    tracker = _strategy(
        "Shadow", "entT", is_tracker=True, exit_rule="True", exit_time="next_close"
    )

    alone = _run([_REAL], matrices, **_NO_REENTRY_BLOCK)
    together = _run([tracker, _REAL], matrices, **_NO_REENTRY_BLOCK)

    assert _trades(alone, 0) == _REAL_ALONE_TRADES
    assert [t[:2] for t in _trades(together, 0)] == [(0, 1)]
    _assert_real_unchanged(alone, together, 1)
    _assert_auto_matches_off(together, [tracker, _REAL], matrices, **_NO_REENTRY_BLOCK)


def test_tracker_stop_keeps_real_snapshot_after_latency_fill() -> None:
    # R's A order fills a bar late (bar 2), after R's stop check on B cached R's
    # snapshot; the tracker's C stops out in between. The fill refreshes R's
    # snapshot, so R exits A on bar 2 with or without the tracker.
    matrices = _matrices(4, entR=_cells(4, (0, B), (1, A)), entT=_cells(4, (0, C)))
    matrices["O"][2, A] = 95.0
    matrices["L"][2, C] = 80.0
    tracker = _strategy("Shadow", "entT", is_tracker=True, exit_stop="90")

    alone = _run([_REAL], matrices, fill_latency_bars=1)
    together = _run([_REAL, tracker], matrices, fill_latency_bars=1)

    assert [t[:3] for t in _trades(alone, 0)] == [(2, 2, A)]
    assert [t[:3] for t in _trades(together, 1)] == [(1, 2, C)]
    _assert_real_unchanged(alone, together, 0)
    _assert_auto_matches_off(together, [_REAL, tracker], matrices, fill_latency_bars=1)


def test_tracker_close_still_refreshes_other_trackers_snapshots() -> None:
    # A tracker with the Real configuration exits its re-entered A on bar 1 next to
    # another tracker's stop, as the Real configuration does alone.
    matrices = _reentry_matrices()
    idle = _strategy("Idle", "never")
    mirror = _strategy(
        "Mirror", "entR", is_tracker=True, exit_stop="90",
        exit_rule="StrategyM2M > 1", exit_time="next_close", entry_time="this_close",
    )
    tracker = _strategy("Shadow", "entT", is_tracker=True, exit_stop="90")
    strategies = [idle, mirror, tracker]

    state = _run(strategies, matrices, **_NO_REENTRY_BLOCK)

    assert _trades(state, 1) == [(0, 1, A, 90.0, "stop"), (1, 1, A, 95.0, "market")]
    assert _trades(state, 2) == [(0, 1, C, 90.0, "stop")]
    _assert_auto_matches_off(state, strategies, matrices, **_NO_REENTRY_BLOCK)
