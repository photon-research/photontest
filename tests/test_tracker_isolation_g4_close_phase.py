"""Tracker isolation at the RealTest close phase (E.4).

A ThisClose strategy under the realtest selector defers its fills to the close phase,
which then updates the trailing watermarks (high/low/close_high/close_low since entry)
of active positions. A ThisClose tracker must not make that update reach real rows
that the same run without the tracker would leave alone, such as a real position
re-entered earlier in the bar, whose watermarks stay at the fill price until the next
bar.
"""

from __future__ import annotations

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _matrices(**extra):
    # Two symbols, four bars, flat at 100. S0's bar 1 dips to 80 (a 90 stop hits)
    # and spikes to 110; bar 2 closes at 104, below 97% of 110 but not of 100.
    px = np.full((4, 2), 100.0, dtype=np.float64)
    matrices = {key: px.copy() for key in ("O", "H", "L", "C")}
    matrices["is_in_universe"] = np.ones((4, 2), dtype=bool)
    matrices["L"][1, 0] = 80.0
    matrices["H"][1, 0] = 110.0
    matrices["H"][2, 0] = 104.0
    matrices["C"][2, 0] = 104.0
    matrices.update(extra)
    return matrices


def _cells(*cells):
    mask = np.zeros((4, 2), dtype=bool)
    for bar, symbol in cells:
        mask[bar, symbol] = True
    return mask


def _strategy(name: str, entry_setup: str, **overrides):
    values = dict(
        name=name,
        side="long",
        entry_setup=entry_setup,
        setup_score="1",
        exit_rule="False",
        max_positions=3,
        qty_type="shares",
        quantity=1.0,
    )
    values.update(overrides)
    return AdvancedStrategy(**values)


def _real():
    # Holds S0 from bar 0 and stops out on bar 1 (no same-bar re-entry at the open).
    return _strategy(
        "Real",
        "real_entry",
        exit_stop="90",
        exit_rule="C < high_since_entry * 0.97",
    )


def _tracker():
    return _strategy("Shadow", "tracker_entry", entry_time="this_close", is_tracker=True)


def _run(strategies, matrices, *, bar_core: str, **options):
    portfolio = compile_portfolio(
        strategies,
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=100_000.0,
        symbols=["S0", "S1"],
    )
    return run_simulation(
        portfolio,
        selector_mode="realtest",
        options={
            "fee_bps": 0.0,
            "slippage_bps": 0.0,
            "block_same_bar_reentry": False,
            "working_orders_mode": "creation_time",
            "bar_core": bar_core,
            **options,
        },
    )


def _assert_real_rows_equal(alone, together, alone_rows, together_rows) -> None:
    for a, b in zip(alone_rows, together_rows):
        assert together.trades[b] == alone.trades[a]
        np.testing.assert_array_equal(together.shares[b], alone.shares[a])
        np.testing.assert_array_equal(together.active[b], alone.active[a])
        for field in (
            "high_since_entry",
            "low_since_entry",
            "close_high_since_entry",
            "close_low_since_entry",
        ):
            np.testing.assert_array_equal(getattr(together, field)[b], getattr(alone, field)[a])
    np.testing.assert_array_equal(together.equity_curves[:, 0], alone.equity_curves[:, 0])


def _assert_core_path(bar_core: str, *states) -> None:
    for state in states:
        if bar_core == "auto":
            assert state.core_path == "core"


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_this_close_tracker_leaves_real_reentry_watermarks_alone(bar_core: str) -> None:
    matrices = _matrices(
        real_entry=_cells((0, 0), (1, 0)),
        tracker_entry=_cells((1, 0)),
    )

    alone = _run([_real()], matrices, bar_core=bar_core)
    together = _run([_tracker(), _real()], matrices, bar_core=bar_core)

    _assert_core_path(bar_core, alone, together)
    # Real stops out on bar 1 and does not re-enter at that bar's open: the open came
    # before the stop that freed the slot (Wave Q1), so the real row stays flat.
    assert [(tr["entry_date"], tr["exit_date"]) for tr in alone.trades[0]] == [(0, 1)]
    assert not bool(alone.active[0, 0])
    _assert_real_rows_equal(alone, together, [0], [1])
    # The tracker's own ThisClose fill starts its watermarks at the entry: bar 1's high
    # before the fill (110) does not count, bar 2's does (TCL-3).
    assert bool(together.active[0, 0]) is True
    assert together.high_since_entry[0, 0] == 104.0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("real_close_bar", [1, 2])
def test_real_this_close_batch_keeps_its_close_phase_update(
    bar_core: str, real_close_bar: int
) -> None:
    # A real ThisClose batch's close-phase update leaves the positions opened on that
    # bar alone (TCL-3): the bar-1 re-entry keeps its fill price as the high whether a
    # batch is queued on bar 1 or later, and a tracker queued on bar 1 changes nothing.
    matrices = _matrices(
        real_entry=_cells((0, 0), (1, 0)),
        tracker_entry=_cells((1, 0)),
        close_entry=_cells((real_close_bar, 1)),
    )
    real_close = _strategy("RealClose", "close_entry", entry_time="this_close")

    alone = _run([_real(), real_close], matrices, bar_core=bar_core)
    together = _run([_tracker(), _real(), real_close], matrices, bar_core=bar_core)

    _assert_core_path(bar_core, alone, together)
    assert [(tr["entry_date"], tr["exit_date"]) for tr in alone.trades[0]] == [(0, 1)]
    _assert_real_rows_equal(alone, together, [0, 1], [1, 2])
    assert together.high_since_entry[0, 0] == 104.0


def test_this_close_tracker_leaves_real_latency_fill_watermarks_alone() -> None:
    # A real market entry signalled on bar 0 fills at bar 1's open, before the
    # allocation and the bar's watermark update, so bar 1's high of 110
    # counts and the exit rule sells on bar 2; a tracker ThisClose queued on bar 1
    # must not move any of it.
    matrices = _matrices(
        real_entry=_cells((0, 0)),
        tracker_entry=_cells((1, 0)),
    )
    real = _strategy("Real", "real_entry", exit_rule="C < high_since_entry * 0.97")

    alone = _run([real], matrices, bar_core="off", fill_latency_bars=1)
    together = _run([_tracker(), real], matrices, bar_core="off", fill_latency_bars=1)

    assert [(t["entry_date"], t["exit_date"]) for t in alone.trades[0]] == [(1, 2)]
    assert bool(alone.active[0, 0]) is False
    _assert_real_rows_equal(alone, together, [0], [1])
