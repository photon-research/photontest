"""Tracker isolation (E.4) for the features the compiled core newly runs.

The core now runs legacy MaxSameCat, exposure groups, FlatExpr and scoped SetupSkips,
the stripped SetupSkip NetExp guards, AST-family exit rules, partial exits and ThisClose
batches. Each case compares the real strategies alone with the same run plus a
tracker, on the loop (bar_core='off') and on the core (bar_core='auto', which must run
the core), and the core with the loop for every row of the tracker run.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation

_WATERMARKS = ("high_since_entry", "low_since_entry", "close_high_since_entry",
               "close_low_since_entry")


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


def _matrices(days: int, n: int, **extra):
    px = np.full((days, n), 100.0)
    matrices = {key: px.copy() for key in ("O", "H", "L", "C")}
    matrices["is_in_universe"] = np.ones(px.shape, dtype=bool)
    matrices.update(extra)
    return matrices


def _cells(days: int, n: int, *cells):
    out = np.zeros((days, n), dtype=bool)
    for bar, symbol in cells:
        out[bar, symbol] = True
    return out


def _run(strategies, matrices, *, bar_core: str, selector_mode: str = "realtest",
         capital: float = 100_000.0, compile_options: dict | None = None, **options):
    portfolio = compile_portfolio(
        strategies,
        matrices,
        options={"use_prev_bar_for_entries": False, **(compile_options or {})},
        initial_capital=capital,
        symbols=[f"S{i}" for i in range(matrices["C"].shape[1])],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_simulation(
            portfolio,
            selector_mode=selector_mode,
            options={"fee_bps": 0.0, "slippage_bps": 0.0, "bar_core": bar_core, **options},
        )


def _assert_rows(first, first_rows, second, second_rows):
    for a, b in zip(first_rows, second_rows):
        assert first.trades[a] == second.trades[b]
        np.testing.assert_array_equal(first.shares[a], second.shares[b])
        np.testing.assert_array_equal(first.active[a], second.active[b])
        for field in _WATERMARKS:
            np.testing.assert_array_equal(getattr(first, field)[a], getattr(second, field)[b])


def _check(strategies, matrices, bar_core: str, **kwargs):
    """Real rows alone == real rows with the trackers; on 'auto' both runs are on the
    core and the tracker run matches the loop row for row. Returns (alone, together)."""
    reals = [s for s in strategies if not s.is_tracker]
    rows = [k for k, s in enumerate(strategies) if not s.is_tracker]
    alone = _run(reals, matrices, bar_core=bar_core, **kwargs)
    together = _run(strategies, matrices, bar_core=bar_core, **kwargs)
    _assert_rows(alone, range(len(reals)), together, rows)
    np.testing.assert_array_equal(alone.equity_curves[:, 0], together.equity_curves[:, 0])
    if bar_core == "auto":
        assert alone.core_path == "core"
        assert together.core_path == "core"
        loop = _run(strategies, matrices, bar_core="off", **kwargs)
        _assert_rows(loop, range(len(strategies)), together, range(len(strategies)))
        np.testing.assert_array_equal(loop.equity_curves, together.equity_curves)
    return alone, together


# --- legacy portfolio MaxSameCat ----------------------------------------------------


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("working_orders_mode", ["creation_time"])
def test_max_same_cat_ignores_tracker_accepts(bar_core, working_orders_mode):
    """The tracker is allocated first and takes category 1 on S0. A real candidate on
    S1 (also category 1) checks the real accepts only, as without the tracker."""
    matrices = _matrices(3, 2, entT=_cells(3, 2, (0, 0)), entR=_cells(3, 2, (0, 1)))
    strategies = [_strategy("T", "entT", is_tracker=True), _strategy("R", "entR")]
    alone, together = _check(
        strategies, matrices, bar_core, working_orders_mode=working_orders_mode,
        max_same_cat=1, symbol_categories=np.array([1, 1], dtype=np.int32),
    )
    assert alone.active[0, 1]
    assert together.active[0, 0]  # the tracker holds S0


# --- exposure groups ------------------------------------------------------------------


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("working_orders_mode", ["creation_time"])
def test_exposure_group_listing_a_tracker_ignores_its_position(bar_core, working_orders_mode):
    matrices = _matrices(3, 2, entT=_cells(3, 2, (0, 0)), entR=_cells(3, 2, (1, 1)))
    strategies = [_strategy("T", "entT", is_tracker=True), _strategy("R", "entR")]
    alone, _ = _check(
        strategies, matrices, bar_core, working_orders_mode=working_orders_mode,
        exposure_groups=[{"strategies": [0, 1], "max_long": 150.0}],
    )
    assert alone.active[0, 1]


# --- SetupSkip: FlatExpr snapshot, scoped @combined, stripped NetExp guards ---------


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("selector_mode", ["sequential", "turns", "global"])
def test_flat_setup_skip_snapshot_ignores_tracker_working_order(bar_core, selector_mode):
    """The Python selectors' FlatExpr SetupSkip snapshot reads the account's working
    orders: a tracker's resting limit order must not add to a real strategy's NetExp."""
    matrices = _matrices(4, 2, entT=_cells(4, 2, (0, 0)), entR=_cells(4, 2, (1, 1)),
                         limT=np.full((4, 2), 50.0))
    tracker = _strategy("T", "entT", is_tracker=True, entry_limit="limT", quantity=10.0)
    real = _strategy("R", "entR", setup_skip="NetExp > 0")
    alone, together = _check(
        [tracker, real], matrices, bar_core, selector_mode=selector_mode,
        working_orders_mode="creation_time", entry_order_days=5,
    )
    assert alone.active[0, 1]
    assert together.active[0].sum() == 0  # the tracker's order rests unfilled


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("selector_mode", ["realtest", "sequential"])
def test_scoped_combined_setup_skip_ignores_tracker_position(bar_core, selector_mode):
    matrices = _matrices(4, 2, entT=_cells(4, 2, (0, 0)), entR=_cells(4, 2, (2, 1)))
    tracker = _strategy("T", "entT", is_tracker=True)
    real = _strategy("R", "entR", setup_skip="Extern(@combined, PositionSum(1)) >= 1")
    alone, together = _check([tracker, real], matrices, bar_core, selector_mode=selector_mode)
    assert alone.active[0, 1]
    assert together.active[0, 0]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_stripped_netexp_guard_ignores_tracker_exposure(bar_core):
    """Under full RealTest compatibility the allocator enforces the stripped guard
    against the account's running NetExp, which leaves the tracker out."""
    matrices = _matrices(4, 2, entT=_cells(4, 2, (0, 0)), entR=_cells(4, 2, (2, 1)),
                         maxlongnetexposure=np.full((4, 2), 0.005))
    tracker = _strategy("T", "entT", is_tracker=True, quantity=10.0)
    real = _strategy("R", "entR", setup_skip="NetExp > maxlongnetexposure")
    # the compiler strips the clause only for runs whose allocator enforces it
    guard_options = {"selector_mode": "realtest", "full_rt_compatibility": True}
    portfolio = compile_portfolio([tracker, real], matrices,
                                  options={"use_prev_bar_for_entries": False, **guard_options},
                                  initial_capital=100_000.0, symbols=["S0", "S1"])
    assert portfolio.strategies[1].setup_skip_allocator_guards == ("maxlongnetexposure",)
    alone, together = _check([tracker, real], matrices, bar_core, full_rt_compatibility=True,
                             compile_options=guard_options)
    assert alone.active[0, 1]
    assert together.active[0, 0]


# --- AST-family exit rules ---------------------------------------------------------


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("selector_mode", ["realtest", "sequential"])
def test_ast_exit_rule_context_ignores_tracker_exposure(bar_core, selector_mode):
    matrices = _matrices(5, 2, entT=_cells(5, 2, (0, 0)), entR=_cells(5, 2, (0, 1)))
    tracker = _strategy("T", "entT", is_tracker=True, quantity=10.0)
    real = _strategy("R", "entR", exit_rule="C[BarsHeld] * 0 + NetExp > 0.005")
    alone, together = _check([tracker, real], matrices, bar_core, selector_mode=selector_mode)
    assert alone.trades[0] == []
    assert alone.active[0, 1]
    assert together.active[0, 0]


# --- partial exits and the tracker-only re-entry pass ------------------------------


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("selector_mode", ["sequential", "turns", "global", "realtest"])
def test_tracker_exit_does_not_retry_real_order_after_partial_exit_on_core(bar_core, selector_mode):
    """A real 50% stop frees cash without marking an exit; under the Python selectors the
    main pass could not fill R2's resting limit (no cash). A tracker's exit makes a
    re-entry pass due, which must not give R2 a second evaluation the run without the
    tracker never makes. (RealTest fills R2 in the main pass; it checks isolation only.)"""
    matrices = _matrices(3, 3, entA=_cells(3, 3, (0, 0)), entB=_cells(3, 3, (0, 1)),
                         entC=_cells(3, 3, (0, 2)), limB=np.full((3, 3), 50.0))
    matrices["L"][1, 1] = 40.0  # R2's resting limit on B is touched on bar 1
    matrices["L"][1, 2] = 80.0  # the tracker's stop on C fires on bar 1
    matrices["L"][1, 0] = 80.0  # R1's 50% partial stop at 90 frees cash
    r1 = _strategy("R1", "entA", quantity=10.0, exit_stop="90", exit_stop_qty="0.5")
    r2 = _strategy("R2", "entB", quantity=10.0, entry_limit="limB")
    tracker = _strategy("T", "entC", is_tracker=True, exit_stop="90")
    alone, together = _check(
        [r1, r2, tracker], matrices, bar_core, selector_mode=selector_mode, capital=1000.0,
        working_orders_mode="creation_time", entry_order_days=5, block_same_bar_reentry=False,
    )
    if selector_mode != "realtest":
        assert alone.shares[1][1] == 0.0  # R2 never fills
    assert len(together.trades[2]) == 1  # the tracker exits on its own stop


# --- ThisClose tracker beside a real strategy --------------------------------------------


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_this_close_tracker_leaves_real_watermarks_alone(bar_core):
    """A tracker-only ThisClose batch at the close moves only tracker watermarks and leaves
    the real rows (stopped out on bar 1) as without it."""
    matrices = _matrices(4, 2, real_entry=_cells(4, 2, (0, 0), (1, 0)),
                         tracker_entry=_cells(4, 2, (1, 0)))
    matrices["L"][1, 0] = 80.0
    matrices["H"][1, 0] = 110.0
    matrices["H"][2, 0] = 104.0
    matrices["C"][2, 0] = 104.0
    real = _strategy("Real", "real_entry", exit_stop="90", exit_rule="C < high_since_entry * 0.97")
    tracker = _strategy("Shadow", "tracker_entry", entry_time="this_close", is_tracker=True)
    alone, together = _check([tracker, real], matrices, bar_core, block_same_bar_reentry=False)
    assert [(t["entry_date"], t["exit_date"]) for t in alone.trades[0]] == [(0, 1)]
    # the tracker's ThisClose fill starts its watermarks at the entry: bar 1's high before the
    # fill (110) does not count, bar 2's does (TCL-3)
    assert together.high_since_entry[0, 0] == 104.0
