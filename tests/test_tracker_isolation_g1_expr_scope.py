"""E.4 tracker isolation for the Combined scope and for SetupSkip exposure.

A real strategy's Combined(...) / Extern(@combined, ...) aggregates and the
working-order part of its SetupSkip NetExp/LongExp/ShortExp/GrossExp read the
account: real rows only. A tracker keeps reading every row, as before.
"""

from __future__ import annotations

import warnings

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
        quantity=10.0,
        is_tracker=is_tracker,
    )
    values.update(overrides)
    return AdvancedStrategy(**values)


def _run(strategies, matrices, *, selector_mode: str = "sequential", bar_core: str = "off", **options):
    portfolio = compile_portfolio(
        strategies,
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=100_000.0,
        symbols=[f"S{i}" for i in range(matrices["C"].shape[1])],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_simulation(
            portfolio,
            selector_mode=selector_mode,
            options={"fee_bps": 0.0, "slippage_bps": 0.0, "bar_core": bar_core, **options},
        )


def _assert_real_rows_equal(alone, together, offset: int) -> None:
    """Rows 0.. of ``alone`` are rows offset.. of ``together``; account equity too."""
    for row in range(alone.active.shape[0]):
        assert together.trades[row + offset] == alone.trades[row]
        np.testing.assert_array_equal(together.shares[row + offset], alone.shares[row])
        np.testing.assert_array_equal(together.active[row + offset], alone.active[row])
    np.testing.assert_array_equal(together.equity_curves[:, 0], alone.equity_curves[:, 0])


def _assert_same_result(core, loop) -> None:
    assert len(core.trades) == len(loop.trades)
    for row in range(len(loop.trades)):
        assert core.trades[row] == loop.trades[row]
    np.testing.assert_array_equal(core.shares, loop.shares)
    np.testing.assert_array_equal(core.active, loop.active)
    np.testing.assert_array_equal(core.equity_curves, loop.equity_curves)


def _check_isolation(real_factories, tracker_factory, matrices, *, core: bool, **run_kwargs):
    """The real rows match the run without the tracker; with ``core``, on both paths
    (the compiled core runs both and equals the loop). Returns the loop's (alone, together)."""
    results = {}
    for bar_core in ("off", "auto") if core else ("off",):
        alone = _run([f() for f in real_factories], matrices, bar_core=bar_core, **run_kwargs)
        together = _run(
            [tracker_factory()] + [f() for f in real_factories],
            matrices,
            bar_core=bar_core,
            **run_kwargs,
        )
        if bar_core == "auto":
            assert (alone.core_path, together.core_path) == ("core", "core")
        _assert_real_rows_equal(alone, together, offset=1)
        results[bar_core] = (alone, together)
    if core:
        for loop, auto in zip(results["off"], results["auto"]):
            _assert_same_result(auto, loop)
    return results["off"]


# -- Combined scope ------------------------------------------------------------


def _short_tracker_long_real_matrices():
    short_entry = np.zeros((3, 1), dtype=bool)
    short_entry[0, 0] = True
    long_entry = np.zeros((3, 1), dtype=bool)
    long_entry[1:, 0] = True
    return _matrices(3, 1, short_entry=short_entry, long_entry=long_entry)


@pytest.mark.parametrize("selector_mode", ["sequential", "realtest"])
@pytest.mark.parametrize(
    "setup_skip",
    [
        "Combined(PositionSum(side < 0, symbol)) > 0",
        "Combined(PositionSum(Side * FillFraction)) < 0",
    ],
)
def test_real_combined_setupskip_ignores_tracker_positions(selector_mode: str, setup_skip: str) -> None:
    # A short tracker holds S0; a real long's Combined SetupSkip must not see it.
    alone, _ = _check_isolation(
        [lambda: _strategy("Long", "long_entry", setup_skip=setup_skip)],
        lambda: _strategy("Short", "short_entry", side="short", is_tracker=True),
        _short_tracker_long_real_matrices(),
        core=True,
        selector_mode=selector_mode,
        allow_opposite_same_sym=True,
    )
    assert bool(alone.active[0, 0]) is True


@pytest.mark.parametrize("short_is_tracker", [False, True])
@pytest.mark.parametrize("selector_mode", ["sequential", "realtest"])
@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_tracker_combined_setupskip_still_sees_every_row(
    selector_mode: str, bar_core: str, short_is_tracker: bool
) -> None:
    # Tracker side unchanged: a tracker with the same rule still sees a short held
    # by a real strategy or by another tracker.
    state = _run(
        [
            _strategy("Short", "short_entry", side="short", is_tracker=short_is_tracker),
            _strategy(
                "Long",
                "long_entry",
                setup_skip="Combined(PositionSum(side < 0, symbol)) > 0",
                is_tracker=True,
            ),
        ],
        _short_tracker_long_real_matrices(),
        selector_mode=selector_mode,
        bar_core=bar_core,
        allow_opposite_same_sym=True,
    )
    assert bool(state.active[0, 0]) is True
    assert not state.active[1].any()
    assert state.trades[1] == []
    if bar_core == "auto":
        assert state.core_path == "core"


def test_real_combined_ordersum_ignores_tracker_scheduled_orders() -> None:
    # The tracker's short scores first in the same RealTest allocation; the
    # real long's Combined(OrderSum(...)) must not count that scheduled order.
    tracker_entry = np.zeros((3, 2), dtype=bool)
    tracker_entry[1, 0] = True
    real_entry = np.zeros((3, 2), dtype=bool)
    real_entry[1, 1] = True
    alone, _ = _check_isolation(
        [
            lambda: _strategy(
                "Real",
                "real_entry",
                setup_skip="Combined(PositionSum(Side * FillFraction) + OrderSum(Side * FillFraction)) < 0",
            )
        ],
        lambda: _strategy(
            "Shadow", "tracker_entry", side="short", is_tracker=True, setup_score="2"
        ),
        _matrices(3, 2, tracker_entry=tracker_entry, real_entry=real_entry),
        core=True,
        selector_mode="realtest",
    )
    assert bool(alone.active[0, 1]) is True


@pytest.mark.parametrize("selector_mode", ["sequential", "realtest"])
def test_real_extern_combined_shares_ignores_tracker_shares(selector_mode: str) -> None:
    # EntrySkip Extern(@combined, Shares) next to a tracker that holds the
    # symbol: one real strategy (direct value) and two (summed).
    tracker_entry = np.zeros((3, 1), dtype=bool)
    tracker_entry[0, 0] = True
    real_entry = np.zeros((3, 1), dtype=bool)
    real_entry[1:, 0] = True
    matrices = _matrices(3, 1, tracker_entry=tracker_entry, real_entry=real_entry)

    def tracker():
        return _strategy("Shadow", "tracker_entry", is_tracker=True)

    alone, _ = _check_isolation(
        [lambda: _strategy("Real", "real_entry", entry_skip="Extern(@combined, Shares) > 0")],
        tracker,
        matrices,
        core=True,
        selector_mode=selector_mode,
    )
    assert bool(alone.active[0, 0]) is True
    alone, _ = _check_isolation(
        [
            lambda: _strategy("Real", "real_entry", entry_skip="Extern(@combined, Shares) > 5"),
            lambda: _strategy(
                "Real2", "real_entry", entry_skip="Extern(@combined, Shares) > 5", setup_score="0.5"
            ),
        ],
        tracker,
        matrices,
        core=True,
        selector_mode=selector_mode,
    )
    assert alone.active[:, 0].any()


@pytest.mark.parametrize(
    "quantity_expr", ["Combined(PositionSum(1)) + 1", "Extern(@Combined, PosCount) + 1"]
)
def test_real_combined_scope_sizing_ignores_tracker_positions(quantity_expr: str) -> None:
    # Runtime quantity formulas also run in the core (scoped PosCount, combined PositionSum).
    tracker_entry = np.zeros((3, 2), dtype=bool)
    tracker_entry[0, 0] = True
    real_entry = np.zeros((3, 2), dtype=bool)
    real_entry[1, 1] = True
    alone, together = _check_isolation(
        [lambda: _strategy("Real", "real_entry", quantity_expr=quantity_expr)],
        lambda: _strategy("Shadow", "tracker_entry", is_tracker=True),
        _matrices(3, 2, tracker_entry=tracker_entry, real_entry=real_entry),
        core=True,
    )
    np.testing.assert_array_equal(alone.shares[0], [0.0, 1.0])
    assert bool(together.active[0, 0]) is True


def test_real_combined_entry_gate_ignores_tracker_shares() -> None:
    # Runtime entry setups also run in the core (the flat Shares == 0 gate).
    tracker_entry = np.zeros((3, 1), dtype=bool)
    tracker_entry[0, 0] = True
    real_entry = np.zeros((3, 1), dtype=bool)
    real_entry[1, 0] = True
    alone, _ = _check_isolation(
        [lambda: _strategy("Real", "real_entry and Extern(@Combined, Shares == 0)")],
        lambda: _strategy("Shadow", "tracker_entry", is_tracker=True),
        _matrices(3, 1, tracker_entry=tracker_entry, real_entry=real_entry),
        core=True,
    )
    assert bool(alone.active[0, 0]) is True


@pytest.mark.parametrize(
    ("entry_setup", "entry_skip"),
    [
        ("real_entry and Extern(@Combined, PosCount) == 0", None),
        ("real_entry and Extern(@Combined, LongExp - ShortExp) < 0.001", None),
        ("real_entry", "Extern(@Combined, GrossExp) > 0.001"),
        ("real_entry", "Extern(@Combined, S.Positions + S.Pending) > 0"),
    ],
    ids=["setup_poscount", "setup_exposure", "skip_grossexp", "skip_counts"],
)
def test_real_combined_scoped_values_ignore_tracker_rows(entry_setup: str, entry_skip) -> None:
    # Scoped member values inside Extern(@combined, E) (counts, exposures) in runtime
    # entry setups and EntrySkip read the real rows, on both paths.
    tracker_entry = np.zeros((3, 2), dtype=bool)
    tracker_entry[0, 0] = True
    real_entry = np.zeros((3, 2), dtype=bool)
    real_entry[1, :] = True
    alone, _ = _check_isolation(
        [lambda: _strategy("Real", entry_setup, max_positions=1, entry_skip=entry_skip)],
        lambda: _strategy("Shadow", "tracker_entry", is_tracker=True),
        _matrices(3, 2, tracker_entry=tracker_entry, real_entry=real_entry),
        core=True,
    )
    assert alone.active[0].any()


# -- SetupSkip working-order exposure ----------------------------------------------


def _working_order_matrices():
    # The tracker's short limit at 150 rests above the price and never fills.
    tracker_entry = np.zeros((4, 2), dtype=bool)
    tracker_entry[0, 0] = True
    real_entry = np.zeros((4, 2), dtype=bool)
    real_entry[1:, 1] = True
    return _matrices(
        4, 2, tracker_entry=tracker_entry, real_entry=real_entry,
        far_limit=np.full((4, 2), 150.0),
    )


@pytest.mark.parametrize("selector_mode", ["sequential", "turns"])
@pytest.mark.parametrize(
    ("setup_skip", "core"),
    [
        ("NetExp < -0.01", False),
        ("ShortExp < -0.01", False),
        ("GrossExp > 0.01", False),
        # the AST family also runs in the core (per-bar snapshot and fill re-check)
        ("NetExp + Combined(PositionSum(0)) < -0.01", True),
    ],
)
def test_real_setupskip_exposure_ignores_tracker_working_orders(
    selector_mode: str, setup_skip: str, core: bool
) -> None:
    alone, together = _check_isolation(
        [lambda: _strategy("Real", "real_entry", setup_skip=setup_skip, quantity=100.0)],
        lambda: _strategy(
            "Shadow", "tracker_entry", side="short", is_tracker=True,
            entry_limit="far_limit", quantity=100.0,
        ),
        _working_order_matrices(),
        core=core,
        selector_mode=selector_mode,
        entry_order_days=5,
    )
    assert bool(together.pend_entry[0, 0]) is True
    assert bool(alone.active[0, 1]) is True


@pytest.mark.parametrize(
    ("setup_skip", "bar_core"),
    [("NetExp < -0.01", "off"), ("NetExp + Combined(PositionSum(0)) < -0.01", "auto")],
)
def test_tracker_setupskip_exposure_still_counts_every_working_order(
    setup_skip: str, bar_core: str
) -> None:
    # Tracker side unchanged: another tracker's working short still blocks it.
    state = _run(
        [
            _strategy(
                "Shadow", "tracker_entry", side="short", is_tracker=True,
                entry_limit="far_limit", quantity=100.0,
            ),
            _strategy(
                "Watcher", "real_entry", setup_skip=setup_skip, is_tracker=True, quantity=100.0,
            ),
        ],
        _working_order_matrices(),
        bar_core=bar_core,
        entry_order_days=5,
    )
    assert bool(state.pend_entry[0, 0]) is True
    assert not state.active[1].any()
    if bar_core == "auto":
        assert state.core_path == "core"
