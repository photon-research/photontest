"""Tracker isolation for run-wide strategy flags (E.4).

A tracker must not reach a real strategy through a run-wide switch: the fill-price
fast path (a strategy Slippage formula or PriceRound), the RealTest QtyRound
rounding, or the summation order of the account long/short values. Each case compares the real strategy alone with the same run plus a
tracker; where the compiled core supports the run it must take the core path and
match the loop. Trackers keep the run-wide flags.
"""

from __future__ import annotations

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _matrices(prices, days: int, **extra):
    px = np.tile(np.asarray(prices, dtype=np.float64), (days, 1))
    matrices = {key: px.copy() for key in ("O", "H", "L", "C")}
    matrices["is_in_universe"] = np.ones(px.shape, dtype=bool)
    matrices["go"] = np.ones(px.shape, dtype=bool)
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
        max_positions=10,
        qty_type="shares",
        quantity=1.0,
        is_tracker=is_tracker,
    )
    values.update(overrides)
    return AdvancedStrategy(**values)


def _run(
    strategies, matrices, *, selector_mode: str = "sequential", compile_options=None, **options
):
    portfolio = compile_portfolio(
        strategies,
        matrices,
        options={"use_prev_bar_for_entries": False, **(compile_options or {})},
        initial_capital=100_000.0,
        symbols=[f"S{i}" for i in range(matrices["C"].shape[1])],
    )
    return run_simulation(
        portfolio,
        selector_mode=selector_mode,
        options={"fee_bps": 0.0, "slippage_bps": 0.0, "bar_core": "off", **options},
    )


def _assert_same_row(first, first_row: int, second, second_row: int) -> None:
    assert first.trades[first_row] == second.trades[second_row]
    np.testing.assert_array_equal(first.shares[first_row], second.shares[second_row])
    np.testing.assert_array_equal(first.active[first_row], second.active[second_row])


def _assert_real_unchanged(alone, together, row: int) -> None:
    """The real strategy (row 0 alone) and the account equity match the tracker run."""
    _assert_same_row(alone, 0, together, row)
    np.testing.assert_array_equal(alone.equity_curves[:, 0], together.equity_curves[:, 0])


def _assert_core_matches_loop(loop, strategies, matrices, **kwargs) -> None:
    core = _run(strategies, matrices, bar_core="auto", **kwargs)
    assert core.core_path == "core"
    for row in range(len(strategies)):
        _assert_same_row(loop, row, core, row)
    np.testing.assert_array_equal(loop.equity_curves, core.equity_curves)


# --- (a) fill-price fast path ---------------------------------------------------

# With slippage and fee both set, the fast path adds them (one 20 bps cost) and the
# full path compounds them (10 bps, then 10 bps on the slipped price).
_COSTS = {"slippage_bps": 10.0, "fee_bps": 10.0}
_ADDED = 100.0 * (1.0 + 20.0 / 1e4)
_COMPOUNDED = 100.0 * (1.0 + 10.0 / 1e4) * (1.0 + 10.0 / 1e4)


@pytest.mark.parametrize(
    "tracker_cost", [{"slippage": "5"}, {"price_round": 0.01}], ids=["slippage", "price_round"]
)
def test_tracker_cost_formula_keeps_real_fill_prices(tracker_cost) -> None:
    matrices = _matrices([100.0, 100.0], 6)
    real = _strategy("Real", "go", exit_rule="BarsHeld >= 2", quantity=10.0)
    tracker = _strategy(
        "Shadow", "go", is_tracker=True, exit_rule="BarsHeld >= 2", quantity=10.0,
        **tracker_cost,
    )

    alone = _run([real], matrices, **_COSTS)
    together = _run([tracker, real], matrices, **_COSTS)

    assert alone.trades[0][0]["entry_price"] == _ADDED
    _assert_real_unchanged(alone, together, 1)
    _assert_core_matches_loop(together, [tracker, real], matrices, **_COSTS)


def test_plain_tracker_keeps_full_cost_path_next_to_a_slippage_tracker() -> None:
    matrices = _matrices([100.0, 100.0], 6)
    real = _strategy("Real", "go", exit_rule="BarsHeld >= 2", quantity=10.0)
    plain = _strategy("Plain", "go", is_tracker=True, exit_rule="BarsHeld >= 2", quantity=10.0)
    costed = _strategy(
        "Costed", "never", is_tracker=True, exit_rule="BarsHeld >= 2", slippage="5"
    )
    strategies = [plain, costed, real]

    state = _run(strategies, matrices, **_COSTS)

    assert state.trades[2][0]["entry_price"] == _ADDED
    assert state.trades[0][0]["entry_price"] == _COMPOUNDED
    _assert_core_matches_loop(state, strategies, matrices, **_COSTS)


# --- (b) QtyRound flag ---------------------------------------------------------


def test_tracker_qty_round_keeps_real_post_allocation_rounding() -> None:
    # round(2.2 / 0.7) * 0.7 = 2.0999999999999996; flooring that again by 0.7 gives
    # 1.4. Without a QtyRound strategy the RealTest allocator does not re-floor.
    matrices = _matrices([1.0, 1.0], 4)
    matrices["go"][1:] = False
    real = _strategy("Real", "go", quantity=2.2)
    tracker = _strategy("Shadow", "never", is_tracker=True, qty_round=1.0)
    options = {"qty_round_step": 0.7, "qty_round_mode": "round"}

    alone = _run([real], matrices, selector_mode="realtest", **options)
    together = _run([tracker, real], matrices, selector_mode="realtest", **options)

    assert alone.shares[0, 0] == pytest.approx(3 * 0.7, abs=1e-14, rel=0)
    _assert_real_unchanged(alone, together, 1)
    _assert_core_matches_loop(together, [tracker, real], matrices, selector_mode="realtest", **options)


def test_tracker_qty_round_keeps_real_reduce_rounding_in_allocator() -> None:
    # Reduce trims S0 to the 50,000 cap. Rounded in the allocator (7140 shares) it
    # leaves $20 of headroom, so S1 also enters on bar 0. The compiled core refuses
    # Reduce, so this runs on the loop only.
    matrices = _matrices([7.0, 1.0], 6)
    real = _strategy(
        "Real", "go", setup_score="O", max_positions=5, quantity=100_000.0, reduce=True
    )
    tracker = _strategy("Shadow", "never", is_tracker=True, qty_round=1.0)
    options = {
        "max_long_net_exposure": 50_000.0,
        "qty_round_step": 10.0,
        "liquidate_on_end": True,
    }

    alone = _run([real], matrices, selector_mode="realtest", **options)
    together = _run([tracker, real], matrices, selector_mode="realtest", **options)

    assert [(t["symbol_idx"], t["entry_date"]) for t in alone.trades[0]] == [(0, 0), (1, 0)]
    _assert_real_unchanged(alone, together, 1)


def test_plain_tracker_keeps_post_allocation_rounding_next_to_a_qty_round_tracker() -> None:
    matrices = _matrices([1.0, 1.0], 4)
    matrices["go"][1:] = False
    real = _strategy("Real", "go", quantity=2.2)
    plain = _strategy("Plain", "go", is_tracker=True, quantity=2.2)
    rounded = _strategy("Rounded", "never", is_tracker=True, qty_round=1.0)
    strategies = [plain, rounded, real]
    options = {"qty_round_step": 0.7, "qty_round_mode": "round"}

    state = _run(strategies, matrices, selector_mode="realtest", **options)

    assert state.shares[2, 0] == pytest.approx(3 * 0.7, abs=1e-14, rel=0)
    assert state.shares[0, 0] == pytest.approx(3 * 0.7, abs=1e-14, rel=0)
    _assert_core_matches_loop(state, strategies, matrices, selector_mode="realtest", **options)


def test_capped_group_tracker_keeps_reduce_rounding() -> None:
    # An explicit StatsGroup caps the tracker at $100: Reduce trims its S0 order to
    # 100 / 7 shares. With its own QtyRound the allocator leaves that unrounded and
    # the post-allocation pass floors it to 14; the run-wide step 10 would give 10.
    # The compiled core refuses Reduce, so this runs on the loop only.
    matrices = _matrices([7.0, 1.0], 4)
    matrices["go"][1:] = False
    real = _strategy("Real", "go", quantity=10.0)
    tracker = _strategy("Shadow", "go", is_tracker=True, qty_round=1.0, quantity=33.3, reduce=True)
    group = {"stats_groups": [{"name": "capped", "strategies": ["Shadow"], "max_invested": 100.0}]}

    alone = _run([real], matrices, selector_mode="realtest", qty_round_step=10.0)
    together = _run(
        [tracker, real], matrices, selector_mode="realtest", compile_options=group,
        qty_round_step=10.0,
    )

    assert together.shares[0, 0] == 14.0
    _assert_real_unchanged(alone, together, 1)


# --- (c) long/short position-value sums -------------------------------------------

# Real long values 0.1, 0.2 and 0.3 on five symbols: summed alone they give
# 0.6000000000000001; with a zero tracker row in front NumPy's pairwise grouping
# gives 0.6. Equity is 100,000, so LongExp sits on either side of 6e-06.
_EXPOSURE_PRICES = [0.1, 0.2, 0.3, 0.7, 5.0]


def _exposure_matrices(days: int):
    entry = np.zeros((days, 5), dtype=bool)
    entry[0, :3] = True
    return _matrices(_EXPOSURE_PRICES, days, real_entry=entry)


def test_idle_tracker_keeps_real_long_exposure_exit_decision() -> None:
    matrices = _exposure_matrices(4)
    real = _strategy("Real", "real_entry", exit_rule="LongExp > 6e-06")
    tracker = _strategy("Shadow", "never", is_tracker=True)

    alone = _run([real], matrices)
    together = _run([tracker, real], matrices)

    assert len(alone.trades[0]) == 3
    _assert_real_unchanged(alone, together, 1)
    _assert_core_matches_loop(together, [tracker, real], matrices)


def test_idle_tracker_keeps_real_long_exposure_sizing() -> None:
    # The core runs quantity formulas too and must match the loop.
    matrices = _exposure_matrices(3)
    matrices["real_entry"][1, 4] = True
    real = _strategy("Real", "real_entry", quantity_expr="1 + LongExp * 1e6")
    tracker = _strategy("Shadow", "never", is_tracker=True)

    alone = _run([real], matrices)
    together = _run([tracker, real], matrices)

    assert alone.shares[0, 4] == 7.000000000000001
    _assert_real_unchanged(alone, together, 1)
    _assert_core_matches_loop(alone, [real], matrices)
    _assert_core_matches_loop(together, [tracker, real], matrices)
