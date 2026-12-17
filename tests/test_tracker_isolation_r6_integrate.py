"""Tracker isolation (E.4) for the second batch of features the compiled core runs.

The core now runs fill price tick rounding, leverage (buying-power sizing), fill latency,
the entry volume cap and pyramiding, futures roll cost, StatsGroup caps,
funding and financing/balance interest, and separate cash dividends and stock splits.
Each case compares the real strategies alone with the same run plus a tracker, on the
loop (bar_core='off') and on the core (bar_core='auto', which must run the core), and
the core with the loop for every row of the tracker run.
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
        quantity=10.0,
        is_tracker=is_tracker,
    )
    values.update(overrides)
    return AdvancedStrategy(**values)


def _prices(days: int, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, 0.013, size=(days, n))
    return np.round(100.0 * np.exp(np.cumsum(steps, axis=0)), 4)


def _matrices(days: int, n: int, *, seed: int = 0, **extra):
    close = _prices(days, n, seed)
    opens = np.round(close * 0.997 + 0.013, 4)
    matrices = {
        "O": opens,
        "H": np.maximum(opens, close) * 1.01,
        "L": np.minimum(opens, close) * 0.99,
        "C": close,
        "V": np.full((days, n), 1_000_000.0),
        "is_in_universe": np.ones((days, n), dtype=bool),
    }
    matrices.update(extra)
    return matrices


def _cells(days: int, n: int, *cells):
    out = np.zeros((days, n), dtype=bool)
    for bar, symbol in cells:
        out[bar, symbol] = True
    return out


def _run(strategies, matrices, *, bar_core: str, selector_mode: str = "realtest",
         capital: float = 100_000.0, **options):
    portfolio = compile_portfolio(
        strategies,
        {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in matrices.items()},
        options={"use_prev_bar_for_entries": False},
        initial_capital=capital,
        symbols=[f"S{i}" for i in range(matrices["C"].shape[1])],
    )
    import pandas as pd
    portfolio.bar_dates = list(pd.date_range("2024-01-01", periods=len(matrices["C"])))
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


_CORES = ["off", "auto"]
_DAYS, _N = 12, 3


def _pair(**real_overrides):
    """A tracker entering every symbol on bar 0 and a real strategy entering S1 on bar 2
    (the tracker holds positions through the real strategy's whole life)."""
    matrices = _matrices(
        _DAYS, _N,
        entT=_cells(_DAYS, _N, (0, 0), (0, 1), (0, 2)),
        entR=_cells(_DAYS, _N, (2, 1), (5, 1), (6, 2)),
    )
    real_overrides.setdefault("exit_rule", "BarsHeld >= 3")
    strategies = [
        _strategy("T", "entT", is_tracker=True, quantity=400.0, exit_rule="BarsHeld >= 8"),
        _strategy("R", "entR", **real_overrides),
    ]
    return strategies, matrices


# --- fill price tick rounding ---------------------------------------------------------


@pytest.mark.parametrize("bar_core", _CORES)
def test_fill_round_ignores_tracker_price_round(bar_core):
    """Tick rounding snaps the real fills; the tracker's own PriceRound (which exempts
    only the tracker) leaves the real fills alone."""
    strategies, matrices = _pair()
    strategies[0] = _strategy("T", "entT", is_tracker=True, quantity=400.0, price_round="0.05",
                                exit_rule="BarsHeld >= 8")
    alone, _ = _check(strategies, matrices, bar_core, fee_bps=3.0, fill_price_round_step=0.25)
    assert alone.trades[0]


# --- leverage (buying-power sizing) ---------------------------------------------------


@pytest.mark.parametrize("bar_core", _CORES)
def test_leverage_buying_power_excludes_tracker_exposure(bar_core):
    """The tracker's long book would use up the buying power; the real strategy's
    budget is the account equity times the multiple less the real long exposure."""
    strategies, matrices = _pair(qty_type="percent", quantity=1.0, max_positions=3)
    strategies[0] = _strategy("T", "entT", is_tracker=True, quantity=900.0,
                                exit_rule="BarsHeld >= 8")
    alone, _ = _check(strategies, matrices, bar_core, enable_leverage=True, max_leverage=1.5)
    assert alone.trades[0]


# --- fill latency -----------------------------------------------------------------------


@pytest.mark.parametrize("bar_core", _CORES)
@pytest.mark.parametrize("working_orders_mode", ["creation_time"])
def test_fill_latency_with_tracker_exits(bar_core, working_orders_mode):
    """Latent market entries and dormant resting orders of the real strategy fill as
    without the tracker, whose own exits make re-entry passes due."""
    matrices = _matrices(
        _DAYS, _N,
        entT=_cells(_DAYS, _N, (0, 0), (0, 1), (3, 0), (4, 1)),
        entR=_cells(_DAYS, _N, (1, 1), (2, 2), (4, 0), (7, 1)),
    )
    strategies = [
        _strategy("T", "entT", is_tracker=True, quantity=50.0, exit_rule="BarsHeld >= 2"),
        _strategy("R", "entR", exit_rule="BarsHeld >= 3"),
        _strategy("RL", "entR", entry_limit="O * 0.995", exit_rule="BarsHeld >= 2"),
    ]
    alone, _ = _check(strategies, matrices, bar_core, fill_latency_bars=1,
                      working_orders_mode=working_orders_mode)
    assert alone.trades[0]


# --- entry volume cap and pyramiding ---------------------------------------------------


@pytest.mark.parametrize("bar_core", _CORES)
def test_volume_cap_is_not_consumed_by_tracker_fills(bar_core):
    strategies, matrices = _pair(quantity=300.0)
    matrices["V"] = np.full((_DAYS, _N), 200_000.0)
    alone, _ = _check(strategies, matrices, bar_core, max_volume_participation=0.001)
    assert alone.trades[0][0]["shares"] == pytest.approx(200.0)


@pytest.mark.parametrize("bar_core", _CORES)
def test_pyramid_adds_read_real_exposure_only(bar_core):
    """Pyramid adds check the account exposure caps against the real rows only."""
    n = 6
    rng = np.random.default_rng(7)
    matrices = _matrices(
        _DAYS, n, seed=3,
        entT=rng.random((_DAYS, n)) < 0.5,
        entR=_cells(_DAYS, n, *[(b, j) for b in (1, 3, 4, 5, 7) for j in range(n)]),
    )
    strategies = [
        _strategy("T", "entT", is_tracker=True, quantity=333.3, max_positions=n,
                  allow_pyramid=True, max_pyramid=2),
        _strategy("R", "entR", quantity=37.7, max_positions=n, allow_pyramid=True, max_pyramid=3),
    ]
    alone, _ = _check(strategies, matrices, bar_core, max_long_invested=60_000.0,
                      pyramid_trailing_stop_pct=4.0)
    assert any(len(t) for t in alone.trades)


@pytest.mark.parametrize("bar_core", _CORES)
def test_pyramid_long_value_sums_real_rows_as_without_trackers(bar_core):
    """The add's long value sums the real rows compacted, as the loop does: a tracker row
    between two real rows must not regroup the pairwise sum. The dollar cap is the exact
    value the tracker-free sum reaches with the add (a zero-filled tracker row sums one
    ulp higher here and would refuse the add)."""
    days, n, q1, q2 = 6, 12, 37.7, 21.3
    matrices = _matrices(
        days, n, seed=0,
        entT=_cells(days, n, *[(0, j) for j in range(n)]),
        entA=_cells(days, n, *[(1, j) for j in range(6)], (3, 0)),
        entB=_cells(days, n, *[(1, j) for j in range(6, n)]),
    )
    close = matrices["C"][3]
    left = np.arange(n) < 6
    values = np.vstack([np.where(left, q1 * close, 0.0), np.where(left, 0.0, q2 * close)])
    cap = float(np.nansum(values)) + q1 * close[0]
    strategies = [
        _strategy("A", "entA", quantity=q1, max_positions=n, allow_pyramid=True, max_pyramid=1),
        _strategy("T", "entT", is_tracker=True, quantity=5.0, max_positions=n),
        _strategy("B", "entB", quantity=q2, max_positions=n),
    ]
    alone, _ = _check(strategies, matrices, bar_core, max_long_invested=cap)
    assert alone.shares[0, 0] == pytest.approx(2 * q1)  # the add fits exactly
    assert alone.shares[1, 6:].tolist() == [q2] * 6


# --- carry flows: roll cost, funding, financing and balance interest --------------------


@pytest.mark.parametrize("bar_core", _CORES)
def test_roll_cost_of_tracker_goes_to_its_carry(bar_core):
    strategies, matrices = _pair()
    roll = np.zeros((_DAYS, _N))
    roll[[3, 6, 9], :] = [[1.5, -0.7, 2.25], [0.4, 0.9, -1.1], [2.0, 2.0, 2.0]]
    matrices["futures_roll_cost"] = roll
    matrices["roll_cost_source"] = "test_r6"
    alone, _ = _check(strategies, matrices, bar_core, roll_cost_policy="apply",
                      attribute_roll_per_trade=True)
    assert alone.trades[0]


@pytest.mark.parametrize("bar_core", _CORES)
def test_funding_of_tracker_goes_to_its_carry(bar_core):
    strategies, matrices = _pair()
    matrices["funding_rate"] = np.full((_DAYS, _N), 0.0007)
    _check(strategies, matrices, bar_core, accrue_funding=True, attribute_funding_per_trade=True)


@pytest.mark.parametrize("bar_core", _CORES)
@pytest.mark.parametrize("model", ["financing", "balances"])
def test_interest_skips_tracker_positions(bar_core, model):
    strategies, matrices = _pair(qty_type="percent", quantity=0.6)
    strategies.append(_strategy("RS", "entR", side="short", quantity=20.0))
    options = (
        dict(accrue_financing_interest=True, long_financing_rate_annual=0.08,
             short_borrow_rate_annual=0.05)
        if model == "financing" else
        dict(account_interest_model="balances_v1", cash_interest_rate_annual=0.03,
             margin_interest_rate_annual=0.08, short_borrow_interest_rate_annual=0.05,
             short_proceeds_interest_rate_annual=0.02)
    )
    _check(strategies, matrices, bar_core, **options)


# --- separate cash dividends and stock splits -----------------------------------------


@pytest.mark.parametrize("bar_core", _CORES)
def test_dividends_of_tracker_go_to_its_carry(bar_core):
    strategies, matrices = _pair(qty_type="percent", quantity=0.5)
    div = np.zeros((_DAYS, _N))
    div[[4, 8], :] = 1.25
    matrices["dividend"] = div
    _check(strategies, matrices, bar_core, corporate_action_policy="separate_actions")


@pytest.mark.parametrize("bar_core", _CORES)
def test_splits_with_tracker_positions(bar_core):
    strategies, matrices = _pair(qty_type="percent", quantity=0.5)
    split = np.ones((_DAYS, _N))
    split[4, 1] = 2.0
    split[7, 0] = 0.5
    for key in ("O", "H", "L", "C"):
        matrices[key][4:, 1] = matrices[key][4:, 1] / 2.0
        matrices[key][7:, 0] = matrices[key][7:, 0] * 2.0
    matrices["split_ratio"] = split
    _check(strategies, matrices, bar_core, corporate_action_policy="separate_actions")


# --- StatsGroup caps --------------------------------------------------------------------


@pytest.mark.parametrize("bar_core", _CORES)
def test_stats_group_caps_ignore_tracker_outside_group(bar_core):
    strategies, matrices = _pair()
    strategies.append(_strategy("R2", "entT", quantity=5.0))
    _check(
        strategies, matrices, bar_core, rt_group_caps=True,
        stats_groups=[{"name": "g", "strategies": ["R", "R2"], "max_positions": 3,
                       "max_long_invested": 3_000.0}],
    )
