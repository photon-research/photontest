"""E.4 tracker isolation upstream of the driver: expression preparation and compile.

A tracker's context expression (Hour/Minute/SessionBar) must not send a real daily
strategy's indicators through the clock evaluator, and a tracker's pyramiding (or
category cap) must not make a real category-capped (or pyramiding) portfolio fail
to compile. Each case compares the real strategy alone with the same run plus a
tracker. Trackers keep their own preparation and validation.
"""

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.run import run_backtest


# -- Tracker context expressions on the legacy daily grid ------------------------


def _late_listing_frame(days: int = 24, late: int = 8, seed: int = 7) -> pd.DataFrame:
    """A on every day, B listed from row ``late``; O=H=L=C random walk."""
    dates = pd.bdate_range("2025-01-06", periods=days)
    rng = np.random.default_rng(seed)
    rows = []
    for symbol in ("A", "B"):
        closes = 100.0 + np.cumsum(rng.normal(0.0, 1.0, days))
        for row, (date, close) in enumerate(zip(dates, closes)):
            if symbol == "B" and row < late:
                continue
            rows.append((date, symbol, close, close + 0.3, close - 0.3, close, 1e6))
    return (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"])
        .sort_index()
    )


def _backtest(strategies, frame, bar_core: str) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest(
            strategies,
            frame,
            initial_capital=100_000.0,
            options={
                "rt_use_available_bars": False,
                "fee_bps": 0.0,
                "slippage_bps": 0.0,
                "liquidate_on_end": True,
                "time_index_guard": "off",
                "bar_core": bar_core,
            },
        )
    rows = result if isinstance(result, list) else [result]
    return {row["strategy_name"]: row for row in rows}


def _assert_same_trades(actual, expected) -> None:
    assert len(actual) == len(expected)
    for observed, reference in zip(actual, expected):
        # A single-strategy result omits the portfolio strategy tag.
        keys = observed.keys() & reference.keys() - {"tracker", "strategy"}
        assert {key: observed[key] for key in keys} == {key: reference[key] for key in keys}


def _account_equity(rows: dict, real: str) -> np.ndarray:
    if "PORTFOLIO" in rows:
        return np.asarray(rows["PORTFOLIO"]["equity_curve"])
    return np.asarray(rows[real]["portfolio_equity_curve"])


def _daily_real(**overrides) -> AdvancedStrategy:
    values = dict(
        name="Real", side="long", entry_setup="C > MA(C, 5)", exit_rule="BarsHeld >= 2",
        qty_type="shares", quantity=10.0, max_positions=3,
    )
    values.update(overrides)
    return AdvancedStrategy(**values)


def _context_tracker(entry_setup: str) -> AdvancedStrategy:
    return AdvancedStrategy(
        name="Shadow", side="long", entry_setup=entry_setup, exit_rule="False",
        qty_type="shares", quantity=1.0, is_tracker=True,
    )


@pytest.mark.parametrize("tracker_first", [True, False])
@pytest.mark.parametrize("tracker_setup", ["Hour < 0", "Minute < 0", "SessionBar < 0"])
def test_tracker_context_expression_keeps_real_daily_indicator_warmup(
    tracker_setup: str, tracker_first: bool
) -> None:
    """The real's MA(C, 5) keeps compute_indicators' strict per-symbol warmup for the
    late-listed symbol; the inert context tracker must not reroute it."""
    frame = _late_listing_frame()
    results = {}
    for bar_core in ("off", "auto"):
        alone = _backtest([_daily_real()], frame, bar_core)
        tracker = _context_tracker(tracker_setup)
        together = _backtest(
            [tracker, _daily_real()] if tracker_first else [_daily_real(), tracker],
            frame,
            bar_core,
        )
        assert alone["Real"]["trades"]
        _assert_same_trades(together["Real"]["trades"], alone["Real"]["trades"])
        np.testing.assert_array_equal(
            _account_equity(together, "Real"), _account_equity(alone, "Real")
        )
        assert together["Shadow"]["trades"] == []
        results[bar_core] = together
    _assert_same_trades(results["auto"]["Real"]["trades"], results["off"]["Real"]["trades"])
    np.testing.assert_array_equal(
        _account_equity(results["auto"], "Real"), _account_equity(results["off"], "Real")
    )


def test_real_with_own_context_expression_is_still_prepared_on_the_clock_path() -> None:
    """A real that itself reads Hour keeps today's clock preparation; adding a context
    tracker changes nothing for it."""
    frame = _late_listing_frame()
    real = _daily_real(entry_setup="C > MA(C, 5) and Hour >= 0")
    alone = _backtest([real], frame, "off")
    together = _backtest([_context_tracker("Minute < 0"), real], frame, "off")
    assert alone["Real"]["trades"]
    _assert_same_trades(together["Real"]["trades"], alone["Real"]["trades"])
    np.testing.assert_array_equal(
        _account_equity(together, "Real"), _account_equity(alone, "Real")
    )
    # Strategy-clock indicators now use the base path's compute_indicators, so the
    # clock-prepared real no longer trades differently from the plain daily real;
    # only the isolation above is checked here.


def test_trading_context_tracker_keeps_its_clock_preparation() -> None:
    """The tracker still reads its own context expression through the clock path: it
    trades as the same strategy does when run alone as an ordinary strategy."""
    frame = _late_listing_frame()
    tracker = _context_tracker("Hour >= 0 and C > MA(C, 5)")
    tracker = replace(tracker, exit_rule="BarsHeld >= 2", max_positions=3)
    together = _backtest([tracker, _daily_real()], frame, "off")
    ordinary = _backtest([replace(tracker, is_tracker=False)], frame, "off")
    assert together["Shadow"]["trades"]
    _assert_same_trades(together["Shadow"]["trades"], ordinary["Shadow"]["trades"])


# -- Category caps and pyramiding across the tracker boundary --------------------


def _category_matrices(days: int = 6, symbols: int = 3, seed: int = 1) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    base = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.02, size=(days, symbols)), axis=0)
    return {
        "O": base.copy(),
        "H": base * 1.01,
        "L": base * 0.99,
        "C": base.copy(),
        "is_in_universe": np.ones((days, symbols), dtype=bool),
        "sig": np.ones((days, symbols), dtype=bool),
        "cat": np.ones((days, symbols), dtype=np.float64),
        "score": np.tile(np.arange(symbols, 0, -1, dtype=np.float64), (days, 1)),
    }


def _category_strategy(name: str, *, is_tracker: bool = False, **overrides) -> AdvancedStrategy:
    values = dict(
        name=name, side="long", entry_setup="sig", setup_score="score",
        exit_rule="BarsHeld >= 2", max_positions=3, qty_type="shares", quantity=10.0,
        is_tracker=is_tracker,
    )
    values.update(overrides)
    return AdvancedStrategy(**values)


def _compile_and_run(strategies, matrices, *, selector_mode: str, bar_core: str):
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
            options={"fee_bps": 0.0, "slippage_bps": 0.0, "bar_core": bar_core},
        )


_CATEGORY_CAP = dict(category="cat", max_same_cat=1)
_PYRAMID = dict(allow_pyramid=True, max_pyramid=1)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("selector_mode", ["sequential", "realtest"])
@pytest.mark.parametrize(
    "real_settings,tracker_settings",
    [(_CATEGORY_CAP, _PYRAMID), (_PYRAMID, _CATEGORY_CAP)],
    ids=["real-category+tracker-pyramid", "real-pyramid+tracker-category"],
)
def test_tracker_pyramiding_and_real_category_caps_compile_separately(
    real_settings, tracker_settings, selector_mode: str, bar_core: str
) -> None:
    matrices = _category_matrices()
    alone = _compile_and_run(
        [_category_strategy("Real", **real_settings)], matrices,
        selector_mode=selector_mode, bar_core=bar_core,
    )
    together = _compile_and_run(
        [_category_strategy("Real", **real_settings),
         _category_strategy("Trk", is_tracker=True, **tracker_settings)],
        matrices, selector_mode=selector_mode, bar_core=bar_core,
    )
    assert alone.trades[0]
    assert together.trades[0] == alone.trades[0]
    np.testing.assert_array_equal(together.shares[0], alone.shares[0])
    np.testing.assert_array_equal(together.active[0], alone.active[0])
    np.testing.assert_array_equal(together.equity_curves[:, 0], alone.equity_curves[:, 0])
    assert together.trades[1]


@pytest.mark.parametrize("is_tracker", [False, True])
def test_category_caps_and_pyramiding_on_one_side_are_still_refused(is_tracker: bool) -> None:
    matrices = _category_matrices()
    strategies = [
        _category_strategy("A", is_tracker=is_tracker, **_CATEGORY_CAP),
        _category_strategy("B", is_tracker=is_tracker, **_PYRAMID),
    ]
    if is_tracker:
        strategies.insert(0, _category_strategy("Real"))
    with pytest.raises(ValueError, match="category caps cannot be combined with pyramiding"):
        compile_portfolio(
            strategies,
            matrices,
            options={"use_prev_bar_for_entries": False},
            initial_capital=100_000.0,
            symbols=[f"S{i}" for i in range(matrices["C"].shape[1])],
        )
