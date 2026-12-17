"""Review batch P1-11b: run orchestration, result alignment and Orders-mode certainty."""

from __future__ import annotations

import warnings
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.orders_mode import _session_dependent, next_bar_timestamp
from photontest.engine.results import _realtest_result_metadata
from photontest.engine.run import run_backtest


def _frame(index: pd.DatetimeIndex, symbols: tuple[str, ...] = ("AAA",), seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for symbol in symbols:
        px = 100 + np.cumsum(rng.normal(0, 0.5, len(index)))
        frames.append(pd.DataFrame(
            {"open": px, "high": px + 0.5, "low": px - 0.5, "close": px, "volume": 1e6},
            index=pd.MultiIndex.from_product([index, [symbol]], names=["date", "symbol"]),
        ))
    return pd.concat(frames).sort_index()


def test_tz_aware_hourly_with_analysis_start_keeps_dayofweek() -> None:
    # RUN-00: analysis_start is a bar-timezone date, and the calendar matrices stay.
    index = pd.date_range("2024-01-29 00:00", "2024-02-03 00:00", freq="1h", tz="America/Chicago")
    strategy = AdvancedStrategy(
        name="dow", side="long", entry_setup="DayOfWeek >= 1 and C > C[1]",
        exit_rule="BarsHeld >= 2", max_positions=1, qty_type="percent", quantity=0.5,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest(strategy, _frame(index), 100000.0,
                              {"timeframe": "1h", "analysis_start": "2024-02-01", "strict_exceptions": True})
    assert pd.Timestamp(result["bar_dates"][0]) == pd.Timestamp("2024-02-01 00:00", tz="America/Chicago")
    assert not any("skip_calendar_context_matrices" in str(w) for w in result.get("engine_warnings", []))
    assert result["trades"]


def test_every_bar_length_key_sliced() -> None:
    # RUN-14 (and RUN-01): no result series keeps the pre-analysis_start bars.
    dates = pd.bdate_range("2024-01-01", periods=60)
    strategies = [
        AdvancedStrategy(name=name, side=side, entry_setup="C > C[1]", exit_rule="BarsHeld >= 2",
                         max_positions=2, qty_type="percent", quantity=0.2)
        for name, side in (("a", "long"), ("b", "short"))
    ]
    frame = _frame(dates, ("AAA", "BBB"))
    source = run_backtest(strategies, frame, 100000.0)
    results = run_backtest(strategies, frame, 100000.0, {"analysis_start": "2024-02-01"})
    full = len(dates)
    # These are event records, not one value per bar, even if counts coincide.
    exempt = {"trades", "orders", "allocator_debug"}
    for original, result in zip(source, results, strict=True):
        bars = len(result["bar_dates"])
        assert 0 < bars < full
        for key, values in original.items():
            if key not in exempt and isinstance(values, (list, tuple, np.ndarray)) and len(values) == full:
                assert len(result[key]) == bars, f"{result['strategy_name']}: {key} not sliced"
        assert len(result["portfolio"]["equity_curve"]) == bars


def test_target_metrics_finite_when_one_symbol_lacks_last_close() -> None:
    # RUN-05: a symbol without a last-bar close is marked at its last finite close.
    from photontest.engine.compiler import compile_portfolio
    from photontest.engine.driver import run_simulation
    from photontest.engine.results import build_results

    prices = np.asarray([[100.0, 50.0], [110.0, 55.0], [120.0, np.nan]])
    matrices = {"O": prices.copy(), "H": prices.copy(), "L": prices.copy(), "C": prices.copy(),
                "V": np.full_like(prices, 1000.0), "is_in_universe": np.ones_like(prices, dtype=bool),
                "target": np.asarray([[2.0, 1.0], [2.0, 1.0], [2.0, 1.0]])}
    strategy = AdvancedStrategy(
        name="alloc", side="long", position_mode="target", entry_setup="", exit_rule="",
        quantity_expr="target", quantity=2.0, qty_type="shares", entry_time="this_close",
        exit_time="this_close",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        portfolio = compile_portfolio([strategy], matrices, options={"use_prev_bar_for_entries": False},
                                      initial_capital=1000.0)
        portfolio.symbols = ["AAA", "BBB"]
        portfolio.bar_dates = [0, 1, 2]
        state = run_simulation(portfolio, options={"liquidate_on_end": False})
        metrics = build_results(state, portfolio)[0]["target"]["metrics"]
    # Q5: BBB's data just stops, so its one share is held and marked at its last finite
    # close (55), not closed (was: closed, a 55 tracking gap): 2 * 120 + 55 on both sides.
    assert metrics["internal_contributed_gross_notional"] == pytest.approx(295.0)
    assert metrics["external_gross_notional"] == pytest.approx(295.0)
    assert metrics["tracking_error_notional"] == pytest.approx(0.0)


@pytest.mark.parametrize("key", ["cash_in_out", "CashInOut"])
def test_cashinout_alias_not_profit(key: str) -> None:
    # RUN-06: the driver accepts both keys, so period profit nets both.
    account = np.array([100000.0, 110000.0, 110500.0])
    strategy = NS(realtest_compounded=False, realtest_drawdown_compounded=None, is_tracker=False, allocation=0.0)
    portfolio = NS(strategies=[strategy], initial_capital=100000.0,
                   matrices={"C": np.ones((3, 1)), key: np.array([0.0, 10000.0, 0.0])},
                   matrix_metadata={}, bar_dates=None)
    state = NS(strategy_initial_capital=np.array([100000.0]), equity_curves=account[:, None],
               entry_bar_idx=np.zeros((1, 1), int), active=np.zeros((1, 1), bool), cash_strat=None,
               strategy_net_equity_curves=account[:, None])
    result: dict = {"trades": []}
    _realtest_result_metadata(state, portfolio, result, [0], combined=True)
    assert result["realtest_period_profit"] == [0.0, 0.0, 500.0]


def test_half_day_orders_uncertain_without_calendar() -> None:
    # CLK-01: after the 13:00 bar of 2024-11-29 (a half day) a short session cannot be
    # told from a half-day close without a calendar.
    bars = pd.date_range("2024-11-29 09:35", "2024-11-29 13:00", freq="5min")
    timestamp, rule, certain = next_bar_timestamp(bars, timeframe="5m", bars_per_session=78)
    assert (timestamp, rule, certain) == (pd.Timestamp("2024-11-29 13:05"), "same_session", False)
    # The next session date also needs a calendar to exclude holidays.
    full = pd.date_range("2024-11-27 09:35", "2024-11-27 16:00", freq="5min")
    assert next_bar_timestamp(full, timeframe="5m", bars_per_session=78)[1:] == (
        "next_business_day_session", False)
    # With the calendar the half-day close is known.
    ny = bars.tz_localize("America/New_York")
    assert next_bar_timestamp(ny, timeframe="5m", calendar="NYSE")[0] == pd.Timestamp(
        "2024-12-02 09:35", tz="America/New_York")


def test_next_bar_not_holiday_or_uncertain() -> None:
    # CLK-04: a weekday guess may be a holiday; only a calendar makes it certain.
    wednesday = pd.DatetimeIndex(["2024-07-02", "2024-07-03"])
    assert next_bar_timestamp(wednesday, timeframe="1d") == (pd.Timestamp("2024-07-04"), "business_day", False)
    assert next_bar_timestamp(wednesday, timeframe="1d", calendar="NYSE") == (
        pd.Timestamp("2024-07-05"), "calendar:NYSE", True)
    hours = pd.date_range("2024-07-03 10:00", periods=4, freq="1h")
    assert next_bar_timestamp(hours, timeframe="1h", bars_per_session=4) == (
        pd.Timestamp("2024-07-04 10:00"), "next_business_day_session", False)


@pytest.mark.parametrize("end_of_day", ["EndOfDay", "endofday"])
def test_library_eod_alias_flagged(end_of_day: str) -> None:
    # CLK-05: an EndOfDay reached through a library alias is session dependent.
    strategy = AdvancedStrategy(name="eod", side="long", entry_setup="C > C[1]", exit_rule="EOD",
                                max_positions=1, qty_type="percent", quantity=0.5)
    assert _session_dependent(strategy, "5m") is None
    assert _session_dependent(strategy, "5m", {"EOD": "IsLast", "IsLast": end_of_day}) == f"uses {end_of_day}"


def test_strategy_name_is_not_a_calendar_expression() -> None:
    strategy = AdvancedStrategy(name="EndOfDay", side="long", entry_setup="C > C[1]",
                                exit_rule="BarsHeld >= 2", quantity=1, qty_type="shares")
    assert _session_dependent(strategy, "1d") is None
