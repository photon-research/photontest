"""Contract E.4: a tracker trading a Daily-only (tf_data['1d']) symbol must not
change real strategies' end-of-data results.

The tracker's COARSE symbol inserts zero-duration open/close event rows into the
shared grid where the fine source has no bar on the Daily session boundary. When
such a row is the last grid row, the real strategies must still be flattened on
their own last row with real prices. Grid row indices shift (the event rows are
extra rows); timestamps, prices, shares, reasons and equity values must not.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.orders_mode import emit_next_bar_orders
from photontest.engine.run import run_backtest
from tests.test_mixed_source_execution import _coarse_strategy, _options


def _fine_frame(*, drop_hours: tuple[int, ...], seed: int = 1, symbols=("FINE",)) -> pd.DataFrame:
    labels = pd.DatetimeIndex(
        f"2025-01-{day:02d} {hour:02d}:{minute:02d}Z"
        for day in (6, 7, 8)
        for hour, minute in ((8, 30), (9, 0), (9, 30), (10, 0))
    )
    rng = np.random.default_rng(seed)
    frames = []
    for symbol in symbols:
        close = 100 + np.cumsum(rng.normal(0, 1, len(labels)))
        frames.append(
            pd.DataFrame(
                {"O": close - 0.2, "H": close + 0.5, "L": close - 0.5, "C": close, "V": 1000.0},
                index=pd.MultiIndex.from_product([labels, [symbol]], names=["date", "symbol"]),
            )
        )
    frame = pd.concat(frames).sort_index()
    hours = frame.index.get_level_values("date").hour
    frame = frame[~np.isin(hours, drop_hours)]
    frame.attrs.update(timeframe="30m", bar_label="end", session="short")
    return frame


def _real(name: str = "Real", symbols=("FINE",), **updates: object) -> AdvancedStrategy:
    fields: dict[str, object] = dict(
        name=name, side="long", symbols=list(symbols), decision_timeframe="30m",
        session="short", entry_setup="C > O", entry_time="next_open", exit_rule="C < O",
        qty_type="shares", quantity=10, max_positions=1,
    )
    fields.update(updates)
    return AdvancedStrategy(**fields)


def _tracker() -> AdvancedStrategy:
    return replace(_coarse_strategy(), name="Shadow", is_tracker=True)


def _by_name(result: object, name: str) -> dict:
    if isinstance(result, dict):
        assert result["name"] == name
        return result
    return next(item for item in result if item["name"] == name)


def _trade_view(result: dict) -> list[tuple]:
    return [
        (
            trade["symbol"], trade["entry_timestamp"], trade["exit_timestamp"],
            trade["entry_price"], trade["exit_price"], trade["shares"],
            trade["entry_kind"], trade["exit_kind"], trade["bars_held"], trade["pnl"],
        )
        for trade in result["trades"]
    ]


def _equity_by_date(result: dict) -> dict[str, float]:
    curve = np.asarray(result["portfolio_equity_curve"], dtype=float).reshape(-1)
    return {str(date): float(value) for date, value in zip(result["bar_dates"], curve)}


def _run(strategies, frame, bar_core, extra=None):
    return run_backtest(
        list(strategies), frame, 100_000.0, {**_options(), "bar_core": bar_core, **(extra or {})}
    )


def _assert_real_isolated(reals, frame, bar_core, extra=None):
    alone = _run(reals, frame, bar_core, extra)
    with_tracker = _run([_tracker(), *reals], frame, bar_core, extra)
    # The tracker really does insert extra (event) rows here.
    first = _by_name(with_tracker, reals[0].name)
    assert len(first["bar_dates"]) > len(_by_name(alone, reals[0].name)["bar_dates"])
    for real in reals:
        a = _by_name(alone, real.name)
        b = _by_name(with_tracker, real.name)
        assert _trade_view(b) == _trade_view(a), real.name
        assert b["final_equity"] == a["final_equity"]
    a_eq = _equity_by_date(_by_name(alone, reals[0].name))
    b_eq = _equity_by_date(first)
    for date, value in a_eq.items():
        assert b_eq[date] == value, date
    # The trailing tracker-only row carries the real book's final equity unchanged.
    assert list(b_eq.values())[-1] == list(a_eq.values())[-1]
    return alone, with_tracker


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize(
    "updates",
    [
        dict(entry_time="next_open", exit_rule="C < O"),
        dict(entry_time="next_open", exit_rule="BarsHeld >= 2"),
        dict(entry_time="this_close", exit_rule="BarsHeld >= 2"),
    ],
)
def test_trailing_tracker_event_row_keeps_real_eod_flatten(bar_core, updates) -> None:
    alone, _ = _assert_real_isolated([_real(**updates)], _fine_frame(drop_hours=(8, 10)), bar_core)
    kinds = [trade["exit_kind"] for trade in _by_name(alone, "Real")["trades"]]
    assert kinds and kinds[-1] == "eod"


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_two_reals_two_fine_symbols(bar_core) -> None:
    _assert_real_isolated(
        [_real("RealA", ("FA",)), _real("RealB", ("FB",), exit_rule="BarsHeld >= 1")],
        _fine_frame(drop_hours=(8, 10), seed=7, symbols=("FA", "FB")),
        bar_core,
    )


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_symbol_end_liquidation_ignores_trailing_tracker_event_rows(bar_core) -> None:
    _assert_real_isolated(
        [_real(exit_rule="BarsHeld >= 2")],
        _fine_frame(drop_hours=(8, 10)),
        bar_core,
        extra={"liquidate_on_end": False, "liquidate_on_symbol_end": True},
    )


def test_tracker_is_still_flattened_on_the_final_row() -> None:
    holding_tracker = replace(_tracker(), exit_rule="BarDate == 20990101")
    result = _run([holding_tracker, _real(exit_rule="BarsHeld >= 2")], _fine_frame(drop_hours=(8, 10)), "off")
    trades = _by_name(result, "Shadow")["trades"]
    assert trades[-1]["exit_kind"] == "eod"
    assert trades[-1]["exit_price"] == 108.0  # the final Daily close, on the trailing event row
    assert trades[-1]["exit_timestamp"] == pd.Timestamp("2025-01-08 10:00Z")


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("drop_hours", [(), (10,), (8, 10)])
@pytest.mark.parametrize(
    "updates",
    [
        dict(entry_setup="C > 0", exit_rule="BarsHeld >= 1", exit_time="next_open"),
        dict(entry_setup="C > O", exit_rule="C < O"),
    ],
)
def test_orders_mode_unchanged_by_tracker_event_rows(bar_core, drop_hours, updates) -> None:
    """Orders mode skips end-of-data effects; a tracker must not change its output."""
    frame = _fine_frame(drop_hours=drop_hours)
    options = {**_options(), "bar_core": bar_core}
    real = _real(**updates)
    alone = emit_next_bar_orders([real], frame, 100_000.0, options)
    with_tracker = emit_next_bar_orders([_tracker(), real], frame, 100_000.0, options)
    pd.testing.assert_frame_equal(alone.orders, with_tracker.orders)
    assert alone.timestamp == with_tracker.timestamp
    a = _by_name(alone.result, "Real")
    b = _by_name(with_tracker.result, "Real")
    assert _trade_view(b) == _trade_view(a)
    assert b["final_equity"] == a["final_equity"]
    if drop_hours == () and updates["entry_setup"] == "C > 0":
        assert len(alone.orders) > 0



@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("analysis_start", [None, "2025-01-07"])
def test_tracker_event_row_does_not_move_calendar_interest(bar_core, analysis_start) -> None:
    """An idle Daily tracker's 08:00 open event row precedes the real first bar (09:00).
    Calendar interest posts on the real first bar, so its ThisClose percent entry sizes
    from the previous day's close, as without the tracker. A test that starts on the
    event row's date accrues nothing on that first date."""
    extra = {"account_interest_model": "balances_v1", "cash_interest_rate_annual": 3.65}
    if analysis_start:
        extra["analysis_start"] = analysis_start
    alone, _ = _assert_real_isolated(
        [_real(entry_setup="BarTime == 900", entry_time="this_close", exit_rule="BarsHeld >= 1",
               qty_type="percent", quantity=0.5)],
        _fine_frame(drop_hours=(8,)),
        bar_core,
        extra=extra,
    )
    trades = _by_name(alone, "Real")["trades"]
    assert [trade["entry_timestamp"].hour for trade in trades] == [9] * (2 if analysis_start else 3)


def test_tracker_event_row_calendar_interest_core_parity() -> None:
    from photontest.engine.core.harness import run_parity

    def build():
        real = _real(entry_setup="BarTime == 900", entry_time="this_close",
                     exit_rule="BarsHeld >= 1", qty_type="percent", quantity=0.5)
        options = {**_options(), "account_interest_model": "balances_v1",
                   "cash_interest_rate_annual": 3.65}
        return [_tracker(), real], _fine_frame(drop_hours=(8,)), options, 100_000.0

    report = run_parity(build, check_bars=True, rewind_splits=1)
    assert report.ok and report.loop_error is None, report
