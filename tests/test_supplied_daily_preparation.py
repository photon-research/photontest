"""Authoritative supplied Daily history on an intraday execution timeline."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.expression_preparation import prepare_expressions
from photontest.engine.source_clock import build_scheduled_clock_plan
from photontest.shared_cache import SharedDataCache


_DAYS = (6, 7, 8)
_SYMBOL = "SYNTH"


def _fine_frame() -> tuple[pd.DataFrame, pd.DatetimeIndex, pd.DataFrame]:
    ends = pd.DatetimeIndex(
        [
            pd.Timestamp(f"2025-01-{day:02d} {hour:02d}:00Z")
            for day in _DAYS
            for hour in (9, 10, 11)
        ]
    )
    starts = ends - pd.Timedelta(hours=1)
    windows = pd.DataFrame(
        {
            "start": [pd.Timestamp(f"2025-01-{day:02d} 08:00Z") for day in _DAYS],
            "end": [pd.Timestamp(f"2025-01-{day:02d} 11:00Z") for day in _DAYS],
            "session_id": [20250106, 20250107, 20250108],
        }
    )
    close = np.arange(len(ends), dtype=float) + 100.0
    frame = pd.DataFrame(
        {field: close.copy() for field in "OHLCV"},
        index=pd.MultiIndex.from_product(
            [ends, [_SYMBOL]], names=["date", "symbol"]
        ),
    )
    return frame, starts, windows


def _daily_frame(
    *,
    current: tuple[float, float, float] = (9000.0, 9001.0, 9002.0),
    session: str | None = None,
    future: tuple[float, ...] = (),
) -> pd.DataFrame:
    history_dates = pd.date_range("2024-05-01", periods=250, freq="D")
    current_dates = pd.date_range("2025-01-06", periods=3, freq="D")
    future_dates = pd.date_range("2025-01-09", periods=len(future), freq="D")
    dates = history_dates.append(current_dates).append(future_dates)
    values = np.concatenate(
        [np.arange(250, dtype=float) + 1000.0, np.asarray(current), np.asarray(future)]
    )
    frame = pd.DataFrame(
        {field: values.copy() for field in "OHLCV"},
        index=pd.MultiIndex.from_product(
            [dates, [_SYMBOL]], names=["date", "symbol"]
        ),
    )
    frame.attrs.update(timeframe="1d", bar_label="end")
    if session is not None:
        frame.attrs["session"] = session
    return frame


def _context(
    starts: pd.DatetimeIndex,
    full_windows: pd.DataFrame,
    *,
    windows: pd.DataFrame | None = None,
    session: str | None = None,
) -> SimpleNamespace:
    resolved_windows = full_windows if windows is None else windows
    plan = build_scheduled_clock_plan(
        starts,
        starts + pd.Timedelta(hours=1),
        trading_windows=resolved_windows,
        timeframe="1d",
        periods_per_year=252,
    )
    return SimpleNamespace(
        source_starts=starts,
        source_ends=starts + pd.Timedelta(hours=1),
        trading_windows=full_windows,
        calendar_timezone="UTC",
        strategy_plans=(plan,),
        strategy_windows=(resolved_windows,) if session is not None else (),
        metadata=SimpleNamespace(
            calendar="declared",
            source_timeframe="1h",
            session_boundary_time=None,
        ),
    )


def _prepare(
    expression: str,
    definitions: dict[str, dict[str, str]],
    daily: pd.DataFrame,
    *,
    session: str | None = None,
    windows: pd.DataFrame | None = None,
    daily_setup: str | None = None,
) -> tuple[object, pd.DataFrame, pd.DataFrame]:
    fine, starts, full_windows = _fine_frame()
    strategy = AdvancedStrategy(
        name="supplied-daily",
        decision_timeframe="1d",
        entry_setup=expression,
        daily_setup=daily_setup,
        exit_rule="False",
        side="long",
        quantity=1,
        qty_type="shares",
    )
    if session is not None:
        strategy.session = session
    prepared = prepare_expressions(
        strategy,
        {},
        SharedDataCache.from_df(fine, dtype="float64"),
        options={
            "timeframe": "1h",
            "data_definitions": definitions,
            "tf_data": {"1d": daily},
        },
        clock_context=_context(
            starts,
            full_windows,
            windows=windows,
            session=session,
        ),
    )
    return prepared, fine, full_windows


def _matching_matrix(prepared: object, expected: np.ndarray) -> np.ndarray:
    matrices = getattr(prepared, "generated_matrices")
    matches = [
        np.asarray(matrix)[:, 0]
        for matrix in matrices.values()
        if np.asarray(matrix).ndim == 2
        and np.asarray(matrix).shape == (len(expected), 1)
        and np.allclose(np.asarray(matrix)[:, 0], expected, equal_nan=True)
    ]
    assert matches, (
        f"no generated matrix matched expected supplied-daily values; "
        f"generated={list(matrices)}"
    )
    return matches[0]


_EXPECTED_FULL = np.array(
    [1249.0, 1249.0, 9000.0, 9000.0, 9000.0, 9001.0, 9001.0, 9001.0, 9002.0]
)

_EXPECTED_MA_250 = np.array(
    [1124.5, 1124.5, 1156.5, 1156.5, 1156.5, 1188.5, 1188.5, 1188.5, 1220.5]
)


@pytest.mark.parametrize(
    ("expression", "definitions"),
    [
        ("MA(C, 250)", {}),
        (
            "MA(DailyData, 250)",
            {"DailyData": {"expression": "C", "bar_size": "1d"}},
        ),
    ],
)
def test_250_day_ma_warms_from_authoritative_daily_history(
    expression: str, definitions: dict[str, dict[str, str]]
) -> None:
    prepared, _fine, _ = _prepare(expression, definitions, _daily_frame())

    values = _matching_matrix(prepared, _EXPECTED_MA_250)
    assert np.nanmin(values) > 1000.0


def test_public_daily_strategy_warms_then_fills_at_fine_price() -> None:
    from photontest.engine.run import run_backtest

    fine, _starts, _windows = _fine_frame()
    fine.attrs.update(timeframe="1h", bar_label="end")
    daily = _daily_frame(session="full")
    strategy = AdvancedStrategy(
        name="public-supplied-daily",
        side="long",
        session="full",
        decision_timeframe="1d",
        entry_setup="WarmedDaily > 1100",
        exit_rule="False",
        entry_time="this_close",
        quantity=1,
        qty_type="shares",
        max_positions=1,
    )
    result = run_backtest(
        strategy,
        fine,
        initial_capital=100_000.0,
        options={
            "timeframe": "1h",
            "sessions": {"full": "08:00 - 11:00"},
            "tf_data": {"1d": daily},
            "data_definitions": {
                "WarmedDaily": {
                    "expression": "MA(C, 250)",
                    "bar_size": "1d",
                    "session": "full",
                }
            },
            "liquidate_on_end": True,
        },
    )

    assert result["trades"]
    trade = result["trades"][0]
    assert trade["entry_price"] == 102.0
    assert trade["entry_price"] != 9000.0
    fine_start = fine.index.get_level_values("date").min()
    assert pd.Timestamp(trade["entry_timestamp"]) >= fine_start
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-06 11:00Z")


def test_future_jan7_daily_mutation_does_not_rewrite_prior_jan7_values() -> None:
    baseline, _fine, _ = _prepare("MA(C, 250)", {}, _daily_frame())
    changed, _fine, _ = _prepare(
        "MA(C, 250)", {}, _daily_frame(current=(9000.0, 99999.0, 9002.0))
    )

    baseline_values = _matching_matrix(baseline, _EXPECTED_MA_250)
    changed_values = next(
        np.asarray(matrix)[:, 0]
        for matrix in getattr(changed, "generated_matrices").values()
        if np.asarray(matrix).shape == (9, 1)
        and np.isfinite(np.asarray(matrix)[0, 0])
        and np.asarray(matrix)[0, 0] > 1000.0
    )
    np.testing.assert_allclose(baseline_values[:5], changed_values[:5])
    assert changed_values[5] != baseline_values[5]


def test_shortened_named_view_does_not_fallback_to_full_daily_history() -> None:
    _fine, _starts, full_windows = _fine_frame()
    short_windows = full_windows.copy()
    short_windows["end"] = [
        pd.Timestamp(f"2025-01-{day:02d} 10:00Z") for day in _DAYS
    ]
    definitions = {"Authoritative": {"expression": "C", "bar_size": "1d"}}

    prepared, _fine, _ = _prepare(
        "Authoritative",
        definitions,
        _daily_frame(session="full"),
        session="short",
        windows=short_windows,
    )

    # With no matching short-session source, the engine may aggregate the
    # compatible fine bars. It must not substitute the supplied full-day C.
    expected_fine_fallback = np.array(
        [np.nan, 101.0, np.nan, 101.0, 104.0, np.nan, 104.0, 107.0, np.nan]
    )
    values = _matching_matrix(prepared, expected_fine_fallback)
    assert np.nanmax(values) < 200.0


def test_daily_setup_first_fine_window_uses_prior_supplied_daily_history() -> None:
    prepared, _fine, _ = _prepare(
        "True",
        {},
        _daily_frame(current=(1.0, 9001.0, 9002.0)),
        daily_setup="MA(C, 250) > 1122",
    )

    gate_name = prepared.strategies[0].daily_setup
    gate = np.asarray(prepared.generated_matrices[gate_name])[:, 0]
    np.testing.assert_array_equal(gate[:3], [True, True, True])
    np.testing.assert_array_equal(gate[3:6], [False, False, False])


@pytest.mark.parametrize(
    ("expression", "definitions"),
    [
        ("Authoritative", {"Authoritative": {"expression": "C", "bar_size": "1d"}}),
        ("Extern(~Daily, C)", {}),
    ],
)
def test_explicit_daily_strategy_uses_supplied_full_session_daily(
    expression: str, definitions: dict[str, dict[str, str]]
) -> None:
    prepared, fine, _ = _prepare(expression, definitions, _daily_frame())

    values = _matching_matrix(prepared, _EXPECTED_FULL)
    assert np.nanmax(fine["C"].to_numpy()) < 110.0
    assert np.nanmin(values) > 1000.0


def test_daily_warmup_stays_off_the_three_day_fine_execution_axis() -> None:
    prepared, _fine, _ = _prepare(
        "Authoritative",
        {"Authoritative": {"expression": "C", "bar_size": "1d"}},
        _daily_frame(),
    )

    assert all(
        np.asarray(matrix).shape == (9, 1)
        for matrix in getattr(prepared, "generated_matrices").values()
    )
    _matching_matrix(prepared, _EXPECTED_FULL)


def test_future_supplied_daily_rows_do_not_mutate_prior_fine_values() -> None:
    definitions = {"Authoritative": {"expression": "C", "bar_size": "1d"}}
    baseline, _fine, _ = _prepare(
        "Authoritative", definitions, _daily_frame()
    )
    future, _fine, _ = _prepare(
        "Authoritative",
        definitions,
        _daily_frame(future=(99999.0, 100000.0)),
    )

    baseline_values = _matching_matrix(baseline, _EXPECTED_FULL)
    future_values = _matching_matrix(future, _EXPECTED_FULL)
    np.testing.assert_allclose(baseline_values, future_values, equal_nan=True)


def test_shortened_named_daily_view_uses_matching_history_instead_of_full_daily() -> None:
    _fine, starts, full_windows = _fine_frame()
    short_windows = full_windows.copy()
    short_windows["end"] = [
        pd.Timestamp(f"2025-01-{day:02d} 10:00Z") for day in _DAYS
    ]
    definitions = {"Authoritative": {"expression": "C", "bar_size": "1d"}}

    full, _fine, _ = _prepare(
        "Authoritative", definitions, _daily_frame()
    )
    short, _fine, _ = _prepare(
        "Authoritative",
        definitions,
        _daily_frame(current=(8000.0, 8001.0, 8002.0), session="short"),
        session="short",
        windows=short_windows,
    )

    full_values = _matching_matrix(full, _EXPECTED_FULL)
    expected_short = np.array(
        [1249.0, 8000.0, np.nan, 8000.0, 8001.0, np.nan, 8001.0, 8002.0, np.nan]
    )
    short_values = _matching_matrix(short, expected_short)
    np.testing.assert_allclose(short_values, expected_short, equal_nan=True)
    assert not np.allclose(short_values, full_values, equal_nan=True)


def test_daily_setup_constant_does_not_create_a_missing_authoritative_bar():
    daily = _daily_frame()
    daily.loc[(pd.Timestamp('2025-01-06'), _SYMBOL), list('OHLCV')] = np.nan
    prepared, _, _ = _prepare('True', {}, daily, daily_setup='1')
    gate = prepared.generated_matrices[prepared.strategies[0].daily_setup][:, 0]
    assert gate[:3].all()
    assert not gate[3:6].any()


def test_supplied_daily_custom_columns_keep_their_warmup_axis():
    daily = _daily_frame()
    daily['Factor'] = daily['C'] * 2
    prepared, _, _ = _prepare('MA(Factor, 250)', {}, daily)
    averages = daily['Factor'].rolling(250).mean().to_numpy()
    _matching_matrix(prepared, averages[[249,249,250,250,250,251,251,251,252]])


def test_supplied_daily_values_retain_known_session_end_time():
    prepared, _, _ = _prepare('Hour', {}, _daily_frame())
    _matching_matrix(prepared, np.array([0,0,11,11,11,11,11,11,11], dtype=float))
    bar_time, _, _ = _prepare('BarTime', {}, _daily_frame())
    _matching_matrix(bar_time, np.array([0,0,1100,1100,1100,1100,1100,1100,1100], dtype=float))
