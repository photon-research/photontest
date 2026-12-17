"""Integration of session-relative functions into higher-timeframe expression preparation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import photontest.engine.session_functions as session_functions
from photontest.engine.session_functions import relative_volume, same_bar
from photontest import AdvancedStrategy
from photontest.app_services.adapters.photontest_adapter import build_advanced_strategies_from_config
from photontest.app_services.domain.portfolio_config import PortfolioConfig
from photontest.engine.run import run_backtest
from photontest.expr_parser import parse_expression
from photontest.rts_import import import_rts
from photontest.tf_resolve import evaluate_tf_expressions


def _frame(*, missing: tuple[tuple[int, int], ...] = ()) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rows: list[tuple[pd.Timestamp, str]] = []
    closes: list[float] = []
    volumes: list[float] = []
    missing_set = set(missing)
    for day in range(4):
        for minute, close in ((0, 101.0), (60, 102.0), (120, 103.0)):
            if (day, minute) in missing_set:
                continue
            rows.append((pd.Timestamp("2025-01-06") + pd.Timedelta(days=day, minutes=9 * 60 + minute), "A"))
            closes.append(close + 100.0 * day)
            volumes.append(10.0 * (day + 1))
    dates = pd.DatetimeIndex([date for date, _symbol in rows])
    frame = pd.DataFrame(
        {
            "O": closes,
            "H": closes,
            "L": closes,
            "C": closes,
            "V": volumes,
        },
        index=pd.MultiIndex.from_tuples(rows, names=["date", "symbol"]),
    )
    session_ids = dates.strftime("%Y%m%d").astype(np.int32).to_numpy()
    elapsed = np.asarray(
        [int((date - date.normalize()).total_seconds() // 60) - 9 * 60 for date in dates],
        dtype=np.int32,
    )
    session_bar = np.empty(len(dates), dtype=np.int32)
    for session in np.unique(session_ids):
        positions = np.flatnonzero(session_ids == session)
        session_bar[positions] = np.arange(1, len(positions) + 1, dtype=np.int32)
    return frame, {
        "SessionId": session_ids,
        "SessionMin": elapsed,
        "SessionBar": session_bar,
    }


def test_evaluate_tf_expressions_prepares_full_samebar_relvol_family() -> None:
    frame, calendar = _frame()
    expressions = {
        name: parse_expression(formula)
        for name, formula in {
            "relative": "RelVol(2)",
            "average": "SameBarAvg(C, 2)",
            "total": "SameBarSum(C, 2)",
            "minimum": "SameBarMin(C, 2)",
            "maximum": "SameBarMax(C, 2)",
            "median": "SameBarMed(C, 2)",
        }.items()
    }

    actual = evaluate_tf_expressions(
        frame,
        expressions,
        ["A"],
        dtype="float64",
        bar_context=calendar,
        strict=True,
    )
    values = frame["C"].to_numpy()[:, None]
    volume = frame["V"].to_numpy()[:, None]
    expected_same = {
        aggregation: same_bar(values, calendar["SessionId"], calendar["SessionMin"], 2, aggregation)
        for aggregation in ("avg", "sum", "min", "max", "med")
    }
    np.testing.assert_allclose(actual["relative"], relative_volume(volume, calendar["SessionId"], calendar["SessionMin"], 2), equal_nan=True)
    for name, aggregation in (
        ("average", "avg"),
        ("total", "sum"),
        ("minimum", "min"),
        ("maximum", "max"),
        ("median", "med"),
    ):
        np.testing.assert_allclose(actual[name], expected_same[aggregation], equal_nan=True)


def test_session_function_preparation_handles_nested_calls_and_most_recent() -> None:
    frame, calendar = _frame()
    extra = np.arange(len(frame), dtype=float)[:, None]
    extra[4, 0] = np.nan
    result = evaluate_tf_expressions(
        frame,
        {
            "nested": parse_expression("SameBarAvg(MA(C, 2), 2) + RelVol(2)"),
            "recent": parse_expression("MostRecent(X)"),
        },
        ["A"],
        dtype="float64",
        extra_matrices={"X": extra},
        bar_context=calendar,
        strict=True,
    )

    assert np.isfinite(result["nested"][6, 0])
    recent = result["recent"][:, 0]
    assert np.isfinite(recent).all()
    assert recent[4] == recent[3]


def test_session_functions_preserve_inputs_and_do_not_use_future_rows() -> None:
    frame, calendar = _frame()
    extra = np.arange(len(frame), dtype=float)[:, None]
    extra[4, 0] = np.nan
    before = frame.copy(deep=True)
    baseline = evaluate_tf_expressions(
        frame,
        {"same": parse_expression("SameBarAvg(C, 2)"), "recent": parse_expression("MostRecent(X)")},
        ["A"],
        dtype="float64",
        extra_matrices={"X": extra},
        bar_context=calendar,
        strict=True,
    )
    pd.testing.assert_frame_equal(frame, before)

    mutated = frame.copy(deep=True)
    mutated.iloc[-2:, mutated.columns.get_indexer(["O", "H", "L", "C"])] = 999.0
    mutated_extra = extra.copy()
    mutated_extra[-2:, 0] = 999.0
    changed = evaluate_tf_expressions(
        mutated,
        {"same": parse_expression("SameBarAvg(C, 2)"), "recent": parse_expression("MostRecent(X)")},
        ["A"],
        dtype="float64",
        extra_matrices={"X": mutated_extra},
        bar_context=calendar,
        strict=True,
    )
    np.testing.assert_array_equal(changed["same"][:-2], baseline["same"][:-2])
    np.testing.assert_array_equal(changed["recent"][:-2], baseline["recent"][:-2])


def test_session_function_controls_require_positive_constant_lookbacks() -> None:
    frame, calendar = _frame()
    for formula in ("RelVol(0)", "SameBarAvg(C, 1.5)", "SameBarSum(C, C)"):
        with pytest.raises(ValueError, match="positive integer constant"):
            evaluate_tf_expressions(
                frame,
                {"bad": parse_expression(formula)},
                ["A"],
                bar_context=calendar,
            )


def test_identical_session_calls_are_prepared_once_per_context(monkeypatch: pytest.MonkeyPatch) -> None:
    frame, calendar = _frame()
    calls = 0
    original = session_functions.same_bar

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(session_functions, "same_bar", counted)
    evaluate_tf_expressions(
        frame,
        {
            "first": parse_expression("SameBarAvg(C, 2)"),
            "second": parse_expression("SameBarAvg(C, 2) + SameBarAvg(C, 2)"),
        },
        ["A"],
        dtype="float64",
        bar_context=calendar,
        strict=True,
    )
    assert calls == 1


def test_preparation_preserves_missing_and_zero_native_controls() -> None:
    missing_frame, missing_calendar = _frame(missing=((1, 60),))
    missing_result = evaluate_tf_expressions(
        missing_frame,
        {
            "same": parse_expression("SameBarAvg(C, 2)"),
            "relative": parse_expression("RelVol(2)"),
        },
        ["A"],
        dtype="float64",
        bar_context=missing_calendar,
        strict=True,
    )
    expected_same = same_bar(
        missing_frame["C"].to_numpy()[:, None],
        missing_calendar["SessionId"],
        missing_calendar["SessionMin"],
        2,
        "avg",
    )
    expected_relative = relative_volume(
        missing_frame["V"].to_numpy()[:, None],
        missing_calendar["SessionId"],
        missing_calendar["SessionMin"],
        2,
    )
    np.testing.assert_allclose(missing_result["same"], expected_same, equal_nan=True)
    np.testing.assert_allclose(missing_result["relative"], expected_relative, equal_nan=True)

    zero_frame, zero_calendar = _frame()
    zero_frame.iloc[:6, zero_frame.columns.get_loc("V")] = 0.0
    zero_result = evaluate_tf_expressions(
        zero_frame,
        {"relative": parse_expression("RelVol(2)")},
        ["A"],
        dtype="float64",
        bar_context=zero_calendar,
        strict=True,
    )
    assert np.isnan(zero_result["relative"][6:9, 0]).all()


def test_import_preserves_session_function_expressions(tmp_path) -> None:
    path = tmp_path / "session_functions.rts"
    path.write_text(
        """
Settings:
    BarSize: Hourly

Strategy: Probe
    EntrySetup: RelVol(2) > 1 and SameBarAvg(C, 2) > 0 and MostRecent(C) > 0
    ExitRule: False
""",
        encoding="utf-8",
    )

    config, notes = import_rts(path)

    assert not [note for note in notes if note.level == "error"]
    assert config["strategies"][0]["entry_setup"] == (
        "RelVol(2) > 1 and SameBarAvg(C, 2) > 0 and MostRecent(C) > 0"
    )


def test_imported_session_functions_reach_public_hourly_run(tmp_path) -> None:
    path = tmp_path / "session_functions_run.rts"
    path.write_text(
        """
Settings:
    BarSize: Hourly

Strategy: Probe
    EntrySetup: RelVol(2) > 0 and SameBarAvg(C, 2) > 0 and MostRecent(C) > 0
    EntryTime: ThisClose
    ExitRule: False
    QtyType: Shares
    Quantity: 1
    MaxPositions: 1
""",
        encoding="utf-8",
    )
    raw, notes = import_rts(path)
    assert not [note for note in notes if note.level == "error"]
    config = PortfolioConfig.from_dict(raw)
    strategies = build_advanced_strategies_from_config(config)
    frame, _calendar = _frame()
    frame.attrs.update(timeframe="1h", bar_label="end")

    result = run_backtest(
        strategies,
        frame,
        options={**config.engine_options, "liquidate_on_end": True, "time_index_guard": "off"},
        initial_capital=100_000.0,
    )

    assert result["entry_signal_matches"] == 6
    assert len(result["trades"]) == 1


def test_public_hourly_run_prepares_session_functions_through_expression_pipeline() -> None:
    frame, _calendar = _frame()
    frame.attrs.update(timeframe="1h", bar_label="end")
    strategy = AdvancedStrategy(
        name="session-e2e",
        side="long",
        decision_timeframe="1h",
        entry_setup="RelVol(2) > 0 and SameBarAvg(C, 2) > 0 and MostRecent(C) > 0",
        exit_rule="False",
        entry_time="this_close",
        qty_type="shares",
        quantity=1,
        max_positions=1,
    )

    result = run_backtest(
        strategy,
        frame,
        options={"timeframe": "1h", "liquidate_on_end": True, "time_index_guard": "off"},
        initial_capital=100_000.0,
    )

    assert result["entry_signal_matches"] == 6
    assert len(result["trades"]) == 1
    assert result["trades"][0]["shares"] == 1.0


def test_session_operand_uses_the_same_cross_sectional_context():
    frame, calendar = _frame()
    second = frame.copy()
    second.index = pd.MultiIndex.from_arrays([second.index.get_level_values('date'), ['B'] * len(second)], names=['date', 'symbol'])
    second[['O', 'H', 'L', 'C']] *= 2
    frame = pd.concat([frame, second]).sort_index()
    result = evaluate_tf_expressions(frame, {'prior_rank': parse_expression('SameBarAvg(#rank(C), 1)')},
                                     ['A', 'B'], dtype='float64', bar_context=calendar, strict=True)
    assert np.isnan(result['prior_rank'][:3]).all()
    np.testing.assert_array_equal(result['prior_rank'][3:], [[2., 1.]] * 9)
