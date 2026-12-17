"""Completed weekly producers on a daily input grid."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

core = pytest.importorskip("photon_rust_core")


@pytest.mark.parametrize("expression, op, attr", [
    ("equity", "portfolio:equity", None),
    ("Combined(PositionSum(Side < 0, Symbol))", "portfolio:symbol_side_count", -1.0),
    ("cOmBiNeD(pOsItIoNsUm(sIdE > 0, sYmBoL))", "portfolio:symbol_side_count", 1.0),
])
def test_bounded_portfolio_reads_lower_to_resolved_leaves(expression, op, attr):
    from photontest.engine.rust.lower import _Lowerer

    lowerer = _Lowerer({})
    root = lowerer.text(expression)
    assert lowerer.program.nodes[root].op == op
    assert lowerer.program.nodes[root].attr == attr
    assert lowerer.program.flags[root] == {"portfolio"}


@pytest.mark.parametrize("expression", [
    "PositionSum(Side < 0, Symbol)", "Combined(PositionSum(Side < 1, Symbol))",
    "Combined(PositionSum(Side <= 0, Symbol))", "Combined(PositionSum(Side < 0, Shares))",
])
def test_symbol_count_specialization_keeps_other_aggregates_unsupported(expression):
    from photontest.engine.rust.lower import _Lowerer

    lowerer = _Lowerer({})
    lowerer.text(expression)
    assert all(node.op != "portfolio:symbol_side_count" for node in lowerer.program.nodes)


@pytest.mark.parametrize("start", ["2024-01-01", "2024-01-03", "2024-12-30"])
def test_weekly_close_publishes_only_proven_completed_periods(start):
    from photontest.engine.strategy_clock import build_strategy_clock_plan

    dates = pd.bdate_range(start, periods=17)
    plan = build_strategy_clock_plan(dates, "weekly")
    close = np.arange(100.0, 117.0)
    expected = np.full(len(dates), np.nan)
    period = np.asarray(plan.higher_timeframe_row_index)
    for row, visible in enumerate(plan.available_period_index):
        if visible >= 0:
            expected[row] = close[np.flatnonzero(period == visible)[-1]]
    program = json.dumps({"version": 2, "nodes": [
        {"op": "field", "args": [], "attr": "C", "clock": "1w"},
        {"op": "clock_read", "args": [0], "attr": "1w"},
    ]})
    actual = core.evaluate(
        program, [0, 1], np.array([0, len(dates)], dtype=np.int64),
        dates.as_unit("ms").asi8.copy(), close, close, close, close,
        np.ones(len(dates)), 86_400_000,
    )
    for column in actual:
        np.testing.assert_array_equal(column, expected)


@pytest.mark.parametrize("start", ["2024-01-01", "2024-01-03"])
def test_weekly_ohlcv_ignores_missing_symbol_days_and_masks_empty_weeks(start):
    from photontest.engine.strategy_clock import (
        aggregate_daily_cache, build_strategy_clock_plan, period_end_validity,
    )
    from photontest.shared_cache import SharedDataCache

    dates = pd.bdate_range(start, periods=22)
    values = np.arange(100.0, 122.0)
    frame = pd.DataFrame({
        "O": np.repeat(values, 2), "H": np.repeat(values + 2, 2),
        "L": np.repeat(values - 3, 2), "C": np.repeat(values + 1, 2),
        "V": np.repeat(values * 2, 2),
    }, index=pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "symbol"]))
    frame.attrs.update(timeframe="1d", bar_label="start")
    # One partial week, one wholly missing week, and a symbol that starts late.
    for row in [0, 1, 4, *range(5, 10)]:
        frame.loc[(dates[row], "B"), :] = np.nan
    plan = build_strategy_clock_plan(dates, "weekly")
    cache = SharedDataCache.from_df(frame, dtype="float64")
    aggregates = aggregate_daily_cache(cache, plan, ["A", "B"])
    valid = period_end_validity(cache, plan)
    fields = "OHLCV"
    nodes = [{"op": "field", "args": [], "attr": field, "clock": "1w"} for field in fields]
    nodes += [{"op": "clock_read", "args": [i], "attr": "1w"} for i in range(len(fields))]
    columns = [np.concatenate([frame.xs(symbol, level="symbol")[field].to_numpy()
                               for symbol in ["A", "B"]]) for field in fields]
    actual = core.evaluate(
        json.dumps({"version": 2, "nodes": nodes}), list(range(len(nodes))),
        np.array([0, len(dates), 2 * len(dates)], dtype=np.int64),
        np.tile(dates.as_unit("ms").asi8, 2), *columns, 86_400_000,
        symbol_names=["A", "B"],
    )
    for i, field in enumerate(fields):
        aggregate = aggregates[field].to_numpy().reshape(-1, 2)
        expected = np.full((len(dates), 2), np.nan)
        # An empty week publishes the last completed own week once visible. A cross-clock read also needs a base bar.
        for row, period in enumerate(plan.available_period_index):
            for j in range(valid.shape[1]):
                completed = np.flatnonzero(valid[:period + 1, j])
                if completed.size:
                    expected[row, j] = aggregate[completed[-1], j]
        np.testing.assert_array_equal(actual[i], expected.T.ravel())
        expected[~np.isfinite(cache.C)] = np.nan
        np.testing.assert_array_equal(actual[len(fields) + i], expected.T.ravel())


def test_weekly_ma_warmup_includes_the_unpublished_leading_partial_week():
    from photontest.engine.strategy_clock import build_strategy_clock_plan

    dates = pd.bdate_range("2024-01-03", periods=17)
    # Quarter units at this magnitude disappear in float32. Weekly producers,
    # including their precomputed indicators, retain native float64 values.
    close = 100_000_000.0 + np.arange(17) * 0.25
    plan = build_strategy_clock_plan(dates, "weekly")
    periods = np.asarray(plan.higher_timeframe_row_index)
    weekly_close = np.array([close[np.flatnonzero(periods == period)[-1]]
                             for period in range(len(plan.period_identity))])
    moving_average = pd.Series(weekly_close).rolling(2, min_periods=1).mean().to_numpy()
    expected = np.array([moving_average[period] if period >= 0 else np.nan
                         for period in plan.available_period_index])
    program = json.dumps({"version": 2, "nodes": [
        {"op": "field", "args": [], "attr": "C", "clock": "1w"},
        {"op": "const", "args": [], "attr": 2.0},
        {"op": "fn:ma", "args": [0, 1, 0], "attr": [True, True, False, False], "clock": "1w",
         "flags": ["native_float64"]},  # the lowering's width decision for a clock node
    ]})
    actual = core.evaluate(
        program, [2], np.array([0, len(dates)], dtype=np.int64),
        dates.as_unit("ms").asi8.copy(), close, close, close, close,
        np.ones(len(dates)), 86_400_000,
    )[0]
    np.testing.assert_array_equal(actual, expected)


def test_weekly_producer_refuses_intraday_input_precisely():
    close = np.ones(2)
    program = json.dumps({"version": 2, "nodes": [
        {"op": "field", "args": [], "attr": "C", "clock": "1w"},
    ]})
    with pytest.raises(ValueError, match="weekly producer requires daily base bars"):
        core.evaluate(
            program, [0], np.array([0, 2], dtype=np.int64),
            np.array([0, 3_600_000], dtype=np.int64),
            close, close, close, close, close, 3_600_000,
        )


@pytest.mark.parametrize("variant", ["lifetime_sum", "allow_missing_bar"])
def test_weekly_forms_without_a_weekly_implementation_refuse(variant):
    """Codex P4 review: weekly lifetime commission sums and cross-period missing-bar carry are not implemented."""
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest

    dates = pd.bdate_range("2024-01-01", "2024-02-02")
    frame = pd.DataFrame(dict(O=100., H=101., L=99., C=100., V=1000.),
                         index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))
    extra = ({"commission": "if(IsExit, Shares * Sum(C, BarsHeld), 0)"} if variant == "lifetime_sum"
             else {"allow_missing_bar": True})
    strategy = AdvancedStrategy(name="W", side="long", entry_setup="BarNum == 1", entry_time="next_open",
                                exit_rule="BarsHeld >= 3", qty_type="shares", quantity=1., bar_size="weekly", **extra)
    out = run_backtest([strategy], frame, 1000.0, dict(timeframe="1d", allocator_mode="realtest",
                       selector_mode="realtest", liquidate_on_end=True, qty_round_step=0, fee_model="commission",
                       core="rust"))
    rows = out if isinstance(out, list) else [out]
    fallback = next((row.get("core_fallback") for row in rows if row.get("core_fallback")), None)
    assert fallback and "weekly clocks" in fallback["reason"]
