"""Native N6 offset contracts, with declared complete sessions."""
import hashlib
import mmap
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.expression_preparation import prepare_expressions
from photontest.engine.source_clock import build_scheduled_clock_plan
from photontest.engine.strategy_clock import ClockRows
from photontest.shared_cache import SharedDataCache


def _prepare(expression, definitions=None, library=None, future=303.0, field="quantity_expr", observed=False, return_prepared=False):
    ends = pd.DatetimeIndex([
        f"2025-01-{day:02d} {hour:02d}:00Z"
        for day in (6, 7, 8) for hour in (9, 10, 11)
    ])
    starts = ends - pd.Timedelta(hours=1)
    windows = pd.DataFrame({
        "start": ends[::3] - pd.Timedelta(hours=1),
        "end": ends[2::3],
        "session_id": [20250106, 20250107, 20250108],
    })
    closes = np.array([101,102,103,201,202,203,301,302,future], float)
    frame = pd.DataFrame(
        {key: closes.copy() for key in "OHLCV"},
        index=pd.MultiIndex.from_product([ends, ["SYNTH"]], names=["date","symbol"]),
    )
    plan = build_scheduled_clock_plan(
        starts, ends, trading_windows=windows, timeframe="1h", periods_per_year=252,
    )
    context = SimpleNamespace(
        source_starts=starts, source_ends=ends, trading_windows=windows,
        calendar_timezone="UTC", test_plan=plan, strategy_plans=(plan,),
        metadata=SimpleNamespace(calendar=None if observed else "declared", source_timeframe="1h", session_boundary_time=None),
    )
    strategy = AdvancedStrategy(
        name="N6", decision_timeframe="1h", entry_setup="False",
        side="long", exit_rule="False", **{field:expression},
    )
    prepared = prepare_expressions(
        strategy, library or {}, SharedDataCache.from_df(frame, dtype="float64"),
        options={"timeframe":"1h", "data_definitions": definitions or {}},
        clock_context=context,
    )
    name = getattr(prepared.strategies[0], field)
    return prepared if return_prepared else prepared.generated_matrices[name][:,0]


DATA = {
    "CoarseNow": {"expression":"C", "bar_size":"1d"},
    "CoarsePrev": {"expression":"C[1]", "bar_size":"1d"},
}


def test_completed_daily_data_uses_compact_rows_on_hourly_source():
    ends = pd.DatetimeIndex([
        f"2025-01-{day:02d} {hour:02d}:00Z"
        for day in (6, 7, 8) for hour in range(1, 9)
    ])
    starts = ends - pd.Timedelta(hours=1)
    windows = pd.DataFrame({
        "start": starts[::8], "end": ends[7::8],
        "session_id": [20250106, 20250107, 20250108],
    })
    closes = np.repeat([100.0, 200.0, 300.0], 8)
    symbols = [f"SYNTH{index}" for index in range(4)]
    frame = pd.DataFrame(
        {key: np.repeat(closes, len(symbols)) for key in "OHLCV"},
        index=pd.MultiIndex.from_product([ends, symbols], names=["date", "symbol"]),
    )
    plan = build_scheduled_clock_plan(
        starts, ends, trading_windows=windows, timeframe="1h", periods_per_year=252,
    )
    context = SimpleNamespace(
        source_starts=starts, source_ends=ends, trading_windows=windows,
        calendar_timezone="UTC", strategy_plans=(plan,),
        metadata=SimpleNamespace(calendar="declared", source_timeframe="1h", session_boundary_time=None),
    )
    strategy = AdvancedStrategy(
        name="Clock", decision_timeframe="1h", side="long",
        entry_setup="False", exit_rule="False", quantity_expr="CoarseNow",
    )
    prepared = prepare_expressions(
        strategy, {}, SharedDataCache.from_df(frame, dtype="float64"),
        options={"timeframe": "1h", "data_definitions": DATA}, clock_context=context,
    )
    compact_values = [
        value for value in prepared.generated_matrices.values()
        if isinstance(value, ClockRows)
    ]
    assert compact_values
    values = compact_values[0]
    assert values.nbytes < values.dense().nbytes / 2
    np.testing.assert_array_equal(
        values[:, 0],
        np.r_[np.full(7, np.nan), 100.0, np.full(7, 100.0), 200.0,
              np.full(7, 200.0), 300.0],
    )

    from photontest.engine.run import run_backtest

    frame.attrs.update(timeframe="1h", bar_label="end")
    result = run_backtest(
        AdvancedStrategy(
            name="Clock", decision_timeframe="1h", side="long",
            entry_setup="CoarseNow == 100", exit_rule="False",
            entry_time="next_open", quantity=1, qty_type="shares", max_positions=1,
        ),
        frame,
        options={"timeframe": "1h", "data_definitions": DATA, "liquidate_on_end": True},
    )
    assert len(result["trades"]) == 1
    assert result["trades"][0]["entry_price"] == 200.0


def test_named_data_outer_offset_counts_caller_bars():
    current = _prepare("CoarseNow", DATA)
    shifted = _prepare("CoarseNow[1]", DATA)
    previous = _prepare("CoarsePrev", DATA)
    np.testing.assert_allclose(current[6:9], [203,203,303])
    np.testing.assert_allclose(shifted[6:9], [203,203,203])
    np.testing.assert_allclose(previous[6:9], [103,103,203])


def test_extern_outer_offset_counts_producer_bars():
    inside = _prepare("Extern(~Daily, C[1])")
    outside = _prepare("Extern(~Daily, C)[1]")
    np.testing.assert_allclose(inside, outside, equal_nan=True)
    np.testing.assert_allclose(outside[6:9], [103,103,203])


def test_data_dependencies_keep_producer_boundaries():
    definitions = {**DATA, "HourLag": {"expression":"CoarseNow[1]", "bar_size":"1h"}}
    np.testing.assert_allclose(
        _prepare("HourLag", definitions)[6:9], [203,203,203],
    )


def test_same_clock_data_dependency_stays_on_producer_grid():
    prepared = _prepare("Outer", {
        "Inner": {"expression": "C", "bar_size": "1d"},
        "Outer": {"expression": "Inner + 1", "bar_size": "1d"},
    }, return_prepared=True)
    values = prepared.generated_matrices[prepared.strategies[0].quantity_expr][:, 0]
    np.testing.assert_allclose(values[6:9], [204, 204, 304])
    inner = "__strategy_clock_1d_" + hashlib.sha256(b"1d\0data\0inner").hexdigest()[:12]
    assert inner not in prepared.generated_matrices


@pytest.mark.skipif(os.name != "posix", reason="large clock outputs use unnamed files on POSIX")
def test_preparation_uses_file_backing_for_large_clock_outputs(monkeypatch, tmp_path):
    from photontest.engine import expression_preparation

    monkeypatch.setattr(expression_preparation, "_CLOCK_SPILL_THRESHOLD_BYTES", 1)
    monkeypatch.setattr(expression_preparation, "_clock_scratch_dir", lambda _opts, _size: tmp_path)
    prepared = _prepare("C + 1", return_prepared=True)
    matrix = prepared.generated_matrices[prepared.strategies[0].quantity_expr]
    assert isinstance(matrix.base, mmap.mmap)
    np.testing.assert_allclose(matrix[6:9, 0], [302, 303, 304])


def test_library_keeps_caller_context_and_data_survives_alias():
    np.testing.assert_allclose(
        _prepare("Alias", DATA, {"Alias":"CoarseNow[1]"})[6:9], [203,203,203],
    )


def test_future_data_does_not_change_prior_published_values():
    original = _prepare("CoarseNow[1] + Extern(~Daily, C[1])", DATA)
    changed = _prepare("CoarseNow[1] + Extern(~Daily, C[1])", DATA, future=9999.)
    np.testing.assert_allclose(original[:8], changed[:8], equal_nan=True)


def test_cyclic_data_is_rejected():
    with pytest.raises(ValueError, match="cyclic Data"):
        _prepare("A", {
            "A":{"expression":"B + 1", "bar_size":"1d"},
            "B":{"expression":"A + 1", "bar_size":"1h"},
        })


def test_daily_data_runs_on_existing_daily_path():
    from photontest.engine.run import run_backtest
    dates = pd.date_range("2025-01-06", periods=4)
    values = [100.,101.,102.,103.]
    frame = pd.DataFrame(
        {key:values for key in "OHLCV"},
        index=pd.MultiIndex.from_product([dates,["SYNTH"]], names=["date","symbol"]),
    )
    result = run_backtest(
        AdvancedStrategy(name="Data", side="long", entry_setup="Previous == 100",
                         exit_rule="False", quantity=1, qty_type="shares"),
        frame, options={"data_definitions":{
            "Previous":{"expression":"C[1]", "bar_size":"1d"}},
            "liquidate_on_end":True},
    )
    assert len(result["trades"]) == 1
    assert result["trades"][0]["entry_price"] == 102.


def test_hourly_identity_clock_keeps_data_producer_context():
    from photontest.engine.run import run_backtest
    ends = pd.DatetimeIndex([f"2025-01-{day:02d} {hour:02d}:00"
                            for day in (6,7,8) for hour in (9,10)])
    values = [100.,100.,101.,102.,103.,104.]
    frame = pd.DataFrame(
        {key:values for key in "OHLCV"},
        index=pd.MultiIndex.from_product([ends,["SYNTH"]], names=["date","symbol"]),
    )
    frame.attrs.update(timeframe="1h",bar_label="end")
    result = run_backtest(
        AdvancedStrategy(name="Data", side="long", decision_timeframe="1h",
                         entry_setup="CoarseNow == 100", exit_rule="False",
                         entry_time="next_open", quantity=1, qty_type="shares", max_positions=1),
        # two declared bars per day: day 6's Daily data completes at its own last bar (D17 Q6)
        frame, options={"timeframe":"1h", "bars_per_session":2, "data_definitions":DATA, "liquidate_on_end":True},
    )
    assert len(result["trades"]) == 1
    trade = result["trades"][0]
    assert trade["entry_price"] == 101.
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 08:00")


def test_indicator_on_named_data_uses_caller_history():
    np.testing.assert_allclose(
        _prepare("MA(CoarseNow, 2)", DATA)[6:9], [203,203,253],
    )


def test_indicator_inside_data_uses_producer_history():
    definitions = {**DATA, "Mean": {"expression":"MA(C,2)", "bar_size":"1d"}}
    np.testing.assert_allclose(_prepare("Mean", definitions)[6:9], [153,153,253])


def test_highest_on_named_data_keeps_the_named_series():
    np.testing.assert_allclose(
        _prepare("Highest(CoarseNow, 2)", DATA)[6:9], [203,203,303],
    )


def test_data_calendar_constants_belong_to_producer():
    definitions = {"Annual": {"expression":"BarsPerYear", "bar_size":"1d"}}
    np.testing.assert_allclose(_prepare("Annual", definitions)[6:9], [252,252,252])



def test_daily_setup_freezes_prior_daily_filter_for_destination_session():
    values = _prepare("V < 500", field="daily_setup")
    np.testing.assert_array_equal(values, [False]*3 + [True]*3 + [False]*3)


@pytest.mark.parametrize(("expression", "expected"), [
    ("SessionMin", [60,120,180]*3),
    ("SessionBar", [1,2,3]*3),
    ("Hour", [9,10,11]*3),
    ("Minute", [0]*9),
    ("BarDateTime", [202501060900,202501061000,202501061100,
                     202501070900,202501071000,202501071100,
                     202501080900,202501081000,202501081100]),
])
def test_new_intraday_context_identifiers(expression, expected):
    np.testing.assert_array_equal(_prepare(expression), expected)


def test_daily_data_session_identifiers_are_zero():
    definitions = {"DailySession": {"expression":"SessionMin + SessionBar", "bar_size":"1d"}}
    np.testing.assert_array_equal(_prepare("DailySession", definitions)[6:9], [0,0,0])



def test_unwindowed_session_minutes_use_logical_day_not_first_observed_bar():
    np.testing.assert_array_equal(_prepare("SessionMin", observed=True), [540,600,660]*3)


def test_named_session_data_and_full_session_extern_keep_distinct_completed_views():
    ends = pd.DatetimeIndex([f'2025-01-{day:02d} {hour:02d}:{minute:02d}Z'
                             for day in (6, 7, 8) for hour, minute in
                             ((8,30), (9,0), (9,30), (10,0), (10,30), (11,0))])
    starts = ends - pd.Timedelta(minutes=30)
    prices = np.array([day*100+i for day in (1,2,3) for i in range(1,7)], float)
    frame = pd.DataFrame({key: prices.copy() for key in 'OHLCV'},
                         index=pd.MultiIndex.from_product([ends, ['SYNTH']], names=['date','symbol']))
    full = pd.DataFrame({'start': starts[::6], 'end': ends[5::6],
                         'session_id': [20250106,20250107,20250108]})
    early = full.copy()
    early['end'] = ends[2::6]
    plans = tuple(build_scheduled_clock_plan(starts, ends, trading_windows=window,
                                            timeframe='1d', periods_per_year=252)
                  for window in (early, full))
    context = SimpleNamespace(source_starts=starts, source_ends=ends, trading_windows=full,
                              calendar_timezone='UTC', strategy_plans=plans,
                              strategy_windows=(early,full),
                              metadata=SimpleNamespace(calendar='declared', source_timeframe='30m', session_boundary_time=None))
    strategies = [SimpleNamespace(**vars(AdvancedStrategy(name=name, side='long', decision_timeframe='1d',
                    entry_setup='False', exit_rule='False', quantity_expr='Coarse + Extern(~Daily,C)')))
                  for name in ('early','full')]
    strategies[0].session = 'early'
    prepared = prepare_expressions(strategies, {}, SharedDataCache.from_df(frame, dtype='float64'),
                                   options={'timeframe':'30m', 'data_definitions':{'Coarse':{'expression':'C','bar_size':'1d'}}},
                                   clock_context=context)
    early_values = prepared.generated_matrices[prepared.strategies[0].quantity_expr][:,0]
    full_values = prepared.generated_matrices[prepared.strategies[1].quantity_expr][:,0]
    # At Jan7 early close: local203 + previous completed full106; no native future206.
    assert early_values[8] == 309
    assert full_values[8] == 212
    assert full_values[11] == 412
