"""Ordinary formula preparation on scheduled clocks, without a portfolio ledger."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.expression_preparation import prepare_expressions
from photontest.engine.source_clock import (
    build_scheduled_clock_plan,
    build_scheduled_source_intervals,
    resolve_scheduled_clocks,
)
from photontest.shared_cache import SharedDataCache
from photontest.expr_eval import ExpressionError


def _inputs(timeframes):
    windows = pd.DataFrame({
        "session_id": [20250106, 20250107],
        "start": pd.to_datetime(["2025-01-06 14:30Z", "2025-01-07 14:30Z"]),
        "end": pd.to_datetime(["2025-01-06 21:00Z", "2025-01-07 21:00Z"]),
    })
    labels = pd.date_range(windows.start[0], windows.end[0], freq="min", inclusive="right").append(
        pd.date_range(windows.start[1], windows.end[1], freq="min", inclusive="right")
    )
    values = np.arange(len(labels), dtype=float) + 100
    frame = pd.DataFrame({
        "O": values, "H": values + 1, "L": values - 1, "C": values, "V": 1.,
    }, index=pd.MultiIndex.from_product([labels, ["AAA"]], names=["date", "symbol"]))
    starts, ends = build_scheduled_source_intervals(
        labels, source_timeframe="1m", bar_label="end", trading_windows=windows
    )
    plans = {tf: build_scheduled_clock_plan(
        starts, ends, trading_windows=windows, timeframe=tf, periods_per_year=252
    ) for tf in set(timeframes)}
    context = SimpleNamespace(
        source_starts=starts, source_ends=ends, trading_windows=windows,
        calendar_timezone="America/New_York",
        metadata=SimpleNamespace(session_boundary_time=None, calendar="NYSE", source_timeframe="1m"),
        strategy_plans=tuple(plans[tf] for tf in timeframes),
    )
    return SharedDataCache.from_df(frame, dtype="float64"), context


def _market_matrices(prepared, timeframe):
    return [matrix[:, 0] for name, matrix in prepared.generated_matrices.items()
            if name.startswith(f"__strategy_clock_{timeframe}_")]


def _context_for_windows(windows, labels, timeframes, frame):
    starts, ends = build_scheduled_source_intervals(
        labels, source_timeframe="1m", bar_label="end", trading_windows=windows
    )
    plans = {tf: build_scheduled_clock_plan(
        starts, ends, trading_windows=windows, timeframe=tf, periods_per_year=252
    ) for tf in set(timeframes)}
    context = SimpleNamespace(
        source_starts=starts, source_ends=ends, trading_windows=windows,
        calendar_timezone="America/New_York",
        metadata=SimpleNamespace(session_boundary_time=None, calendar="NYSE", source_timeframe="1m"),
        strategy_plans=tuple(plans[tf] for tf in timeframes),
    )
    return SharedDataCache.from_df(frame, dtype="float64"), context


def _single_session_frame(labels, symbols=("AAA",)):
    rows = []
    for symbol_index, symbol in enumerate(symbols):
        for row, label in enumerate(labels):
            value = 100.0 + row + symbol_index * 1_000.0
            rows.append((label, symbol, value, value + 1.0, value - 1.0, value, 1.0))
    return pd.DataFrame(
        rows,
        columns=["date", "symbol", "O", "H", "L", "C", "V"],
    ).set_index(["date", "symbol"])


def _recursive_daily_inputs(offset_hours=0):
    ends = pd.DatetimeIndex([
        f"2025-01-{day:02d} {hour:02d}:00Z"
        for day in (6, 7, 8) for hour in (10, 11)
    ])
    ends = ends + pd.Timedelta(hours=offset_hours)
    starts = ends - pd.Timedelta(hours=1)
    windows = pd.DataFrame({
        "session_id": [20250106, 20250107, 20250108],
        "start": ends[::2] - pd.Timedelta(hours=1),
        "end": ends[1::2],
    })
    daily_closes = {
        "AAA": (100.0, 90.0, 110.0),
        "BBB": (50.0, 60.0, 55.0),
    }
    rows = []
    for symbol, closes in daily_closes.items():
        for day, close in enumerate(closes):
            for within_day, label in enumerate(ends[day * 2:day * 2 + 2]):
                value = close - 1.0 + within_day
                rows.append((label, symbol, value, value, value, value, 1.0))
    frame = pd.DataFrame(
        rows, columns=["date", "symbol", "O", "H", "L", "C", "V"],
    ).set_index(["date", "symbol"])
    plans = tuple(
        build_scheduled_clock_plan(
            starts, ends, trading_windows=windows, timeframe=timeframe,
            periods_per_year=252,
        )
        for timeframe in ("1h", "1d")
    )
    context = SimpleNamespace(
        source_starts=starts,
        source_ends=ends,
        trading_windows=windows,
        calendar_timezone="UTC",
        strategy_plans=plans,
        metadata=SimpleNamespace(
            calendar="declared", source_timeframe="1h", session_boundary_time=None,
        ),
    )
    return SharedDataCache.from_df(frame, dtype="float64"), context


def test_lagged_recursive_daily_data_runs_on_its_producer_clock_per_symbol():
    cache, context = _recursive_daily_inputs()
    strategies = [
        AdvancedStrategy(
            name=timeframe, side="long", decision_timeframe=timeframe,
            entry_setup="False", setup_score="Peak", exit_rule="False",
        )
        for timeframe in ("1h", "1d")
    ]

    prepared = prepare_expressions(
        strategies,
        {},
        cache,
        options={
            "timeframe": "1h",
            "data_definitions": {
                "Peak": {
                    "expression": "if(BarNum == 1 | C > Peak[1], C, Peak[1])",
                    "bar_size": "1d",
                }
            },
        },
        clock_context=context,
    )

    expected = np.array([
        [np.nan, np.nan],
        [100.0, 50.0],
        [100.0, 50.0],
        [100.0, 60.0],
        [100.0, 60.0],
        [110.0, 60.0],
    ])
    for strategy in prepared.strategies:
        np.testing.assert_allclose(
            prepared.generated_matrices[strategy.setup_score], expected, equal_nan=True,
        )


@pytest.mark.parametrize("volume, error", [
    (-1.0, "negative volume"),
    (np.finfo(np.float64).max, "non-finite volume"),
])
def test_generated_producer_cache_keeps_strict_ohlcv_validation(volume, error):
    cache, context = _recursive_daily_inputs()
    cache.V[:] = volume
    strategies = [
        AdvancedStrategy(
            name=timeframe, side="long", decision_timeframe=timeframe,
            entry_setup="False", setup_score="CloseDaily", exit_rule="False",
        )
        for timeframe in ("1h", "1d")
    ]
    with pytest.raises(ValueError, match=error):
        prepare_expressions(
            strategies, {}, cache,
            options={
                "timeframe": "1h",
                "data_definitions": {
                    "CloseDaily": {"expression": "C", "bar_size": "1d"},
                },
            },
            clock_context=context,
        )


def test_outer_offset_on_recursive_data_uses_each_consumer_clock():
    cache, context = _recursive_daily_inputs()
    strategies = [
        AdvancedStrategy(
            name=timeframe, side="long", decision_timeframe=timeframe,
            entry_setup="False", setup_score="Peak[1]", exit_rule="False",
        )
        for timeframe in ("1h", "1d")
    ]
    prepared = prepare_expressions(
        strategies,
        {},
        cache,
        options={
            "timeframe": "1h",
            "data_definitions": {
                "Peak": {
                    "expression": "if(BarNum == 1 | C > Peak[1], C, Peak[1])",
                    "bar_size": "1d",
                }
            },
        },
        clock_context=context,
    )

    hourly = prepared.generated_matrices[prepared.strategies[0].setup_score]
    daily = prepared.generated_matrices[prepared.strategies[1].setup_score]
    np.testing.assert_allclose(
        hourly,
        np.array([
            [np.nan, np.nan], [np.nan, np.nan], [100.0, 50.0],
            [100.0, 50.0], [100.0, 60.0], [100.0, 60.0],
        ]),
        equal_nan=True,
    )
    np.testing.assert_allclose(
        daily,
        np.array([
            [np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan],
            [100.0, 50.0], [100.0, 50.0], [100.0, 60.0],
        ]),
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "expression",
    ["Peak + 1", "Peak[0] + 1", "Peak[-1] + 1"],
)
def test_recursive_data_rejects_same_bar_and_forward_self_reference(expression):
    cache, context = _recursive_daily_inputs()
    strategy = AdvancedStrategy(
        name="invalid", side="long", decision_timeframe="1h",
        entry_setup="False", setup_score="Peak", exit_rule="False",
    )

    with pytest.raises(ValueError, match="cyclic Data|Same-bar self-reference"):
        prepare_expressions(
            [strategy],
            {},
            cache,
            options={
                "timeframe": "1h",
                "data_definitions": {
                    "Peak": {"expression": expression, "bar_size": "1d"},
                },
            },
            clock_context=SimpleNamespace(**{
                **vars(context), "strategy_plans": (context.strategy_plans[0],),
            }),
        )


def test_lagged_mutual_data_cycle_remains_invalid():
    cache, context = _recursive_daily_inputs()
    strategy = AdvancedStrategy(
        name="invalid", side="long", decision_timeframe="1h",
        entry_setup="False", setup_score="A", exit_rule="False",
    )

    with pytest.raises(ValueError, match="cyclic Data/Extern clock dependency"):
        prepare_expressions(
            [strategy],
            {},
            cache,
            options={
                "timeframe": "1h",
                "data_definitions": {
                    "A": {"expression": "B[1] + 1", "bar_size": "1d"},
                    "B": {"expression": "A[1] + 1", "bar_size": "1d"},
                },
            },
            clock_context=SimpleNamespace(**{
                **vars(context), "strategy_plans": (context.strategy_plans[0],),
            }),
        )


def test_hourly_and_daily_offsets_and_averages_use_their_own_bars():
    strategies = [AdvancedStrategy(
        name=tf, side="long", decision_timeframe=tf,
        entry_setup="move > 0", setup_score="MA(C, 2)", exit_rule="False",
    ) for tf in ("1h", "1d")]
    cache, context = _inputs(["1h", "1d"])
    prepared = prepare_expressions(
        strategies, {"move": "C - C[1]"}, cache,
        options={"timeframe": "1h"}, clock_context=context,
    )
    hourly = _market_matrices(prepared, "1h")
    daily = _market_matrices(prepared, "1d")
    assert any(values[119] == pytest.approx(189) for values in hourly)
    assert any(values[779] == pytest.approx(684) for values in daily)
    assert all(np.isnan(values[:59]).all() for values in hourly)
    assert all(np.isnan(values[:389]).all() for values in daily)
    assert prepared.strategy_clock_plan == context.strategy_plans


def test_calendar_variables_use_strategy_periods_and_exchange_local_time():
    cache, context = _inputs(["1h"])
    strategy = AdvancedStrategy(
        name="hourly", side="long", decision_timeframe="1h", entry_setup="False",
        setup_score="BarNum * 100000 + BarTime * 10 + BarsLeft", exit_rule="False",
    )
    prepared = prepare_expressions(
        [strategy], {}, cache, options={"timeframe": "1h"}, clock_context=context
    )
    values = prepared.generated_matrices[prepared.strategies[0].setup_score][:, 0]
    assert values[59] == 100000 + 1030 * 10 + 6
    assert values[389] == 700000 + 1600 * 10
    assert values[449] == 800000 + 1030 * 10 + 6


def test_repeated_formula_and_clock_share_one_generated_matrix():
    cache, context = _inputs(["1h", "1h"])
    strategies = [AdvancedStrategy(
        name=f"s{i}", side="long", decision_timeframe="1h", entry_setup="False",
        setup_score="C[1]", exit_rule="False",
    ) for i in range(2)]
    prepared = prepare_expressions(
        strategies, {}, cache, options={"timeframe": "1h"}, clock_context=context
    )
    assert len(_market_matrices(prepared, "1h")) == 2  # shared False and C[1]
    assert prepared.strategies[0].setup_score == prepared.strategies[1].setup_score


def test_unknown_formula_does_not_silently_become_all_nan():
    cache, context = _inputs(["1h"])
    strategy = AdvancedStrategy(
        name="bad", side="long", decision_timeframe="1h", entry_setup="UnknownInput > 0",
        exit_rule="False",
    )
    with pytest.raises(ValueError, match="unknowninput"):
        prepare_expressions(
            [strategy], {}, cache, options={"timeframe": "1h"}, clock_context=context
        )


def test_missing_middle_ohlcv_for_one_symbol_disables_only_that_decision():
    windows = pd.DataFrame({
        "session_id": [20250106],
        "start": pd.to_datetime(["2025-01-06 14:30Z"]),
        "end": pd.to_datetime(["2025-01-06 16:30Z"]),
    })
    labels = pd.date_range(windows.start[0], windows.end[0], freq="min", inclusive="right")
    rows = []
    missing_label = pd.Timestamp("2025-01-06 15:45Z")
    for symbol_index, symbol in enumerate(("AAA", "BBB")):
        for row, label in enumerate(labels):
            if symbol == "BBB" and label == missing_label:
                continue
            value = 100.0 + row + symbol_index * 1_000.0
            rows.append((label, symbol, value, value + 1.0, value - 1.0, value, 1.0))
    frame = pd.DataFrame(
        rows,
        columns=["date", "symbol", "O", "H", "L", "C", "V"],
    ).set_index(["date", "symbol"])
    cache, context = _context_for_windows(windows, labels, ["1h"], frame)
    strategy = AdvancedStrategy(
        name="missing-middle", side="long", decision_timeframe="1h",
        entry_setup="True", exit_rule="False",
    )

    prepared = prepare_expressions(
        [strategy], {}, cache, options={"timeframe": "1h"}, clock_context=context
    )
    decision = prepared.generated_matrices["__strategy_clock_decision_1h"]
    close_rows = [
        int(np.flatnonzero(context.source_ends == end)[0])
        for end in context.strategy_plans[0].scheduled_period_ends
    ]

    assert decision[close_rows[0], :].tolist() == [True, True]
    assert decision[close_rows[1], :].tolist() == [True, False]


def test_short_nyse_half_day_calendar_context_uses_actual_session_end():
    windows = pd.DataFrame({
        "session_id": [20251128],
        "start": pd.to_datetime(["2025-11-28 14:30Z"]),
        "end": pd.to_datetime(["2025-11-28 18:00Z"]),
    })
    labels = pd.date_range(windows.start[0], windows.end[0], freq="min", inclusive="right")
    frame = _single_session_frame(labels)
    cache, context = _context_for_windows(windows, labels, ["1h"], frame)
    strategy = AdvancedStrategy(
        name="half-day", side="long", decision_timeframe="1h",
        entry_setup="False", setup_score="BarsLeft * 10 + EndOfDay", exit_rule="False",
    )

    prepared = prepare_expressions(
        [strategy], {}, cache, options={"timeframe": "1h"}, clock_context=context
    )
    values = prepared.generated_matrices[prepared.strategies[0].setup_score][:, 0]
    close_rows = [
        int(np.flatnonzero(context.source_ends == end)[0])
        for end in context.strategy_plans[0].scheduled_period_ends
    ]

    assert context.strategy_plans[0].scheduled_period_ends[-1] == pd.Timestamp("2025-11-28 18:00Z")
    assert values[close_rows].tolist() == [30.0, 20.0, 10.0, 1.0]
    assert np.isnan(values[:close_rows[0]]).all()


def test_direct_compile_requires_prepared_clock_matrices():
    windows = pd.DataFrame({
        "session_id": [20250106],
        "start": pd.to_datetime(["2025-01-06 14:30Z"]),
        "end": pd.to_datetime(["2025-01-06 16:30Z"]),
    })
    labels = pd.date_range(windows.start[0], windows.end[0], freq="min", inclusive="right")
    frame = _single_session_frame(labels)
    cache, context = _context_for_windows(windows, labels, ["1h"], frame)
    strategy = AdvancedStrategy(
        name="prepared", side="long", decision_timeframe="1h",
        entry_setup="False", exit_rule="False",
    )
    prepared = prepare_expressions(
        [strategy], {}, cache, options={"timeframe": "1h"}, clock_context=context
    )

    with pytest.raises(ExpressionError, match="__strategy_clock_decision_1h"):
        compile_portfolio(
            list(prepared.strategies),
            {name: getattr(cache, name) for name in "OHLCV"},
            {"timeframe": "1h"},
            10_000.0,
            dates=cache.all_dates,
            symbols=cache.symbols,
            strategy_clock_plans=prepared.strategy_clock_plan,
        )


def test_future_price_changes_do_not_change_earlier_prepared_values():
    cache, context = _inputs(["1h"])
    strategy = AdvancedStrategy(
        name="causal", side="long", decision_timeframe="1h",
        entry_setup="C > C[1]", setup_score="MA(C, 2)", exit_rule="False",
    )
    before = prepare_expressions(
        [strategy], {}, cache, options={"timeframe": "1h"}, clock_context=context
    )
    # Change prices after the second completed hour, keeping the same schedule.
    import copy
    changed = copy.copy(cache)
    for field in "OHLC":
        values = getattr(cache, field).copy()
        values[120:] += 10_000
        setattr(changed, field, values)
    after = prepare_expressions(
        [strategy], {}, changed, options={"timeframe": "1h"}, clock_context=context
    )
    for name, values in before.generated_matrices.items():
        np.testing.assert_array_equal(values[:120], after.generated_matrices[name][:120])
    key = before.strategies[0].setup_score
    assert before.generated_matrices[key][-1, 0] != after.generated_matrices[key][-1, 0]


def test_file_end_is_not_a_calendar_week_or_month_end():
    labels = pd.date_range("2025-01-07 14:31Z", "2025-01-07 21:00Z", freq="min")
    frame = _single_session_frame(labels)
    frame.attrs.update(timeframe="1m", bar_label="end")
    strategy = AdvancedStrategy(
        name="calendar-end", side="long", decision_timeframe="1h",
        entry_setup="False", exit_rule="False",
        setup_score="EndOfWeek + EndOfMonth + EndOfQuarter + EndOfYear",
    )
    options = {"timeframe": "1h", "calendar": "NYSE"}
    context = resolve_scheduled_clocks(frame, options=options, strategies=[strategy])
    prepared = prepare_expressions(
        [strategy], {}, SharedDataCache.from_df(frame, dtype="float64"),
        options=options, clock_context=context,
    )
    values = prepared.generated_matrices[prepared.strategies[0].setup_score][:, 0]
    assert values[-1] == 0


@pytest.mark.filterwarnings("error:Unknown timeframe")
def test_daily_calendar_source_prepares_weekly_offsets_without_intraday_expansion():
    # Jan 9 and Jan 20 were XNYS closures. The first two weeks are complete;
    # the supplied third week ends on Wednesday and cannot publish a new value.
    labels = pd.to_datetime([
        "2025-01-06", "2025-01-07", "2025-01-08", "2025-01-10",
        "2025-01-13", "2025-01-14", "2025-01-15", "2025-01-16", "2025-01-17",
        "2025-01-21", "2025-01-22",
    ], utc=True)
    close = np.arange(len(labels), dtype=float) + 100
    frame = pd.DataFrame(
        {"O": close, "H": close + 1, "L": close - 1, "C": close, "V": 10.},
        index=pd.MultiIndex.from_product([labels, ["AAA"]], names=["date", "symbol"]),
    )
    frame.attrs.update(timeframe="1d", calendar="XNYS")
    strategies = [AdvancedStrategy(
        name="weekly", side="long", decision_timeframe="1w",
        entry_setup="False", setup_score="C[1]", exit_rule="False",
    )]
    context = resolve_scheduled_clocks(frame, options={"timeframe": "1w"}, strategies=strategies)
    cache = SharedDataCache.from_df(frame)
    prepared = prepare_expressions(
        strategies, {}, cache, options={"timeframe": "1w"}, clock_context=context,
    )

    assert len(context.source_starts) == len(labels)
    values = prepared.generated_matrices[prepared.strategies[0].setup_score][:, 0]
    assert np.isnan(values[:8]).all()
    np.testing.assert_array_equal(values[8:], [103., 103., 103.])
    decisions = prepared.generated_matrices["__strategy_clock_decision_1w"][:, 0]
    np.testing.assert_array_equal(np.flatnonzero(decisions), [3, 8])


@pytest.mark.parametrize("reference", ["Extern(leader)", "Extern(@leader, Shares == 0)", "Extern(@Combined, Equity) > 0"])
def test_runtime_extern_remains_runtime_while_ordinary_market_terms_are_prepared(reference):
    from photontest.expr_parser import parse_expression
    from photontest.expr_ast import FuncCall, ast_to_string, walk

    cache, context = _inputs(["1h", "1h"])
    strategies = [
        AdvancedStrategy(name="leader", side="long", decision_timeframe="1h",
                         entry_setup="False", exit_rule="False"),
        AdvancedStrategy(name="follower", side="long", decision_timeframe="1h",
                         entry_setup=f"({reference}) & (C > C[1])", exit_rule="False"),
    ]
    prepared = prepare_expressions(strategies, {}, cache, options={"timeframe": "1h"},
                                   clock_context=context)
    calls = [node for node in walk(parse_expression(prepared.strategies[1].entry_setup))
             if isinstance(node, FuncCall) and node.name.lower() == "extern"]
    original = next(node for node in walk(parse_expression(reference))
                    if isinstance(node, FuncCall) and node.name.lower() == "extern")
    assert len(calls) == 1
    assert ast_to_string(calls[0]) == ast_to_string(original)
    # the first hourly decision (bar 59) compares with a missing C[1], so it is missing
    # (native w3_expr/cmp_nan); the second (bar 119) is true
    assert any(values[119] == 1 and np.isnan(values[:119]).all()
               for values in _market_matrices(prepared, "1h"))


def test_symbol_extern_still_prepares_on_the_strategy_clock():
    cache, context = _inputs(["1h"])
    strategy = AdvancedStrategy(name="symbol", side="long", decision_timeframe="1h",
                                entry_setup="False", setup_score="Extern($AAA, C[1])",
                                exit_rule="False")
    prepared = prepare_expressions([strategy], {}, cache, options={"timeframe": "1h"},
                                   clock_context=context)
    values = prepared.generated_matrices[prepared.strategies[0].setup_score][:, 0]
    assert np.isnan(values[:119]).all()
    assert values[119] == 159


def test_recursive_data_initializes_at_each_symbols_first_producer_bar():
    cache, context = _recursive_daily_inputs()
    # BBB lists one session after AAA; its first Data bar must still be BarNum=1.
    for field in ('O', 'H', 'L', 'C', 'V'):
        getattr(cache, field)[:2, 1] = np.nan
    strategies = [AdvancedStrategy(
        name=tf, side='long', decision_timeframe=tf,
        entry_setup='False', setup_score='Peak', exit_rule='False',
    ) for tf in ('1h', '1d')]
    prepared = prepare_expressions(strategies, {}, cache, options={
        'timeframe': '1h',
        'data_definitions': {'Peak': {
            'expression': 'if(BarNum == 1 | C > Peak[1], C, Peak[1])',
            'bar_size': '1d',
        }},
    }, clock_context=context)
    for strategy in prepared.strategies:
        values = prepared.generated_matrices[strategy.setup_score]
        np.testing.assert_allclose(values[:, 1], [np.nan, np.nan, np.nan, 60, 60, 60], equal_nan=True)
        np.testing.assert_allclose(values[:, 0], [np.nan, 100, 100, 100, 100, 110], equal_nan=True)


def test_clocked_data_substitutes_global_parameters_before_preparation():
    cache, context = _recursive_daily_inputs()
    strategies = [AdvancedStrategy(
        name=tf, side='long', decision_timeframe=tf,
        entry_setup='False', setup_score='Scaled', exit_rule='False',
    ) for tf in ('1h', '1d')]
    prepared = prepare_expressions(strategies, {}, cache, options={
        'timeframe': '1h', 'parameters': {'Scale': 2},
        'data_definitions': {'Scaled': {'expression': 'C * Scale', 'bar_size': '1d'}},
    }, clock_context=context)
    for strategy in prepared.strategies:
        values = prepared.generated_matrices[strategy.setup_score]
        np.testing.assert_allclose(values[:, 0], [np.nan, 200, 200, 180, 180, 220], equal_nan=True)


def test_constant_data_lookback_is_folded_before_indicator_lowering():
    cache, context = _recursive_daily_inputs()
    strategy = AdvancedStrategy(
        name="constant_lookback",
        side="long",
        decision_timeframe="1h",
        entry_setup="False",
        setup_score="Highest(H, effective_lookback)",
        exit_rule="False",
    )
    context = SimpleNamespace(**{
        **vars(context),
        "strategy_plans": (context.strategy_plans[0],),
    })

    prepared = prepare_expressions(
        [strategy],
        {},
        cache,
        options={
            "timeframe": "1h",
            "data_definitions": {
                "base_lookback": {"expression": "2", "bar_size": "1d"},
                "effective_lookback": {
                    "expression": "base_lookback + 1",
                    "bar_size": "1d",
                },
            },
        },
        clock_context=context,
    )

    name = prepared.strategies[0].setup_score
    values = prepared.generated_matrices[name]
    assert values.shape == cache.C.shape
    assert np.isfinite(values[1:, :]).any()


@pytest.mark.parametrize("offset_hours", [0, 13])
def test_external_values_use_producer_dates_and_completed_visibility(tmp_path, offset_hours):
    # Offset 13 closes Daily bars at the following midnight. DVF dates still
    # identify their owning session, and values become visible only at close.
    cache, context = _recursive_daily_inputs(offset_hours)
    values_file = tmp_path / "steps.csv"
    values_file.write_text("Date,Symbol,Step\n2025-01-06,AAA,0.1\n2025-01-07,AAA,0.5\n2025-01-07,BBB,2\n")
    strategies = [AdvancedStrategy(
        name=tf, side="long", decision_timeframe=tf,
        entry_setup="False", setup_score="Step", exit_rule="False",
    ) for tf in ("1h", "1d")]
    prepared = prepare_expressions(strategies, {}, cache, options={
        "timeframe": "1h", "data_definitions": {"Step": {
            "expression": "#DataValueFile #DVFAlign #DVFFill", "bar_size": "1d",
            "value_file": str(values_file),
        }},
    }, clock_context=context)
    for strategy in prepared.strategies:
        values = prepared.generated_matrices[strategy.setup_score]
        np.testing.assert_allclose(values[:, 0], [np.nan, .1, .1, .5, .5, .5], equal_nan=True)
        np.testing.assert_allclose(values[:, 1], [np.nan, np.nan, np.nan, 2, 2, 2], equal_nan=True)


def test_library_introduced_parameter_is_bound_before_clock_preparation():
    cache, context = _inputs(['1h'])
    strategy = AdvancedStrategy(
        name='alias_parameter', side='long', decision_timeframe='1h',
        entry_setup='False', exit_rule='False', setup_score='Level',
    )
    prepared = prepare_expressions(
        [strategy], {'Level': 'C + Increment'}, cache,
        options={'timeframe': '1h', 'parameters': {'Increment': 7}},
        clock_context=context,
    )
    values = prepared.generated_matrices[prepared.strategies[0].setup_score]
    first_close = int(np.flatnonzero(context.strategy_plans[0].decision_mask)[0])
    assert values[first_close, 0] == cache.C[first_close, 0] + 7


def test_clock_preparation_preserves_order_and_position_aggregate_contexts():
    cache, context = _inputs(['1h'])
    strategy = AdvancedStrategy(
        name='scoped_alias', side='long', decision_timeframe='1h',
        entry_setup='False', exit_rule='False', setup_skip='Exposure > 1',
    )
    prepared = prepare_expressions(
        [strategy], {'Exposure': 'if(UseOrders, OrderSum(Side * FillFraction), PositionSum(Side * FillFraction))'}, cache,
        options={'timeframe': '1h', 'parameters': {'UseOrders': 1}},
        clock_context=context,
    )
    expression = prepared.strategies[0].setup_skip.lower()
    assert 'ordersum' in expression and 'positionsum' in expression
    assert 'fillfraction' in expression
    assert 'useorders' not in expression


@pytest.mark.parametrize('expression', ['ma_dollar_5_avail', 'highest_H_30_avail', 'lowest_C_180_avail'])
def test_available_bar_indicator_alias_is_evaluated_on_its_clock(expression):
    cache, context = _inputs(['1h'])
    strategy = AdvancedStrategy(
        name='available', side='long', decision_timeframe='1h',
        entry_setup='False', exit_rule='False', setup_score=expression,
    )
    prepared = prepare_expressions([strategy], {}, cache,
        options={'timeframe': '1h'}, clock_context=context)
    values = prepared.generated_matrices[prepared.strategies[0].setup_score]
    first = int(np.flatnonzero(context.strategy_plans[0].decision_mask)[0])
    expected = cache.C[first, 0]
    if expression.startswith('highest'):
        expected = cache.H[first, 0]
    if expression.startswith('ma_dollar'):
        expected *= first + 1  # hourly volume sums the minute bars
    assert values[first, 0] == expected


def test_imported_bar_num_alias_uses_producer_clock():
    cache, context = _inputs(['1h'])
    strategy = AdvancedStrategy(
        name='bar_number', side='long', decision_timeframe='1h',
        entry_setup='False', exit_rule='False', setup_score='bar_num',
    )
    prepared = prepare_expressions([strategy], {}, cache,
        options={'timeframe': '1h'}, clock_context=context)
    values = prepared.generated_matrices[prepared.strategies[0].setup_score]
    closes = np.flatnonzero(context.strategy_plans[0].decision_mask)
    assert values[closes[:2], 0].tolist() == [1, 2]


def test_derived_daily_dates_name_session_without_shifting_hourly_clock():
    from photontest.engine.expression_preparation import _first_observed_bar_context
    from photontest.engine.run import run_backtest

    labels = pd.date_range('2025-01-31', periods=72, freq='h')
    frame = _single_session_frame(labels)
    frame.attrs.update(timeframe='1h', bar_label='start')
    daily = AdvancedStrategy(
        name='daily-date', side='long', decision_timeframe='1d',
        qty_type='shares', quantity=1, max_positions=1,
        entry_setup='BarDate == 20250131 and DateMonth == 1 and Day == 31 and DayOfWeek == 5',
        entry_time='next_open', exit_rule='False',
    )
    hourly = AdvancedStrategy(name='hour-control', side='long', decision_timeframe='1h',
                              entry_setup='False', exit_rule='False')
    options = {'timeframe': '1h', 'market': 'crypto', 'bars_per_session': 24,
               'trading_days_per_year': 365, 'liquidate_on_end': True,
               'qty_round_step': 0}
    context = resolve_scheduled_clocks(frame, options=options, strategies=[daily, hourly])
    daily_plan, hourly_plan = context.strategy_plans
    assert daily_plan.scheduled_period_ends[0] == pd.Timestamp('2025-02-01')
    daily.setup_score = daily.entry_setup
    prepared = prepare_expressions([daily, hourly], {}, SharedDataCache.from_df(frame),
                                   options=options, clock_context=context)
    signal = prepared.generated_matrices[prepared.strategies[0].setup_score]
    assert signal[23, 0]
    assert not signal[47, 0]
    hour_fields = _first_observed_bar_context(hourly_plan, context)
    assert hour_fields['BarDate'][23] == 20250201
    assert hour_fields['BarTime'][23] == 0
    assert hour_fields['BarDate'][24] == 20250201
    assert hour_fields['BarTime'][24] == 100
    result = run_backtest(daily, frame, 100000, options)
    assert len(result['trades']) == 1
    assert result['trades'][0]['entry_date'] == 24
    assert pd.Timestamp(result['trades'][0]['entry_timestamp']) == labels[24]


def test_declared_daily_calendar_dates_name_owning_midnight_session():
    cache, context = _recursive_daily_inputs(offset_hours=13)
    strategies = [AdvancedStrategy(
        name=tf, side="long", decision_timeframe=tf, entry_setup="False",
        setup_score="BarDate", exit_rule="False",
    ) for tf in ("1h", "1d")]
    prepared = prepare_expressions(strategies, {}, cache,
        options={"timeframe": "1h"}, clock_context=context)
    hourly = prepared.generated_matrices[prepared.strategies[0].setup_score][:, 0]
    daily = prepared.generated_matrices[prepared.strategies[1].setup_score][:, 0]
    assert hourly.tolist() == [20250106, 20250107, 20250107, 20250108, 20250108, 20250109]
    np.testing.assert_allclose(daily, [np.nan, 20250106, 20250106, 20250107, 20250107, 20250108], equal_nan=True)
