"""The Rust lowering's producer plan (photontest/engine/rust/producer_plan.py) against [PY]'s clock preparation.

With expression clock bindings (a Data item, a timeframe Extern), [PY] rewrites every base-clock strategy field
onto producer requests (expression_preparation._prepare_strategy_clock_expressions). The plan runs that rewrite with
[PY]'s own helpers; its closures (bind_contexts, register) are mirrored, so the first test compares the rewritten
fields and Library with [PY]'s own pass, name for name. The others compare values and trades exactly (==, NaN equals
NaN): the published requests, and backtests whose levels are set on rows where the symbol has no bar.
"""
import re

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from tests.rust_core_codex_g7_cases import CASES, exact, wave
from tests.test_rust_core_same_clock_data import AVAILABILITY, gappy_panel

pytest.importorskip("photon_rust_core")

RT = {"allocator_mode": "realtest", "liquidate_on_end": True, "rt_execution_warmup": False}


def S(**fields):
    base = dict(name="P", side="long", exit_rule="bars_held >= 2", qty_type="percent", quantity=0.2, max_positions=3)
    return AdvancedStrategy(**{**base, **fields})


DATA = {"Lookback": {"expression": "4", "bar_size": "1d"}, "Ratio": {"expression": "1.11", "bar_size": "1d"},
        "Top": {"expression": "Highest(H,Min(BarNum,Lookback))", "bar_size": "1d"},
        "Pump": {"expression": "highest(H, rt_min(bar_num, Lookback)) / lowest(L, rt_min(bar_num, Lookback)) > Ratio",
                 "bar_size": "1d"},
        "Ath": {"expression": "if(bar_num == 1 or C > Ath[1], C, Ath[1])", "bar_size": "1d"},
        "Margin": {"expression": "1.05", "bar_size": "1d"}}
# More shapes than the G7 cases: aliases behind scalar Data counts, a recursive Data item, Library aliases, runtime
# parts, source-phase exits, EntrySkipEachBar, trackers and timeframe Externs on an hourly test.
PLAN_CASES = {
    **{name: (frame, strategies, options) for name, (frame, strategies, options) in CASES.items()},
    "pump_alias": (wave, [S(entry_setup="not Pump and C > Ath[1] - 5 and Top[1] > 0", setup_score="Top - C",
                            exit_stop="L[1] * 0.99", exit_limit="FillPrice * Margin")],
                   {**RT, "data_definitions": DATA}),
    "library_runtime": (wave, [S(entry_setup="Gate", entry_skip="IsNaN(Top)",
                                 strategy_score="Top", exit_stop="MA(C,4) * 0.97", exit_stop_time="this_close")],
                        {**RT, "library": {"Gate": "C > O and Top > 0", "Wide": "Top * 2"},
                         "data_definitions": DATA}),
    "tracker": (wave, [S(entry_setup="C > O"), S(name="T", entry_setup="Extern(~Daily, C) > 0", is_tracker=True)],
                dict(RT)),
    "hourly_daily_data": (lambda: gappy_panel("1h"),
                          [S(entry_setup="C > DayTop[1] - 3 and Extern(~Daily, C) > 0", entry_skip="IsNaN(DayTop)",
                             entry_skip_each_bar=True, exit_stop="L[1] * 0.99")],
                          {**RT, "timeframe": "1h", "data_definitions": {
                              "DayTop": {"expression": "Highest(H,3)", "bar_size": "1d"}}}),
    "hourly_daily_setup": (lambda: gappy_panel("1h"), [S(entry_setup="C > O", daily_setup="C > MA(C,3)")],
                           {**RT, "timeframe": "1h"}),
}


def _plan_inputs(frame, strategies, options):
    from photontest.engine.rust.lower import canonical_clock, strategy_clock
    from photontest.engine.source_clock import resolve_scheduled_clocks
    from photontest.timeframe import resolve_timeframe_options

    options = resolve_timeframe_options(dict(options), frame)
    timeframe = options.get("timeframe", "1d")
    context = resolve_scheduled_clocks(frame, options=options, strategies=list(strategies)) if timeframe != "1d" \
        else None
    on_base = [canonical_clock(strategy_clock(strategy)) in ("", canonical_clock(timeframe))
               for strategy in strategies]
    return options, context, on_base


@pytest.mark.parametrize("name", list(PLAN_CASES))
def test_plan_matches_python_preparation(name):
    from photontest.dsl_field_contract import get_preparable_expression_fields
    from photontest.engine.expression_preparation import _prepare_strategy_clock_expressions
    from photontest.engine.rust.producer_plan import build_plan
    from photontest.expr_ast import ast_to_string
    from photontest.shared_cache import SharedDataCache

    frame_fn, strategies, options = PLAN_CASES[name]
    frame = frame_fn()
    options, context, on_base = _plan_inputs(frame, strategies, options)
    library = dict(options.get("library") or {})
    rewritten, *_rest, python_library = _prepare_strategy_clock_expressions(
        list(strategies), library, SharedDataCache.from_df(frame), options, context)
    plan = build_plan(list(strategies), library, options, on_base=on_base, scheduled=context is not None,
                      first_observed=context is not None and not context.metadata.calendar,
                      test_key=options.get("timeframe", "1d") if context is not None else "daily")
    if plan is None and context is not None:
        # a clock context without a binding (mixed decision clocks): the lowering keeps its own clock path there
        from photontest.engine.source_clock import has_expression_clock_bindings
        assert not has_expression_clock_bindings(list(strategies), {**options, "library": library})
        return
    for index, (strategy, ours) in enumerate(zip(strategies, plan.fields if plan else [None] * len(strategies))):
        if not on_base[index]:
            continue
        for field in get_preparable_expression_fields():
            expected = getattr(rewritten[index], field, None)
            actual = ast_to_string(ours[field]) if ours and field in ours else getattr(strategy, field, None)
            if field == "daily_setup" and actual:
                actual += "_prior_session"  # [PY]'s gate over the same Daily request
            assert (expected or None) == (actual or None), (field, expected, actual)
    assert dict(python_library) == {**library, **(plan.library if plan else {})}


def _published(strategies, frame, options, timeframe):
    """[PY]'s published requests (its generated matrices) and the Rust core's published request nodes."""
    import photon_rust_core
    from photontest.engine.rust import spec as rust_spec
    from photontest.engine.rust.lower import lower

    captured = {}

    class Stop(Exception):
        pass

    def sink(values):
        captured.update(mats=values["mats"], dates=pd.DatetimeIndex(values["portfolio"].bar_dates),
                        symbols=list(values["portfolio"].symbols))
        raise Stop

    with pytest.raises(Stop):
        run_backtest(strategies, frame.copy(deep=True), 100_000.,
                     {**options, "core": "python", "_setup_locals_sink": sink, "timeframe": timeframe})
    mats = {name.lower(): value for name, value in captured["mats"].items()}
    program = lower(strategies, options.get("library") or {}, data_definitions=options.get("data_definitions"),
                    base_timeframe=timeframe, options=options)
    assert not program.refusals, dict(program.refusals)
    names = [name for name in program.requests if name in mats]
    assert names
    reference = [np.asarray(mats[name], dtype=np.float64) for name in names]
    rows, symbols = reference[0].shape
    fields = [np.ascontiguousarray(np.asarray(mats[f.lower()]).T, dtype=np.float64).ravel() for f in "OHLCV"]
    times = np.tile(captured["dates"].as_unit("ns").asi8 // 1_000_000, symbols)
    rust_spec._CORE_CALLED = True
    columns = photon_rust_core.evaluate(program.to_json(), [program.requests[name] for name in names],
                                        np.arange(symbols + 1, dtype=np.int64) * rows, times, *fields,
                                        3_600_000 if timeframe == "1h" else 86_400_000,
                                        symbol_names=captured["symbols"], extra_columns={})
    return {name: (expected.T.ravel(), np.asarray(column)) for name, expected, column in zip(names, reference, columns)}


@pytest.mark.parametrize("timeframe", ["1d", "1h"])
@pytest.mark.parametrize("availability", AVAILABILITY)
def test_published_requests_are_exact(timeframe, availability):
    # prepared Highest/Lowest, ROC, ATR and ADX in float64, a Min(BarNum, n) alias read through a scalar Data count,
    # a producer BarNum, lags across gaps, and NaN where the symbol has no bar
    data = {"Lookback": {"expression": "4", "bar_size": timeframe},
            "Top": {"expression": "Highest(H,Min(BarNum,Lookback))", "bar_size": timeframe},
            "Gain": {"expression": "ROC(C,3)", "bar_size": timeframe},
            "Count": {"expression": "BarNum", "bar_size": timeframe}}
    strategy = S(entry_setup="C < O and Top[1] > 0 and Gain > -50 and Count[1] > 2", exit_stop="L[1] * 0.99",
                 exit_limit="Top * 1.05",
                 setup_score="ROC(C,5) + ATR(3) + ADX(3) + Highest(H,3)[1] + Lowest(L,Min(BarNum,4))")
    values = _published([strategy], gappy_panel(timeframe), {**RT, **availability, "data_definitions": data},
                        timeframe)
    for name, (expected, actual) in values.items():
        assert np.array_equal(expected, actual, equal_nan=True), name


def ending_panel(rows=60):
    """ENDS stops trading at row 40 without a delisting record (held to the grid end, rows NaN)."""
    dates = pd.date_range("2024-01-01", periods=rows, freq="D")
    frames = []
    for i, (symbol, end) in enumerate([("AAA", rows), ("ENDS", 40), ("BBB", rows)]):
        k = np.arange(end)
        c = 30 + .17 * k + 2.3 * np.sin(k * .71 + i)
        frames.append(pd.DataFrame({"date": dates[:end], "symbol": symbol, "O": c + .13, "H": c + 1.1, "L": c - .9,
                                    "C": c, "V": 1000. + k}))
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


NO_BAR = {
    # AAA misses rows 15, 16 and 39, LATE row 20, GONE rows 30-41: an exit level set on such a row is missing in
    # [PY], whose field is a producer request published NaN there
    "stop_on_gap": ("gappy", dict(entry_setup="C < O", exit_rule="bars_held >= 4", exit_stop="L[1] * 0.99")),
    "runtime_stop_on_gap": ("gappy", dict(entry_setup="C < O", exit_rule="bars_held >= 4",
                                          exit_stop="L[1] * 0.99 + 0 * BarsHeld")),
    "ending_stop": ("ending", dict(entry_setup="C < O", exit_rule="bars_held >= 30", exit_stop="Lowest(L,4) * 0.97")),
    "data_limit": ("gappy", dict(entry_setup="C < O", exit_rule="bars_held >= 4", exit_limit="Top[1] * Margin")),
    "entry_limit": ("gappy", dict(entry_setup="C < O", exit_rule="bars_held >= 1", entry_limit="L[1] * 1.002")),
    "fill_limit": ("gappy", dict(entry_setup="C < O", exit_rule="bars_held >= 4", exit_limit="FillPrice * Margin")),
    # (ExitStop/ExitLimit at this_close or next_open and a StrategyScore are refused by the core for other
    # reasons: their rewrite is pinned by test_plan_matches_python_preparation)
    "skip_on_gap": ("gappy", dict(entry_setup="C < O", entry_skip="IsNaN(Top[1])", max_positions=1,
                                  setup_score="C")),
    "score_on_gap": ("gappy", dict(entry_setup="C < O", max_positions=1, setup_score="Top[1] - C")),
}


@pytest.mark.parametrize("case", list(NO_BAR))
@pytest.mark.parametrize("availability", AVAILABILITY[::3])
def test_levels_set_on_rows_without_a_bar(case, availability):
    panel, fields = NO_BAR[case]
    frame = gappy_panel("1d") if panel == "gappy" else ending_panel()
    options = {**RT, **availability, "data_definitions": {name: DATA[name] for name in ("Lookback", "Top", "Margin")}}
    references = exact([S(**fields)], frame, options)
    assert references[0]["trades"]
    candidate = run_backtest([S(**fields)], frame.copy(), 100_000, {**options, "core": "rust"})
    assert compare_results(references[0], candidate, kind="case", exact=True).passed


@pytest.mark.parametrize("form", ["ROC(Window)", "Sum(C,Window)", "Avg(C,Window)", "Highest(X,3)"])
@pytest.mark.parametrize("dense", [True, False])
def test_library_items_reading_data_requests_go_to_python(form, dense):
    # [PY] resolves every static Library item after clock preparation: a call reading a Data request there is a
    # count it may reject (ROC: "count must be a constant"; Sum/Avg: a count matrix that is not constant, as on a
    # panel with a missing bar) or a valid source (Highest(X, 3)). The core does not resolve unused items: a count
    # read is refused and [PY] gives its result or its own error
    frame = wave(gaps={}, late={}) if dense else gappy_panel("1d")
    options = {**RT, "library": {"Ok": form}, "data_definitions": {"Window": {"expression": "3", "bar_size": "1d"},
                                                                   "X": {"expression": "C * 2", "bar_size": "1d"}}}
    from photontest.expr_eval import ExpressionError
    try:
        run_backtest([S(entry_setup="C > O")], frame.copy(), 100_000, {**options, "core": "python"})
    except ExpressionError as exc:
        with pytest.raises(ExpressionError, match=re.escape(str(exc))):
            run_backtest([S(entry_setup="C > O")], frame.copy(), 100_000, {**options, "core": "rust"})
        assert form != "Highest(X,3)"
        return
    # Highest(X, 3): a Data item as the series with a literal count is a post-processed source (row 14, R11.1)
    refused = None if form == "Highest(X,3)" else "window:a Library count reads a Data item"
    exact([S(entry_setup="C > O")], frame, options, refused=refused)


def test_hourly_producer_on_a_grid_missing_an_hour():
    # [PY]'s 1h producer keeps an hour no symbol has as a NaN bar (lags across it read NaN); the core has no row
    # there, so the run is refused and [PY] runs it
    frame = gappy_panel("1h")
    dates = frame.index.get_level_values(0).unique()
    frame = frame.drop(index=dates[30], level=0)
    options = {**RT, "timeframe": "1h", "data_definitions": {"Unused": {"expression": "1", "bar_size": "1h"}}}
    exact([S(entry_setup="C < O", exit_stop="L[1] * 0.99")], frame, options,
          refused="grid missing an intraday bar")


@pytest.mark.parametrize("timeframe", ["1d", "1h"])
def test_runs_without_bindings_keep_the_base_lowering(timeframe):
    # No Data item, timeframe Extern, Session or DailySetup: [PY] leaves the fields alone, and so does the plan; the
    # lowered program is the one without the plan
    from photontest.engine.rust.lower import lower

    strategies = [S(entry_setup="C > EMA(C, 3) and Highest(H, Min(BarNum, 4)) > 0", setup_score="ROC(C, 5)",
                    exit_stop="L[1] * 0.99"), S(name="W", entry_setup="C > MA(C, 4)", decision_timeframe="1d")]
    options = {**RT, "library": {"Top": "Highest(H, 3)"}}
    with_plan = lower(strategies, options["library"], base_timeframe=timeframe, options=options)
    without = lower(strategies, options["library"], base_timeframe=timeframe, options=options, producer_plan=False)
    assert with_plan.to_json() == without.to_json()


def test_daily_setup_alone_is_a_python_clock_binding():
    # source_clock.has_expression_clock_bindings: a DailySetup binds the Daily producer, so [PY]'s pass rewrites the
    # strategy (the hourly_daily_setup case above pins the rewrite) and the plan follows it
    from photontest.engine.source_clock import has_expression_clock_bindings

    assert has_expression_clock_bindings([S(entry_setup="C > O", daily_setup="C > 0")], {})
    assert not has_expression_clock_bindings([S(entry_setup="C > O")], {})
