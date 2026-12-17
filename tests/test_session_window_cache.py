from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

from photontest.engine.session import StepSession
from photontest.engine.window_cache import SessionExpressionCache, causal_expression
from photontest.expr_ast import BinOp, Compare, Number, Offset, Variable
from photontest.expr_parser import parse_expression
from photontest.tf_resolve import evaluate_tf_expressions


def frame(rows=8, symbols=("AAA", "BBB")):
    index = pd.MultiIndex.from_product([
        pd.date_range("2026-03-02 10:00", periods=rows, freq="h"), symbols,
    ], names=["date", "symbol"])
    close = np.arange(len(index), dtype=float) / 7 + 10
    return pd.DataFrame({"O": close, "H": close + 1, "L": close - 1,
                         "C": close, "V": close * 20}, index=index)


def evaluate(data, *, expressions=None, symbols=("AAA", "BBB"), scope="1h", **kwargs):
    return evaluate_tf_expressions(
        data, expressions or {"value": parse_expression("(C > C[1])[0]")},
        list(symbols), dtype="float64", strict=True,
        _session_cache_scope=scope, **kwargs,
    )


def assert_exact(left, right):
    assert left.keys() == right.keys()
    for key in left:
        assert left[key].dtype == right[key].dtype
        np.testing.assert_array_equal(left[key], right[key])


@pytest.fixture
def row_calls(monkeypatch):
    import photontest.engine.library as library
    original = library._make_row_context
    calls = []
    def tracked(*args, **kwargs):
        calls.append(kwargs["bar"])
        return original(*args, **kwargs)
    monkeypatch.setattr(library, "_make_row_context", tracked)
    return calls


def test_append_reuses_prefix_and_preserves_global_offsets(row_calls):
    frames = [frame(6), frame(8)]
    session = StepSession(lambda end: evaluate(frames[end]), reuse_preparation=True)
    session.advance(0)
    row_calls.clear()
    session.advance(1)
    assert row_calls and row_calls[0] >= 5
    assert row_calls[-1] == 7
    assert_exact(session.result, evaluate(frames[1]))
    assert session._expression_cache.nbytes > session.result["value"].nbytes


@pytest.mark.parametrize("scope", ["1h", "1d"])
def test_unchanged_producer_does_no_expression_row_work(row_calls, scope):
    data = frame()
    session = StepSession(lambda _: evaluate(data, scope=scope), reuse_preparation=True)
    session.advance()
    first = session.result["value"]
    row_calls.clear()
    session.advance()
    assert row_calls == []
    assert session.result["value"] is first
    assert not first.flags.writeable


def test_past_correction_recomputes_changed_row_and_suffix(row_calls):
    data = frame()
    session = StepSession(lambda _: evaluate(data), reuse_preparation=True)
    session.advance()
    data.loc[(data.index.levels[0][2], "AAA"), ["C", "O"]] += .25
    row_calls.clear()
    session.advance()
    assert row_calls[0] == 2
    assert_exact(session.result, evaluate(data))


def test_missing_symbol_bars_and_barnum_stay_exact(row_calls):
    complete = frame(8)
    data = complete.drop([(complete.index.levels[0][1], "BBB"),
                          (complete.index.levels[0][4], "BBB")])
    expressions = {"value": parse_expression("BarNum + C[2] + MA(C, 3)[1]")}
    frames = [data.loc[:data.index.levels[0][5]], data]
    session = StepSession(lambda end: evaluate(frames[end], expressions=expressions),
                          reuse_preparation=True)
    session.advance(0)
    row_calls.clear()
    session.advance(1)
    assert row_calls and row_calls[0] >= 5
    assert_exact(session.result, evaluate(data, expressions=expressions))


@pytest.mark.parametrize("change", ["calendar", "options", "symbols", "extra", "dtype"])
def test_context_changes_invalidate_correctly(change, row_calls):
    data = frame()
    kwargs = {"bar_context": {"DayOfWeek": np.arange(8, dtype=float)},
              "rank_mode": "default", "extra_matrices": {"custom": np.ones((8, 2))},
              "storage_dtypes": {"value": np.float64}}
    symbols = ["AAA", "BBB"]
    expressions = {"value": parse_expression("(C[1] + DayOfWeek > custom)[0]")}
    session = StepSession(lambda _: evaluate(data, expressions=expressions, symbols=symbols, **kwargs),
                          reuse_preparation=True)
    session.advance()
    if change == "calendar":
        kwargs["bar_context"]["DayOfWeek"][3] += 1
    elif change == "options":
        kwargs["rank_mode"] = "realtest"
    elif change == "symbols":
        symbols.reverse()
    elif change == "extra":
        kwargs["extra_matrices"]["custom"][2, 0] = np.nan
    else:
        kwargs["storage_dtypes"]["value"] = np.float32
    row_calls.clear()
    session.advance()
    assert row_calls[0] == (3 if change == "calendar" else 2 if change == "extra" else 0)
    assert_exact(session.result, evaluate(data, expressions=expressions, symbols=symbols, **kwargs))


def test_failed_advance_keeps_published_cache_and_outputs():
    data = frame()
    fail = False
    def run(_):
        result = evaluate(data)
        if fail:
            raise RuntimeError("late failure")
        return result
    session = StepSession(run, reuse_preparation=True)
    session.advance()
    before = session._expression_cache
    output = session.result["value"].copy()
    data.loc[(data.index.levels[0][-1], "AAA"), ["C", "O"]] += .25
    fail = True
    with pytest.raises(RuntimeError, match="late failure"):
        session.advance()
    assert session._expression_cache is before
    np.testing.assert_array_equal(session.result["value"], output)


def test_default_session_and_plain_runs_keep_full_path(row_calls):
    data = frame()
    session = StepSession(lambda _: evaluate(data))
    session.advance()
    row_calls.clear()
    session.advance()
    assert row_calls == list(range(8))
    assert session._expression_cache is None
    assert_exact(session.result, evaluate(data))


@pytest.mark.parametrize("source", ["C", "MA(C, 3)", "C + 1", "1", "1[1]"])
def test_simple_vector_outputs_and_literals_are_not_retained(source):
    data = frame()
    expressions = {"value": Offset(Number(1), Number(1)) if source == "1[1]" else parse_expression(source)}
    session = StepSession(lambda _: evaluate(data, expressions=expressions), reuse_preparation=True)
    session.advance()
    assert session._expression_cache.nbytes == 0
    assert_exact(session.result, evaluate(data, expressions=expressions))


def test_cross_rank_tracks_implicit_universe_filter(row_calls):
    data = frame()
    universe = np.ones((8, 2))
    expressions = {"value": parse_expression("#Rank(C[1])")}
    session = StepSession(lambda _: evaluate(data, expressions=expressions,
                          extra_matrices={"is_in_universe": universe}), reuse_preparation=True)
    session.advance()
    universe[3, 0] = 0
    row_calls.clear()
    session.advance()
    assert row_calls[0] == 3
    assert_exact(session.result, evaluate(data, expressions=expressions,
                 extra_matrices={"is_in_universe": universe}))


@pytest.mark.parametrize("source", ["EMA(C + C[1], 3)", "#OnePerSym(C)",
                                    "C[-1]", "C[C]", "Unknown(C)", "SinceTrue(C > O)"])
def test_unknown_noncausal_and_unmaterialized_path_dependent_calls_not_reused(source):
    assert not causal_expression(parse_expression(source), {"O", "H", "L", "C", "V"})


def test_cache_forks_do_not_mutate_published_entries():
    cache = SessionExpressionCache()
    dates = np.arange(3)
    values = np.arange(6, dtype=float).reshape(3, 2)
    first = cache.begin("slot", {}, dates, {"C": values})
    first.commit({"value": values + 1}, {id(values)})
    cache.finish()
    clone = cache.fork()
    changed = clone.begin("slot", {}, dates, {"C": values + 2})
    assert changed.first_changed == 0
    changed.commit({"value": values + 3}, {id(values)})
    unchanged = cache.begin("slot", {}, dates, {"C": values})
    assert unchanged.first_changed == 3
    np.testing.assert_array_equal(unchanged.prefix("value")[0], values + 1)


def test_unpickled_cache_is_readonly_and_unchanged_reuse_does_not_copy(row_calls):
    data = frame()
    session = StepSession(lambda _: evaluate(data), reuse_preparation=True)
    session.advance()
    session._expression_cache = pickle.loads(pickle.dumps(session._expression_cache))
    entry = next(iter(session._expression_cache._entries.values()))
    previous = entry.outputs["value"]
    assert not previous.flags.writeable
    row_calls.clear()
    session.advance()
    assert row_calls == []
    assert session.result["value"] is previous
    assert not previous.flags.writeable


def test_failed_advance_preserves_unpickled_cache():
    data = frame()
    fail = False
    def run(_):
        result = evaluate(data)
        if fail:
            raise RuntimeError("late failure")
        return result
    session = StepSession(run, reuse_preparation=True)
    session.advance()
    session._expression_cache = pickle.loads(pickle.dumps(session._expression_cache))
    published = session._expression_cache
    previous = next(iter(published._entries.values())).outputs["value"]
    expected = previous.copy()
    fail = True
    with pytest.raises(RuntimeError, match="late failure"):
        session.advance()
    assert session._expression_cache is published
    assert not previous.flags.writeable
    np.testing.assert_array_equal(previous, expected)


def test_trimmed_history_falls_back_to_full():
    cache = SessionExpressionCache()
    dates, values = np.arange(4), np.arange(8).reshape(4, 2)
    cache.begin("slot", {}, dates, {"C": values}).commit({"value": values + 1}, set())
    assert cache.begin("slot", {}, dates[:3], {"C": values[:3]}).first_changed == 0


def test_readonly_input_view_is_not_retained_as_mutable_alias():
    cache = SessionExpressionCache()
    source = np.arange(3, dtype=float)
    values = np.broadcast_to(source[:, None], (3, 2))
    outputs = cache.begin("slot", {}, np.arange(3), {"C": values}).commit(
        {"value": values}, {id(values)},
    )
    source[:] = -1
    np.testing.assert_array_equal(outputs["value"], np.repeat(np.arange(3)[:, None], 2, axis=1))


def test_unused_revising_calendar_does_not_invalidate_prefix(row_calls):
    data = frame()
    calendar = {"BarsLeft": np.arange(8, dtype=float)}
    session = StepSession(lambda _: evaluate(data, bar_context=calendar), reuse_preparation=True)
    session.advance()
    calendar["BarsLeft"] += 1
    row_calls.clear()
    session.advance()
    assert row_calls == []


def test_each_expression_uses_only_its_dependencies():
    cache = SessionExpressionCache()
    dates = np.arange(3)
    price = np.arange(6).reshape(3, 2)
    context = np.zeros((3, 2))
    dependencies = {"price": {"C"}, "calendar": {"BarsLeft"}}
    cache.begin("slot", {}, dates, {"C": price, "BarsLeft": context}, dependencies).commit(
        {"price": price.copy(), "calendar": context.copy()}, set(),
    )
    changed = cache.begin("slot", {}, dates, {"C": price, "BarsLeft": context + 1}, dependencies)
    assert changed.prefix("price")[1] == 3
    assert changed.prefix("calendar")[1] == 0


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("expression", [
    parse_expression("C[1]"),
    parse_expression("(C[1] - C) / C[1]"),
    parse_expression("C / C[3] - 1"),
    parse_expression("C / C[12] - 1"),
    parse_expression("BarNum + C[2]"),
    parse_expression("-C[2]"),
    parse_expression("custom / custom[1]"),
    Offset(Offset(Variable("C"), Number(1)), Number(2)),
    Offset(BinOp("+", Variable("C"), Offset(Variable("C"), Number(1))), Number(2)),
])
def test_numeric_offset_vectorization_matches_legacy_bits(dtype, available, expression, monkeypatch):
    import photontest.tf_resolve as resolver
    data = frame().drop([(frame().index.levels[0][1], "BBB"),
                         (frame().index.levels[0][4], "BBB")])
    custom = np.arange(16, dtype=float).reshape(8, 2)
    custom[2, 0], custom[4, 1], custom[5, 0] = np.nan, np.inf, -np.inf
    kwargs = dict(dtype=dtype, strict=True, use_available_bars=available,
                  extra_matrices={"custom": custom})
    expressions = {"value": expression}
    actual = evaluate_tf_expressions(data, expressions, ["AAA", "BBB"], **kwargs)["value"]
    with monkeypatch.context() as legacy:
        legacy.setattr(resolver, "_numeric_offset_expression", lambda *args: False)
        expected = evaluate_tf_expressions(data, expressions, ["AAA", "BBB"], **kwargs)["value"]
    unsigned = np.uint32 if dtype == "float32" else np.uint64
    np.testing.assert_array_equal(actual.view(unsigned), expected.view(unsigned))


def test_numeric_offset_outputs_are_vectorized_without_persistent_retention(row_calls):
    data = frame()
    expressions = {"value": parse_expression("(C - C[1]) / C[1]")}
    session = StepSession(lambda _: evaluate(data, expressions=expressions), reuse_preparation=True)
    session.advance()
    assert row_calls == []
    assert session._expression_cache.nbytes == 0


def test_mismatched_prebuilt_numeric_dtype_keeps_legacy_row_path(row_calls):
    from photontest.shared_cache import SharedDataCache
    data = frame()
    cache = SharedDataCache.from_df(data, dtype="float64")
    evaluate_tf_expressions(data, {"value": parse_expression("C + C[1]")},
                            ["AAA", "BBB"], dtype="float32", strict=True, prebuilt_cache=cache)
    assert row_calls == list(range(8))


def test_boolean_offset_keeps_legacy_nan_boundary(row_calls):
    expression = Offset(Compare(">", Variable("C"), Number(10)), Number(1))
    result = evaluate(frame(), expressions={"value": expression})["value"]
    assert row_calls == list(range(8))
    assert np.isnan(result[0]).all()


def test_producer_base_extras_reused_across_dependency_rounds(monkeypatch):
    from types import SimpleNamespace
    from photontest import AdvancedStrategy
    from photontest.engine.expression_preparation import prepare_expressions
    from photontest.engine.source_clock import build_scheduled_source_intervals, build_scheduled_clock_plan
    from photontest.shared_cache import SharedDataCache
    import photontest.tf_resolve as resolver
    data = frame(symbols=("AAA",))
    labels = pd.DatetimeIndex(data.index.get_level_values(0)).tz_localize("UTC")
    data.index = pd.MultiIndex.from_arrays([labels, data.index.get_level_values(1)], names=["date", "symbol"])
    windows = pd.DataFrame({"session_id": [20260302],
                            "start": [labels[0] - pd.Timedelta(hours=1)], "end": [labels[-1]]})
    starts, ends = build_scheduled_source_intervals(labels, source_timeframe="1h", bar_label="end",
                                                    trading_windows=windows)
    plan = build_scheduled_clock_plan(starts, ends, trading_windows=windows,
                                     timeframe="4h", periods_per_year=252)
    context = SimpleNamespace(source_starts=starts, source_ends=ends, trading_windows=windows,
                              calendar_timezone="UTC", strategy_plans=(plan,),
                              metadata=SimpleNamespace(session_boundary_time=None,
                                                       calendar="NYSE", source_timeframe="1h"))
    cache = SharedDataCache.from_df(data, dtype="float64")
    scale = np.arange(len(cache.all_dates), dtype=float)[:, None] + 1
    cache = cache.with_extra({"Scale": scale})
    observations = []
    original = resolver.evaluate_tf_expressions
    def tracked(*args, **kwargs):
        extra = kwargs["extra_matrices"]
        observations.append((extra["Scale"], dict(extra)))
        return original(*args, **kwargs)
    monkeypatch.setattr(resolver, "evaluate_tf_expressions", tracked)
    strategy = AdvancedStrategy(name="Shared", side="long", decision_timeframe="4h",
                                entry_setup="Third > 0", exit_rule="0")
    prepared = prepare_expressions([strategy], {}, cache, options={
        "timeframe": "1h", "data_definitions": {
            "First": {"expression": "C + Scale", "bar_size": "4h"},
            "Second": {"expression": "First * Scale", "bar_size": "4h"},
            "Third": {"expression": "Second + Scale", "bar_size": "4h"},
        },
    }, clock_context=context)
    assert len(observations) >= 3
    assert len({id(value) for value, _ in observations}) == 1
    plan = context.strategy_plans[0]
    source_rows = np.full(len(plan.scheduled_period_ends), -1, dtype=int)
    for row, period in enumerate(plan.higher_timeframe_row_index):
        if period >= 0:
            source_rows[period] = row
    np.testing.assert_array_equal(observations[0][0][:, 0], scale[source_rows, 0])
    # Later rounds still receive each newly produced dependency, separately
    # from the shared immutable source extras.
    assert len(observations[-1][1]) > len(observations[0][1])
    assert prepared.generated_matrices
