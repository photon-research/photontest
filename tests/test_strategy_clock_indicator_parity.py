"""Strategy-clock indicators equal the base path's indicators on clock bars."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import photontest.tf_resolve as tf_resolve
from photontest.engine.indicators import compute_indicators
from photontest.engine.run import run_backtest
from photontest.expr_parser import parse_expression
from photontest.shared_cache import SharedDataCache
from tests.engine_fixtures import make_ohlcv
from tests.test_strategy_clock_entry_skip import _intraday, _strategy, _trades


@pytest.mark.parametrize("decision_timeframe", ["30m", "1h", "1d"])
@pytest.mark.parametrize(("expression", "name", "request_spec"), [
    ("RSI(C, 5) > 50", "rsi_5", {"rsi": {5}}),
    ("ADX(5) > 20", "adx_5", {"adx": {5}}),
])
def test_intraday_clock_indicator_equals_compute_indicators_on_clock_bars(
    monkeypatch, decision_timeframe, expression, name, request_spec,
):
    frame = _intraday(days=12, symbols=("AAA", "BBB"))
    calls = []
    evaluate = tf_resolve.evaluate_tf_expressions

    def capture(tf_df, expressions, *args, **kwargs):
        calls.append((tf_df, args, kwargs))
        return evaluate(tf_df, expressions, *args, **kwargs)

    monkeypatch.setattr(tf_resolve, "evaluate_tf_expressions", capture)
    run_backtest(_strategy(decision_timeframe=decision_timeframe, entry_setup=expression), frame,
                 options=dict(timeframe="5m", liquidate_on_end=True))
    tf_df, args, kwargs = calls[-1]
    assert kwargs.get("base_indicator_options") is not None

    got = evaluate(tf_df, {"x": parse_expression(name)}, *args, **kwargs)["x"]
    complete = tf_df.dropna()
    cache = SharedDataCache.from_df(complete, dtype="float64")
    want = compute_indicators(cache, request_spec)[name]
    closes = tf_df["C"].unstack()
    got = pd.DataFrame(got, index=closes.index, columns=closes.columns).loc[cache.all_dates]

    assert np.isfinite(want).sum() >= 4
    np.testing.assert_allclose(got.to_numpy(), want, rtol=1e-5, equal_nan=True)


@pytest.mark.parametrize("bar_size", ["daily", "weekly"])
@pytest.mark.parametrize(("lowered", "call"), [
    ("correl_C_O_5 > 0.3", "Correl(C, O, 5) > 0.3"),
    ("percentrank_C_8 > 50", "PercentRank(C, 8) > 50"),
    ("C > bbtop_5_2.0 * 0.98", "C > BBTOP(5, 2) * 0.98"),
    ("C > bbmid_5_2.0", "C > BBMID(5)"),
])
def test_lowered_indicator_names_behave_like_their_calls(bar_size, lowered, call):
    frame = make_ohlcv(n_bars=200, symbols=("AAA", "BBB", "CCC"), seed=7, start="2020-01-06", freq="B")

    def trades(expression):
        return _trades(run_backtest(
            _strategy(bar_size=bar_size, entry_time="this_close", entry_setup=f"C > O and ({expression})"),
            frame,
        ))

    expected = trades(call)
    assert expected and trades(lowered) == expected


@pytest.mark.parametrize("use_available_bars", [True, False])
@pytest.mark.parametrize("workers", [1, 4])
def test_clock_families_are_one_compute_indicators_build_per_width(monkeypatch, use_available_bars, workers):
    """Every clock family is compute_indicators with the run's options: the float64-capable ones (RSI
    included, formerly a SharedIndicatorCache build merged with a float32 one) in float64, bit for bit,
    and the float32-only ones (MFI) as the float32 build, cast to the evaluator's dtype."""
    import photontest.engine.indicators as engine_indicators
    from photontest.engine.setup_scheduler import SetupScheduler, use_scheduler

    frame = _intraday(days=12, symbols=("AAA", "BBB"))
    cache = SharedDataCache.from_df(frame, dtype="float64")
    wide = {family: {5} for family in ("ma", "roc", "ma_dollar", "atr", "adx", "cci", "rsi")}
    narrow = {"mfi": {5}}
    options = dict(use_available_bars=use_available_bars, adx_use_available_bars=use_available_bars,
                   adx_realtest_seed=True)
    expected = compute_indicators(cache, wide, dtype=np.float64, **options)
    expected_narrow = compute_indicators(cache, narrow, **options)
    expressions = {name: parse_expression(name) for name in [*expected, *expected_narrow]}
    build = engine_indicators.compute_indicators
    calls = []

    def count(cache, requests, **kwargs):
        calls.append((sorted(key for key, value in requests.items() if value), kwargs.get("dtype")))
        return build(cache, requests, **kwargs)

    monkeypatch.setattr(engine_indicators, "compute_indicators", count)
    with use_scheduler(SetupScheduler(workers)):
        actual = tf_resolve.evaluate_tf_expressions(
            frame, expressions, cache.symbols, dtype="float64", strict=True,
            base_indicator_options=options, prebuilt_cache=cache,
        )
    assert {(tuple(keys), dtype) for keys, dtype in calls} == {(tuple(sorted(wide)), np.float64), (("mfi",), None)}
    for name, value in expected.items():
        assert value.dtype == actual[name].dtype == np.float64
        np.testing.assert_array_equal(actual[name].view(np.uint8), value.view(np.uint8))
    for name, value in expected_narrow.items():
        assert value.dtype == np.float32 and actual[name].dtype == np.float64
        np.testing.assert_array_equal(actual[name], value.astype(np.float64))
