"""Regression coverage for external weekly alignment and MTF error reporting."""

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.bar_context import compute_session_ids
from photontest.engine.mtf import resolve_mtf
from photontest.expr_parser import parse_expression
from photontest.shared_cache import SharedDataCache
from photontest.tf_resolve import (
    aggregate_to_timeframe,
    build_period_map,
    evaluate_tf_lag0,
)
from tests.engine_fixtures import make_cache


def _panel(dates, closes):
    return pd.DataFrame(
        {"O": np.asarray(closes) - 1, "H": np.asarray(closes) + 1,
         "L": np.asarray(closes) - 2, "C": closes, "V": 100.0},
        index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]),
    )


@pytest.mark.parametrize("reverse_source", [False, True])
def test_external_weekly_warmup_is_aligned_before_applying_lag(reverse_source):
    dates = pd.bdate_range("2024-06-03", "2024-06-14")
    cache = SharedDataCache.from_df(_panel(dates, np.arange(len(dates)) + 100.0))
    weekly = _panel(pd.to_datetime([
        "2024-05-17", "2024-05-24", "2024-05-31", "2024-06-07", "2024-06-14",
    ]), [10.0, 20.0, 30.0, 40.0, 50.0])
    if reverse_source:
        weekly = weekly.iloc[::-1]
    strategy = AdvancedStrategy(
        name="weekly", side="long", exit_rule="",
        entry_setup="Weekly(C, 1) > 0 and Weekly(C, 2) > 0 and Weekly(C, 0) > 0",
    )
    _, _, injected, var_map = resolve_mtf(
        [strategy], {}, cache, base_tf="1d", tf_data={"1w": weekly},
    )
    np.testing.assert_array_equal(injected[var_map["1w:C:1"]][:, 0], [30.0] * 5 + [40.0] * 5)
    np.testing.assert_array_equal(injected[var_map["1w:C:2"]][:, 0], [20.0] * 5 + [30.0] * 5)
    np.testing.assert_array_equal(injected[var_map["1w:C:0"]], cache.C)


def test_external_weekly_period_map_handles_iso_year_and_missing_week():
    dates = pd.to_datetime(["2023-12-28", "2024-01-02", "2024-01-03", "2024-01-08"])
    pi, starts = build_period_map(
        dates, "1w", 10080, compute_session_ids(dates), 1440,
        htf_date_to_row={20231222: 0, 20231229: 1, 20240105: 2},
    )
    np.testing.assert_array_equal(pi, [1, 2, 2, -1])
    np.testing.assert_array_equal(starts, [0, 1, 1, 3])


@pytest.mark.parametrize("lag", [0, 1])
@pytest.mark.parametrize("signal", ["C > O", "MA(C, 2) > threshold"])
def test_mtf_library_alias_matches_inline_expression(lag, signal):
    cache = make_cache(n_bars=35, symbols=("AAA",), seed=7)
    strategy = AdvancedStrategy(
        name="alias", side="long", exit_rule="", entry_setup=f"Weekly(signal, {lag}) > 0",
    )
    inline = AdvancedStrategy(
        name="inline", side="long", exit_rule="",
        entry_setup=f"Weekly({signal.replace('threshold', '100')}, {lag}) > 0",
    )
    library = {"signal": "Trend", "Trend": signal, "threshold": 100}
    _, _, actual, actual_map = resolve_mtf([strategy], library, cache, base_tf="1d")
    _, _, expected, _ = resolve_mtf([inline], {}, cache, base_tf="1d")
    matrix = actual[actual_map[f"1w:signal:{lag}"]]
    assert np.isfinite(matrix).any()
    np.testing.assert_array_equal(matrix, next(iter(expected.values())))


@pytest.mark.parametrize("lag", [0, 1])
def test_mtf_misspelled_variable_raises(lag):
    cache = make_cache(n_bars=20, symbols=("AAA",), seed=7)
    strategy = AdvancedStrategy(
        name="typo", side="long", exit_rule="", entry_setup=f"Weekly(clsoe, {lag}) > 0",
    )
    with pytest.raises(ValueError, match="clsoe"):
        resolve_mtf([strategy], {}, cache, base_tf="1d")


@pytest.mark.parametrize("expression", ["clsoe", "MA(C, 2) + clsoe"])
def test_lag0_evaluation_errors_propagate(expression):
    dates = pd.date_range("2024-06-03 09:30", periods=6, freq="30min")
    panel = _panel(dates, np.arange(len(dates)) + 100.0)
    cache = SharedDataCache.from_df(panel)
    session_ids = compute_session_ids(dates)
    hourly = aggregate_to_timeframe(panel, 60, session_ids, 30)
    pi, starts = build_period_map(dates, "1h", 60, session_ids, 30)
    with pytest.raises(ValueError, match="clsoe"):
        evaluate_tf_lag0(
            cache.O, cache.H, cache.L, cache.C, cache.V,
            hourly, pi, starts, {"typo": parse_expression(expression)}, ["A"],
        )
