from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.indicator_registry import ast_to_indicator_name, indicator_name_to_request
from photontest.engine.library import compute_cross_sectional
from photontest.expr_ast import Number, Variable
from photontest.expr_eval import BarContext, eval_scalar
from photontest.expr_parser import parse_expression
from photontest.indicators_v2 import ema_2d, rsi_2d, stddev_2d
from photontest.normalize import normalize_expression
from photontest.realtest_indicators import realtest_ema_2d, realtest_obv_2d


def test_realtest_math_names_lower_without_changing_native_dsl() -> None:
    imported = normalize_expression(
        "Sqr(9) + Round(-1.5, 1, -1)", source="realtest", resolve_functions=True
    )
    native = normalize_expression("Sqr(9) + Round(-1.5, 1)")

    assert imported == "sqrt(9) + rt_round(-1.5, 1, -1)"
    assert native == "Sqr(9) + Round(-1.5, 1)"
    assert eval_scalar(parse_expression(imported), BarContext(data={})) == pytest.approx(2.0)


def test_realtest_round_uses_step_and_away_from_zero_half_rule() -> None:
    expr = normalize_expression(
        "Round(10.26, 0.5) + Round(-1.5, 1)",
        source="realtest",
        resolve_functions=True,
    )
    assert eval_scalar(parse_expression(expr), BarContext(data={})) == pytest.approx(8.5)


def test_realtest_round_zero_step_leaves_value_unchanged() -> None:
    # Native a_round_25/45/m25/series0 (realtest_settlement_20261005_importer): Round(x, 0) is x.
    expr = normalize_expression(
        "Round(8.6, 0) + Round(-1.5, 0)",
        source="realtest",
        resolve_functions=True,
    )

    assert eval_scalar(parse_expression(expr), BarContext(data={})) == pytest.approx(7.1)


def test_realtest_cross_ranks_have_realtest_direction_and_scale() -> None:
    dense_expr = normalize_expression(
        "#DenseRank score", source="realtest", resolve_functions=True
    )
    percent_expr = normalize_expression(
        "#PercentRank(score)", source="realtest", resolve_functions=True
    )
    values = np.array([30.0, 30.0, 10.0, 20.0])

    assert dense_expr == "#rtdenserank(score)"
    assert percent_expr == "#rtpctrank(score)"
    np.testing.assert_array_equal(
        compute_cross_sectional("rtdenserank", values), [1.0, 1.0, 3.0, 2.0]
    )
    np.testing.assert_allclose(
        compute_cross_sectional("rtpctrank", values), [100.0, 200 / 3, 0.0, 100 / 3]
    )


def test_v2_rsi_handles_rising_falling_and_flat_extremes() -> None:
    series = np.column_stack(
        [
            np.arange(1.0, 31.0),
            np.arange(30.0, 0.0, -1.0),
            np.full(30, 10.0),
        ]
    )
    last = rsi_2d(series, 14)[-1]

    np.testing.assert_allclose(last, [100.0, 0.0, 50.0])


def test_realtest_import_lowers_only_semantically_different_names() -> None:
    imported = normalize_expression(
        "EMA(C, 3) + XAvg(C, 3) + ArcSin(.5) + ArcCos(.5) + ArcTan(1)",
        source="realtest",
        resolve_functions=True,
    )
    native = normalize_expression("EMA(C, 3) + ArcSin(.5)")

    assert imported == "rtema(C, 3) + rtema(C, 3) + rt_asin(.5) + rt_acos(.5) + rt_atan(1)"
    assert native == "EMA(C, 3) + ArcSin(.5)"


def test_realtest_arc_trig_uses_degrees_while_native_math_uses_radians() -> None:
    imported = normalize_expression(
        "ArcSin(0.5) + ArcCos(0.5) + ArcTan(1)",
        source="realtest",
        resolve_functions=True,
    )
    assert eval_scalar(parse_expression(imported), BarContext(data={})) == pytest.approx(135.0)
    assert eval_scalar(parse_expression("asin(0.5)"), BarContext(data={})) == pytest.approx(
        np.arcsin(0.5)
    )


def test_realtest_ema_uses_full_window_mean_seed_without_changing_native_ema() -> None:
    values = np.arange(1.0, 6.0).reshape(-1, 1)

    np.testing.assert_allclose(
        realtest_ema_2d(values, 3)[:, 0],
        [np.nan, np.nan, 2.0, 3.0, 4.0],
        equal_nan=True,
    )
    assert ema_2d(values, 3)[0, 0] == pytest.approx(1.0)
    assert ast_to_indicator_name("rtema", [Variable("C"), Number(3)]) == "rtema_3"
    assert indicator_name_to_request("rtema_3") == {"rtema": {3}}


def test_realtest_obv_honors_its_window_and_percentage_scale() -> None:
    close = np.array([10.0, 11.0, 10.0, 11.0, 12.0, 11.0]).reshape(-1, 1)
    volume = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0]).reshape(-1, 1)

    obv3 = realtest_obv_2d(close, volume, 3)[:, 0]
    obv5 = realtest_obv_2d(close, volume, 5)[:, 0]

    assert obv3[-1] == pytest.approx(100.0 * (40.0 + 50.0 - 60.0) / 150.0)
    assert obv5[-1] == pytest.approx(100.0 * (20.0 - 30.0 + 40.0 + 50.0 - 60.0) / 200.0)
    assert obv3[-1] != pytest.approx(obv5[-1])


def test_v2_stddev_is_population_standard_deviation() -> None:
    values = np.array([1.0, 3.0, 5.0]).reshape(-1, 1)
    result = stddev_2d(values, 3, use_available_bars=True)[:, 0]

    assert np.isnan(result[0])
    assert result[1] == pytest.approx(1.0)
    assert result[2] == pytest.approx(np.sqrt(8.0 / 3.0))


def test_realtest_cheap_aliases_normalize_without_new_runtime_paths() -> None:
    imported = normalize_expression(
        "Bound(Sine(C), -1, 1) + Cosine(C) + Tangent(C) + #StdDev(C)",
        source="realtest",
        resolve_functions=True,
    )

    assert imported == "clamp(rt_sin(C), -1, 1) + rt_cos(C) + rt_tan(C) + #std(C)"
