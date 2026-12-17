"""Focused tests for DSL library parity features.

These tests exercise the new AST-based library preprocessing/resolution path in
small synthetic settings so regressions are easy to diagnose.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.expr_ast import BinOp, FuncCall, Number, Variable
from photontest.engine.library import (
    _try_const_fold,
    collect_library_indicator_requests,
    indicator_names_to_requests,
    merge_indicator_requests,
    preprocess_library,
    resolve_library,
    substitute_scalars,
)
from photontest.engine.compiler import compile_static
from photontest.expr_parser import parse_expression
from photontest.shared_cache import SharedDataCache
from photontest.indicators_v2 import (
    _roll_sum_2d,
    _rsi_wilder_2d,
    _sma_2d,
    _stddev_2d,
)
from photontest.ta_namespace import (
    _ta_func_signature,
    ta_ast_to_matrix_name,
    ta_spec_from_matrix_name,
)
from photontest.indicators_v2 import IndicatorCacheV2


def _base_mats() -> dict[str, np.ndarray]:
    c = np.array(
        [
            [10.0, 20.0],
            [11.0, 18.0],
            [13.0, 19.0],
            [12.0, 17.0],
            [15.0, 22.0],
        ],
        dtype=np.float64,
    )
    o = c - 0.5
    h = c + 1.0
    l = c - 1.0
    v = np.array(
        [
            [100.0, 50.0],
            [120.0, 40.0],
            [130.0, 80.0],
            [110.0, 60.0],
            [180.0, 90.0],
        ],
        dtype=np.float64,
    )
    return {"O": o, "H": h, "L": l, "C": c, "V": v}


def test_resolve_library_can_propagate_nan_if_conditions_for_realtest_mode():
    mats = _base_mats()
    mats["x"] = np.array(
        [
            [np.nan, 2.0],
            [0.5, np.nan],
            [2.0, 3.0],
            [np.nan, np.nan],
            [4.0, 0.0],
        ],
        dtype=np.float64,
    )

    default = resolve_library(
        {"gate": "if(x > 1, 10, 20)"},
        mats,
        dtype=np.float64,
    )
    realtest_like = resolve_library(
        {"gate": "if(x > 1, 10, 20)"},
        mats,
        dtype=np.float64,
        realtest_nan_if_condition=True,
    )

    # If() follows if_value in both modes (native w3_expr/if_nan): a missing condition is missing.
    np.testing.assert_array_equal(default["gate"], realtest_like["gate"])
    np.testing.assert_allclose(
        realtest_like["gate"],
        np.array(
            [
                [np.nan, 10.0],
                [20.0, np.nan],
                [10.0, 10.0],
                [np.nan, np.nan],
                [10.0, 20.0],
            ]
        ),
        equal_nan=True,
    )


def test_preprocess_library_substitutes_scalars_and_classifies_postprocess():
    requests, parsed, classifications = preprocess_library(
        {
            "period": 20,
            "x": "MA(C, period)",
            "price": "C + V",
            "r": "RSI(price, 2)",
        }
    )

    x_ast = parsed["x"]
    assert isinstance(x_ast, FuncCall)
    assert isinstance(x_ast.args[1], Number)
    assert int(x_ast.args[1].value) == 20
    assert classifications["x"] == "plain"
    assert classifications["r"] == "post_process"
    assert requests["ma"] == {20}
    assert "rsi" not in requests or 2 not in requests.get("rsi", set())


def test_preprocess_library_treats_numeric_string_library_items_as_scalars():
    requests, parsed, classifications = preprocess_library(
        {
            "period": "3",
            "high_gap": "Highest(H, period) - C",
        }
    )

    ast = parsed["high_gap"]
    assert classifications["high_gap"] == "plain"
    assert requests["highest_base"]["H"] == {3}
    assert isinstance(ast, BinOp)
    highest = ast.left
    assert isinstance(highest, FuncCall)
    assert isinstance(highest.args[1], Number)
    assert int(highest.args[1].value) == 3


def test_resolve_library_highest_with_numeric_string_period_runs():
    mats = _base_mats()
    expected = np.array(
        [
            [11.0, 21.0],
            [12.0, 21.0],
            [14.0, 21.0],
            [14.0, 20.0],
            [16.0, 23.0],
        ],
        dtype=np.float64,
    )
    mats["highest_H_3"] = expected
    out = resolve_library(
        {
            "period": "3",
            "rolling_high": "Highest(H, period)",
        },
        mats,
        use_available_bars=True,
        dtype=np.float64,
    )

    np.testing.assert_allclose(out["rolling_high"], expected, equal_nan=True)


def test_resolve_library_strict_mode_recomputes_direct_available_bar_indicator():
    mats = _base_mats()
    mats["ma_3"] = _sma_2d(
        mats["C"], 3, np.float64, use_available_bars=True
    )

    available = resolve_library(
        {"above_ma": "C > MA(C, 3)"},
        mats,
        use_available_bars=True,
        dtype=np.float64,
    )
    strict = resolve_library(
        {"above_ma": "C > MA(C, 3)"},
        mats,
        use_available_bars=False,
        dtype=np.float64,
    )

    assert available["above_ma"][1, 0] == 1
    assert np.isnan(strict["above_ma"][1, 0])  # warmup MA: the comparison is missing
    strict_ma = _sma_2d(mats["C"], 3, np.float64, use_available_bars=False)
    expected_strict = np.where(np.isnan(strict_ma), np.nan, mats["C"] > strict_ma)
    np.testing.assert_array_equal(strict["above_ma"], expected_strict)


def test_resolve_library_strict_mode_recomputes_extern_available_bar_indicator():
    c = np.array(
        [
            [10.0, 10.0],
            [11.0, 12.0],
            [12.0, 14.0],
            [13.0, 16.0],
            [14.0, 18.0],
        ],
        dtype=np.float64,
    )
    mats = {
        "O": c.copy(),
        "H": c.copy(),
        "L": c.copy(),
        "C": c,
        "V": np.ones_like(c),
    }
    mats["ma_3"] = _sma_2d(c, 3, np.float64, use_available_bars=True)

    available = resolve_library(
        {"benchmark_above_average": "Extern(BTCUSDT, C > MA(C, 3))"},
        mats,
        symbols=["AAA", "BTCUSDT"],
        use_available_bars=True,
        dtype=np.float64,
    )
    strict = resolve_library(
        {"benchmark_above_average": "Extern(BTCUSDT, C > MA(C, 3))"},
        mats,
        symbols=["AAA", "BTCUSDT"],
        use_available_bars=False,
        dtype=np.float64,
    )

    assert available["benchmark_above_average"][1, 0] == 1
    assert np.isnan(strict["benchmark_above_average"][1, 0])  # warmup MA: the comparison is missing
    strict_btc_ma = _sma_2d(c, 3, np.float64, use_available_bars=False)[:, 1]
    expected_btc = np.where(np.isnan(strict_btc_ma), np.nan, c[:, 1] > strict_btc_ma)
    expected = np.broadcast_to(expected_btc[:, np.newaxis], c.shape)
    np.testing.assert_array_equal(strict["benchmark_above_average"], expected)


def test_preprocess_library_collects_min_barnum_highest_lowest_periods():
    requests, parsed, classifications = preprocess_library(
        {
            "window_size": "5",
            "wide_range": "Highest(H, min(bar_num, window_size)) - Lowest(L, min(bar_num, window_size)) > 2",
        }
    )

    assert classifications["wide_range"] == "plain"
    assert requests["highest_base"]["H"] == {5}
    assert requests["lowest_base"]["L"] == {5}
    assert "window_size" in parsed


def test_preprocess_library_collects_normalized_avail_indicator_variables():
    requests, _, classifications = preprocess_library(
        {
            "below_prior_high": "C < highest_H_30_avail[1]",
            "dollar_rank": "#rank(ma_dollar_25_avail)",
        }
    )

    assert classifications["below_prior_high"] == "plain"
    assert classifications["dollar_rank"] == "plain"
    assert requests["highest_base"]["H"] == {30}
    assert requests["ma_dollar"] == {25}


def test_rsif_synonym_resolves_as_rsi():
    """RSIF is a parser synonym for RSI — both paths must produce identical results."""
    mats = _base_mats()
    rsi_2 = _rsi_wilder_2d(mats["C"], 2, np.float64, use_available_bars=True)
    mats["rsi_2"] = rsi_2

    lib = {"x": "RSIF(C, 2)", "y": "RSI(C, 2)"}
    _, parsed, classifications = preprocess_library(lib)
    assert classifications["x"] == "plain"
    assert classifications["y"] == "plain"

    out = resolve_library(
        lib,
        mats,
        parsed_asts=parsed,
        classifications=classifications,
        use_available_bars=True,
        dtype=np.float64,
    )
    np.testing.assert_allclose(out["x"], out["y"], equal_nan=True)
    np.testing.assert_allclose(out["x"], rsi_2, equal_nan=True)


def test_rsif_synonym_postprocess_path():
    """RSIF(library_var, N) must work through the post-process path."""
    mats = _base_mats()
    lib = {"price": "C + 0.0", "x": "RSIF(price, 2)"}
    _, parsed, classifications = preprocess_library(lib)
    assert classifications["x"] == "post_process"

    out = resolve_library(
        lib,
        mats,
        parsed_asts=parsed,
        classifications=classifications,
        use_available_bars=True,
        dtype=np.float64,
    )
    # price == C, so RSIF(price, 2) should match RSIF(C, 2) computed via shared indicator
    rsi_2 = _rsi_wilder_2d(mats["C"], 2, np.float64, use_available_bars=True)
    np.testing.assert_allclose(out["x"], rsi_2, equal_nan=True)


def test_rrsi_postprocess_supports_dynamic_target_formula():
    mats = _base_mats()
    lib = {
        "target": "If(C > C[1], 60, 40)",
        "limit_px": "RRSI(2, target)",
    }
    _, parsed, classifications = preprocess_library(lib)
    assert classifications["limit_px"] == "post_process"

    out = resolve_library(
        lib,
        mats,
        parsed_asts=parsed,
        classifications=classifications,
        use_available_bars=True,
        dtype=np.float64,
    )

    for i, j in np.argwhere(np.isfinite(out["limit_px"])):
        adjusted = mats["C"].copy()
        adjusted[i, j] = out["limit_px"][i, j]
        realized = _rsi_wilder_2d(adjusted, 2, np.float64, use_available_bars=True)
        assert realized[i, j] == pytest.approx(out["target"][i, j])


def test_indicator_names_to_requests_and_merge():
    req = indicator_names_to_requests(
        {"ma_20", "atr_30", "highest_H_10", "ma_dollar_5"}
    )
    assert req["ma"] == {20}
    assert req["atr"] == {30}
    assert req["ma_dollar"] == {5}
    assert req["highest_base"]["H"] == {10}

    merged = merge_indicator_requests({"ma": {5}, "highest_base": {"H": {3}}}, req)
    assert merged["ma"] == {5, 20}
    assert merged["highest_base"]["H"] == {3, 10}


def test_substitute_scalars_skips_extern_symbol_arg():
    requests, parsed, _ = preprocess_library(
        {"x": "Extern(BTCUSDT, MA(C, vp))"},
        parameters={"vp": 20, "btcusdt": 999},
    )

    ast = parsed["x"]
    assert isinstance(ast, FuncCall)
    assert isinstance(ast.args[0], Variable)
    assert ast.args[0].name == "btcusdt"
    assert requests["ma"] == {20}


def test_library_key_ohlcv_shadow_raises():
    with pytest.raises(ValueError, match="shadows reserved OHLCV name"):
        preprocess_library({"C": "MA(C, 5)"})


def test_parameter_ohlcv_name_warns():
    params = {"c": 99, "period": 5}
    with pytest.warns(UserWarning, match="Ignoring parameter 'c'"):
        requests, parsed, classifications = preprocess_library(
            {"x": "MA(C, period)"}, parameters=params
        )

    assert params == {"c": 99, "period": 5}
    assert requests["ma"] == {5}
    assert classifications["x"] == "plain"
    assert isinstance(parsed["x"], FuncCall)


def test_resolve_library_postprocess_allows_downstream_dependencies():
    mats = _base_mats()
    out = resolve_library(
        {"a": "Sum(C, 2)", "b": "a / C"},
        mats,
        dtype=np.float64,
    )

    expected_a = _roll_sum_2d(np.asarray(mats["C"], dtype=np.float64), 2, np.float64)
    expected_b = expected_a / mats["C"]
    np.testing.assert_allclose(out["a"], expected_a, equal_nan=True)
    np.testing.assert_allclose(out["b"], expected_b, equal_nan=True)


def test_resolve_library_self_ref_athc_matches_fmax_accumulate():
    mats = _base_mats()
    mats["C"] = np.array(
        [
            [np.nan, 20.0],
            [11.0, 18.0],
            [13.0, 19.0],
            [12.0, 17.0],
            [15.0, 22.0],
        ],
        dtype=np.float64,
    )
    out = resolve_library(
        {"ATHC": "if(isnan(ATHC[1]) | (C > ATHC[1]), C, ATHC[1])"},
        mats,
        dtype=np.float64,
    )

    expected = np.fmax.accumulate(mats["C"], axis=0)
    np.testing.assert_allclose(out["ATHC"], expected, equal_nan=True)


def test_resolve_library_source_alias_shadows_case_normalized_helper_matrix():
    mats = _base_mats()
    mats["athc"] = np.full_like(mats["C"], np.nan)

    out = resolve_library(
        {"ATHC": "if(isnan(ATHC[1]) | (C > ATHC[1]), C, ATHC[1])"},
        mats,
        dtype=np.float64,
    )

    expected_athc = np.fmax.accumulate(mats["C"], axis=0)
    np.testing.assert_allclose(out["ATHC"], expected_athc, equal_nan=True)
    np.testing.assert_allclose(out["athc"], expected_athc, equal_nan=True)

    prev_athc = np.full_like(expected_athc, np.nan)
    prev_athc[1:] = expected_athc[:-1]
    expected_breakout = np.where(np.isnan(prev_athc), np.nan, mats["C"] > prev_athc)
    compiled_breakout = compile_static(parse_expression("C > ATHC[1]"), out)
    np.testing.assert_array_equal(compiled_breakout, expected_breakout)


def test_same_bar_self_ref_is_rejected():
    with pytest.raises(ValueError, match="Same-bar self-reference"):
        resolve_library({"x": "x + 1"}, _base_mats(), dtype=np.float64)


def test_library_var_rsi_uses_postprocess_not_builtin_indicator():
    mats = _base_mats()
    mats["rsi_2"] = np.full_like(mats["C"], 7.0)
    out = resolve_library(
        {"price": "C + V", "r": "RSI(price, 2)"},
        mats,
        use_available_bars=True,
        dtype=np.float64,
    )

    price = mats["C"] + mats["V"]
    expected = _rsi_wilder_2d(
        price.astype(np.float64), 2, np.float64, use_available_bars=True
    )
    np.testing.assert_allclose(out["price"], price, equal_nan=True)
    np.testing.assert_allclose(out["r"], expected, equal_nan=True)
    assert not np.allclose(out["r"], mats["rsi_2"], equal_nan=True)


def test_plain_boolean_library_expr_preserves_bool_dtype():
    mats = _base_mats()
    out = resolve_library({"flag": "C > C"}, mats)
    assert out["flag"].dtype == bool  # no missing operand: plain Boolean storage
    out = resolve_library({"flag": "C > C[1]"}, mats)
    assert np.isnan(out["flag"][0]).all() and set(np.unique(out["flag"][1:])) <= {0.0, 1.0}


def test_resolve_library_direct_call_supports_literal_library_dependencies():
    mats = _base_mats()
    out = resolve_library(
        {
            "vp": 12,
            "enabled": True,
            "threshold_ok": "C < vp",
            "gated": "enabled & threshold_ok",
        },
        mats,
        dtype=np.float64,
    )

    np.testing.assert_array_equal(out["vp"], np.full_like(mats["C"], 12.0))
    np.testing.assert_array_equal(out["enabled"], np.ones_like(mats["C"], dtype=bool))
    np.testing.assert_array_equal(out["threshold_ok"], mats["C"] < 12.0)
    np.testing.assert_array_equal(out["gated"], mats["C"] < 12.0)


def test_postprocess_avg_respects_use_available_bars():
    mats = _base_mats()
    mats["C"] = np.array(
        [
            [10.0, np.nan],
            [20.0, 40.0],
            [30.0, 50.0],
            [40.0, 60.0],
            [50.0, 70.0],
        ],
        dtype=np.float64,
    )

    out_true = resolve_library(
        {"avg_c": "Avg(C, 3)"}, mats, use_available_bars=True, dtype=np.float64
    )
    out_false = resolve_library(
        {"avg_c": "Avg(C, 3)"}, mats, use_available_bars=False, dtype=np.float64
    )

    expected_true = _sma_2d(mats["C"], 3, np.float64, use_available_bars=True)
    expected_false = _sma_2d(mats["C"], 3, np.float64, use_available_bars=False)
    np.testing.assert_allclose(out_true["avg_c"], expected_true, equal_nan=True)
    np.testing.assert_allclose(out_false["avg_c"], expected_false, equal_nan=True)


def test_rank_inputs_can_require_full_window_without_changing_non_rank_postprocess():
    mats = _base_mats()

    default = resolve_library(
        {
            "rank_input": "Avg(C, 3)",
            "ranked": "#rank(Avg(C, 3))",
            "ranked_alias": "#rank(rank_input)",
            "plain_avg": "Avg(C, 3)",
        },
        mats,
        rank_mode="realtest",
        use_available_bars=True,
        rank_inputs_require_full_window=False,
        dtype=np.float64,
    )
    rank_full = resolve_library(
        {
            "rank_input": "Avg(C, 3)",
            "ranked": "#rank(Avg(C, 3))",
            "ranked_alias": "#rank(rank_input)",
            "plain_avg": "Avg(C, 3)",
        },
        mats,
        rank_mode="realtest",
        use_available_bars=True,
        rank_inputs_require_full_window=True,
        dtype=np.float64,
    )

    assert np.isfinite(default["ranked"][0]).all()
    assert np.isnan(rank_full["ranked"][0]).all()
    assert np.isnan(rank_full["ranked"][1]).all()
    assert np.isfinite(rank_full["ranked"][2]).all()
    assert np.isfinite(default["ranked_alias"][0]).all()
    assert np.isnan(rank_full["ranked_alias"][0]).all()
    assert np.isnan(rank_full["ranked_alias"][1]).all()
    assert np.isfinite(rank_full["ranked_alias"][2]).all()
    np.testing.assert_allclose(
        default["rank_input"], rank_full["rank_input"], equal_nan=True
    )
    np.testing.assert_allclose(
        default["plain_avg"], rank_full["plain_avg"], equal_nan=True
    )


def test_roll_sum_use_available_bars():
    arr = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ],
        dtype=np.float64,
    )
    out_true = _roll_sum_2d(arr, 3, np.float64, use_available_bars=True)
    out_false = _roll_sum_2d(arr, 3, np.float64, use_available_bars=False)
    np.testing.assert_allclose(
        out_true, np.array([[1.0, 2.0], [4.0, 6.0], [9.0, 12.0]]), equal_nan=True
    )
    np.testing.assert_allclose(
        out_false,
        np.array([[np.nan, np.nan], [np.nan, np.nan], [9.0, 12.0]], dtype=np.float64),
        equal_nan=True,
    )


def test_stddev_use_available_bars():
    arr = np.array(
        [
            [1.0],
            [3.0],
            [5.0],
        ],
        dtype=np.float64,
    )
    out_true = _stddev_2d(arr, 3, np.float64, use_available_bars=True)
    out_false = _stddev_2d(arr, 3, np.float64, use_available_bars=False)

    assert np.isnan(out_true[0, 0])
    assert out_true[1, 0] == pytest.approx(1.0)
    assert out_true[2, 0] == pytest.approx(np.sqrt(8.0 / 3.0))
    assert np.isnan(out_false[0, 0])
    assert np.isnan(out_false[1, 0])
    assert out_false[2, 0] == pytest.approx(np.sqrt(8.0 / 3.0))


def test_apply_post_process_sum_forwards_flag():
    mats = {key: value[:3].copy() for key, value in _base_mats().items()}
    mats["C"] = np.array(
        [
            [10.0, np.nan],
            [20.0, 40.0],
            [30.0, 50.0],
        ],
        dtype=np.float64,
    )

    out_true = resolve_library(
        {"s": "Sum(C, 3)"}, mats, use_available_bars=True, dtype=np.float64
    )
    out_false = resolve_library(
        {"s": "Sum(C, 3)"}, mats, use_available_bars=False, dtype=np.float64
    )

    expected_true = _roll_sum_2d(mats["C"], 3, np.float64, use_available_bars=True)
    expected_false = _roll_sum_2d(mats["C"], 3, np.float64, use_available_bars=False)
    np.testing.assert_allclose(out_true["s"], expected_true, equal_nan=True)
    np.testing.assert_allclose(out_false["s"], expected_false, equal_nan=True)


def test_postprocess_rsi_respects_use_available_bars_flag():
    mats = _base_mats()
    out_true = resolve_library(
        {"price": "C + V", "r": "RSI(price, 3)"},
        mats,
        use_available_bars=True,
        dtype=np.float64,
    )
    out_false = resolve_library(
        {"price": "C + V", "r": "RSI(price, 3)"},
        mats,
        use_available_bars=False,
        dtype=np.float64,
    )

    price = mats["C"] + mats["V"]
    expected_true = _rsi_wilder_2d(
        price.astype(np.float64), 3, np.float64, use_available_bars=True
    )
    expected_false = _rsi_wilder_2d(
        price.astype(np.float64), 3, np.float64, use_available_bars=False
    )
    np.testing.assert_allclose(out_true["r"], expected_true, equal_nan=True)
    np.testing.assert_allclose(out_false["r"], expected_false, equal_nan=True)


def test_ema_non_close_source_falls_through_to_postprocess_path():
    requests, _, classifications = preprocess_library({"x": "EMA(H, 20)"})
    assert classifications["x"] == "post_process"
    assert requests.get("ema", set()) == set()


def test_atr_post_process_raises_helpful_error():
    mats = _base_mats()
    with pytest.raises(ValueError, match="requires H, L, and C as sources"):
        resolve_library(
            {"price": "C + V", "x": "ATR(price, 14)"},
            mats,
            dtype=np.float64,
        )


def test_substitute_scalars_folds_arithmetic_on_number_literals():
    """Ensure ``period + 5`` with ``period=20`` folds into ``Number(25)``."""
    requests, parsed, classifications = preprocess_library(
        {"period": 20, "x": "MA(C, period + 5)"}
    )

    ast = parsed["x"]
    assert isinstance(ast, FuncCall)
    # The second argument should be Number(25), not a BinOp
    assert isinstance(
        ast.args[1], Number
    ), f"Expected Number after constant folding, got {type(ast.args[1]).__name__}"
    assert int(ast.args[1].value) == 25
    # And we should have a request for MA with period 25
    assert 25 in requests.get("ma", set())


def test_substitute_scalars_folds_nested_arithmetic():
    """Nested ``(a * b) + k`` with all scalars should fully fold."""
    requests, parsed, _ = preprocess_library(
        {"a": 2, "b": 10, "k": 5, "x": "MA(C, a * b + k)"}
    )
    ast = parsed["x"]
    assert isinstance(ast, FuncCall)
    assert isinstance(ast.args[1], Number)
    assert int(ast.args[1].value) == 25
    assert 25 in requests.get("ma", set())


def test_const_fold_abs_pow_min_max_sqr_round():
    assert _try_const_fold(FuncCall("abs", (Number(-5.0),))) == Number(5.0)
    assert _try_const_fold(FuncCall("pow", (Number(2.0), Number(3.0)))) == Number(8.0)
    assert _try_const_fold(FuncCall("min", (Number(3.0), Number(7.0)))) == Number(3.0)
    assert _try_const_fold(FuncCall("max", (Number(3.0), Number(7.0)))) == Number(7.0)
    assert _try_const_fold(FuncCall("sqr", (Number(4.0),))) == Number(16.0)
    assert _try_const_fold(FuncCall("round", (Number(3.6),))) == Number(4.0)
    assert _try_const_fold(FuncCall("round", (Number(3.14159), Number(2.0)))) == Number(
        round(3.14159, 2)
    )


def test_const_fold_safe_exception_handling():
    sqrt_neg = FuncCall("sqrt", (Number(-5.0),))
    log_zero = FuncCall("log", (Number(0.0),))
    assert _try_const_fold(sqrt_neg) == sqrt_neg
    assert _try_const_fold(log_zero) == log_zero


def test_substitute_scalars_folds_funccall():
    ast = FuncCall("abs", (FuncCall("round", (Variable("n"),)),))
    out = substitute_scalars(ast, {"n": -0.4})
    assert out == Number(0.0)


def test_indicator_request_collection_complex_expression():
    """Plan test #2: ATR(30) / MA(C, 20) should collect both atr and ma requests."""
    requests, _, _ = preprocess_library({"x": "ATR(30) / MA(C, 20)"})
    assert 30 in requests.get("atr", set())
    assert 20 in requests.get("ma", set())


def test_dollar_indicator_collection():
    """Plan test #3: #rank(MA(V*C, 25)) should collect ma_dollar_25."""
    from photontest.engine.library import collect_library_indicator_requests
    from photontest.expr_parser import parse_expression

    ast = parse_expression("#rank(MA(V*C, 25))")
    names = collect_library_indicator_requests(ast)
    assert "ma_dollar_25" in names


def test_volume_indicator_collection():
    """Plan test #4: MA(V, 10) should collect ma_volume_10."""
    from photontest.engine.library import collect_library_indicator_requests
    from photontest.expr_parser import parse_expression

    ast = parse_expression("MA(V, 10)")
    names = collect_library_indicator_requests(ast)
    assert "ma_volume_10" in names


def test_ta_indicator_collection_and_resolution():

    mats = _base_mats()
    ast = parse_expression("ta.rsi(2)")
    names = collect_library_indicator_requests(ast)
    assert any(name.startswith("ta__rsi__") for name in names)

    dates = pd.date_range("2024-01-01", periods=mats["C"].shape[0], freq="D")
    symbols = ["AAA", "BBB"]
    rows = []
    for col_idx, symbol in enumerate(symbols):
        for row_idx, date in enumerate(dates):
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "O": float(mats["O"][row_idx, col_idx]),
                    "H": float(mats["H"][row_idx, col_idx]),
                    "L": float(mats["L"][row_idx, col_idx]),
                    "C": float(mats["C"][row_idx, col_idx]),
                    "V": float(mats["V"][row_idx, col_idx]),
                }
            )
    df = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    cache = SharedDataCache.from_df(df, dtype="float32")
    requests, parsed, classifications = preprocess_library({"x": "ta.rsi(2)"})
    ind = IndicatorCacheV2.from_cache(cache, requests)
    base = {"O": cache.O, "H": cache.H, "L": cache.L, "C": cache.C, "V": cache.V}
    base.update(ind.matrices)
    out = resolve_library(
        {"x": "ta.rsi(2)"},
        base,
        symbols=cache.symbols,
        parsed_asts=parsed,
        classifications=classifications,
        dtype=np.float64,
    )
    assert out["x"].shape == mats["C"].shape
    assert np.isfinite(out["x"][-1]).any()


def test_ta_keyword_and_positional_calls_share_one_request_identity():
    left = collect_library_indicator_requests(parse_expression("ta.rsi(2)"))
    right = collect_library_indicator_requests(parse_expression("ta.rsi(length=2)"))
    assert left == right


def test_ta_nonleading_keyword_argument_keeps_keyword_binding_in_matrix_name():
    assert _ta_func_signature("rsi") is not None

    ast = parse_expression("ta.rsi(scalar=200)")
    matrix_name = ta_ast_to_matrix_name(str(ast.name), list(ast.args))

    assert matrix_name is not None

    spec = ta_spec_from_matrix_name(matrix_name)
    assert spec is not None
    assert spec.args == ()
    assert spec.kwargs == (("scalar", 200),)


def test_ta_keyword_arguments_are_applied_at_runtime():
    assert _ta_func_signature("rsi") is not None

    mats = _base_mats()
    dates = pd.date_range("2024-01-01", periods=mats["C"].shape[0], freq="D")
    symbols = ["AAA", "BBB"]
    rows = []
    for col_idx, symbol in enumerate(symbols):
        for row_idx, date in enumerate(dates):
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "O": float(mats["O"][row_idx, col_idx]),
                    "H": float(mats["H"][row_idx, col_idx]),
                    "L": float(mats["L"][row_idx, col_idx]),
                    "C": float(mats["C"][row_idx, col_idx]),
                    "V": float(mats["V"][row_idx, col_idx]),
                }
            )
    df = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    cache = SharedDataCache.from_df(df, dtype="float32")

    def _resolve(expr: str) -> np.ndarray:
        requests, parsed, classifications = preprocess_library({"x": expr})
        ind = IndicatorCacheV2.from_cache(cache, requests)
        base = {"O": cache.O, "H": cache.H, "L": cache.L, "C": cache.C, "V": cache.V}
        base.update(ind.matrices)
        out = resolve_library(
            {"x": expr},
            base,
            symbols=cache.symbols,
            parsed_asts=parsed,
            classifications=classifications,
            dtype=np.float64,
        )
        return out["x"]

    baseline = _resolve("ta.rsi(2)")
    scaled = _resolve("ta.rsi(length=2, scalar=200)")

    np.testing.assert_allclose(
        scaled, baseline * 2.0, atol=1e-7, rtol=1e-7, equal_nan=True
    )


def test_ta_timeframe_wrapped_close_input_normalizes_to_same_request_identity():
    left = collect_library_indicator_requests(parse_expression("Daily(ta.rsi(2))"))
    right = collect_library_indicator_requests(parse_expression("ta.rsi(Daily(C), 2)"))
    assert left == right


def test_cross_sectional_ops_work_over_ta_outputs():

    mats = _base_mats()
    dates = pd.date_range("2024-01-01", periods=mats["C"].shape[0], freq="D")
    symbols = ["AAA", "BBB"]
    rows = []
    for col_idx, symbol in enumerate(symbols):
        for row_idx, date in enumerate(dates):
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "O": float(mats["O"][row_idx, col_idx]),
                    "H": float(mats["H"][row_idx, col_idx]),
                    "L": float(mats["L"][row_idx, col_idx]),
                    "C": float(mats["C"][row_idx, col_idx]),
                    "V": float(mats["V"][row_idx, col_idx]),
                }
            )
    df = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    cache = SharedDataCache.from_df(df, dtype="float32")
    requests, parsed, classifications = preprocess_library({"x": "#rank(ta.rsi(2))"})
    ind = IndicatorCacheV2.from_cache(cache, requests)
    base = {"O": cache.O, "H": cache.H, "L": cache.L, "C": cache.C, "V": cache.V}
    base.update(ind.matrices)
    out = resolve_library(
        {"x": "#rank(ta.rsi(2))"},
        base,
        symbols=cache.symbols,
        parsed_asts=parsed,
        classifications=classifications,
        dtype=np.float64,
    )
    assert out["x"].shape == mats["C"].shape
    assert np.nanmax(out["x"]) >= 1.0


def test_invalid_ta_field_access_raises_clear_error():

    mats = _base_mats()
    dates = pd.date_range("2024-01-01", periods=mats["C"].shape[0], freq="D")
    symbols = ["AAA", "BBB"]
    rows = []
    for col_idx, symbol in enumerate(symbols):
        for row_idx, date in enumerate(dates):
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "O": float(mats["O"][row_idx, col_idx]),
                    "H": float(mats["H"][row_idx, col_idx]),
                    "L": float(mats["L"][row_idx, col_idx]),
                    "C": float(mats["C"][row_idx, col_idx]),
                    "V": float(mats["V"][row_idx, col_idx]),
                }
            )
    df = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    cache = SharedDataCache.from_df(df, dtype="float32")
    requests, parsed, classifications = preprocess_library(
        {"x": "ta.kc(2, 1.5).not_a_field"}
    )
    with pytest.raises(ValueError, match="Available columns"):
        IndicatorCacheV2.from_cache(cache, requests)


def test_single_output_ta_field_access_raises_clear_error():

    mats = _base_mats()
    dates = pd.date_range("2024-01-01", periods=mats["C"].shape[0], freq="D")
    symbols = ["AAA", "BBB"]
    rows = []
    for col_idx, symbol in enumerate(symbols):
        for row_idx, date in enumerate(dates):
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "O": float(mats["O"][row_idx, col_idx]),
                    "H": float(mats["H"][row_idx, col_idx]),
                    "L": float(mats["L"][row_idx, col_idx]),
                    "C": float(mats["C"][row_idx, col_idx]),
                    "V": float(mats["V"][row_idx, col_idx]),
                }
            )
    df = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    cache = SharedDataCache.from_df(df, dtype="float32")
    requests, parsed, classifications = preprocess_library({"x": "ta.rsi(2).upper"})
    with pytest.raises(
        ValueError, match="Single-output indicators use no field accessor"
    ):
        IndicatorCacheV2.from_cache(cache, requests)


def test_multi_output_ta_field_access_resolves_runtime_matrices():

    mats = _base_mats()
    dates = pd.date_range("2024-01-01", periods=mats["C"].shape[0], freq="D")
    symbols = ["AAA", "BBB"]
    rows = []
    for col_idx, symbol in enumerate(symbols):
        for row_idx, date in enumerate(dates):
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "O": float(mats["O"][row_idx, col_idx]),
                    "H": float(mats["H"][row_idx, col_idx]),
                    "L": float(mats["L"][row_idx, col_idx]),
                    "C": float(mats["C"][row_idx, col_idx]),
                    "V": float(mats["V"][row_idx, col_idx]),
                }
            )
    df = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    cache = SharedDataCache.from_df(df, dtype="float32")
    requests, parsed, classifications = preprocess_library(
        {
            "kc_upper": "ta.kc(2, 1.5).upper",
            "macd_signal": "ta.macd(2, 3, 2).signal",
        }
    )
    ind = IndicatorCacheV2.from_cache(cache, requests)
    base = {"O": cache.O, "H": cache.H, "L": cache.L, "C": cache.C, "V": cache.V}
    base.update(ind.matrices)
    out = resolve_library(
        {
            "kc_upper": "ta.kc(2, 1.5).upper",
            "macd_signal": "ta.macd(2, 3, 2).signal",
        },
        base,
        symbols=cache.symbols,
        parsed_asts=parsed,
        classifications=classifications,
        dtype=np.float64,
    )

    assert out["kc_upper"].shape == mats["C"].shape
    assert out["macd_signal"].shape == mats["C"].shape
    assert np.isfinite(out["kc_upper"]).any()
    assert np.isfinite(out["macd_signal"]).any()


def test_volume_dependent_ta_indicators_return_nan_when_volume_is_missing():

    mats = _base_mats()
    mats["V"] = np.zeros_like(mats["V"], dtype=np.float64)
    dates = pd.date_range("2024-01-01", periods=mats["C"].shape[0], freq="D")
    symbols = ["AAA", "BBB"]
    rows = []
    for col_idx, symbol in enumerate(symbols):
        for row_idx, date in enumerate(dates):
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "O": float(mats["O"][row_idx, col_idx]),
                    "H": float(mats["H"][row_idx, col_idx]),
                    "L": float(mats["L"][row_idx, col_idx]),
                    "C": float(mats["C"][row_idx, col_idx]),
                    "V": float(mats["V"][row_idx, col_idx]),
                }
            )
    df = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    cache = SharedDataCache.from_df(df, dtype="float32")
    requests, parsed, classifications = preprocess_library({"x": "ta.cmf(2)"})
    ind = IndicatorCacheV2.from_cache(cache, requests)
    base = {"O": cache.O, "H": cache.H, "L": cache.L, "C": cache.C, "V": cache.V}
    base.update(ind.matrices)
    out = resolve_library(
        {"x": "ta.cmf(2)"},
        base,
        symbols=cache.symbols,
        parsed_asts=parsed,
        classifications=classifications,
        dtype=np.float64,
    )
    assert np.isnan(out["x"]).all()


def test_library_extern_can_collect_nested_ta_requests():
    names = collect_library_indicator_requests(
        parse_expression("Extern(SPY, ta.rsi(2))")
    )
    assert any(name.startswith("ta__rsi__") for name in names)


def test_grouped_cross_sectional_ops_use_sector_and_industry_codes():
    mats = _base_mats()
    sector = np.asarray(
        [
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 1.0],
        ],
        dtype=np.float64,
    )
    industry = np.asarray(
        [
            [1.0, 2.0],
            [1.0, 2.0],
            [1.0, 2.0],
            [1.0, 2.0],
            [1.0, 2.0],
        ],
        dtype=np.float64,
    )
    base = dict(mats)
    base["sector"] = sector
    base["industry"] = industry
    out = resolve_library(
        {
            "sector_avg": "#bysect(#avg(C))",
            "industry_rank": "#byindu(#rank(C))",
            "date_once": "#oneperdate(C)",
            "sym_once": "#onepersym(C)",
        },
        base,
        symbols=["AAA", "BBB"],
        dtype=np.float64,
    )
    expected_avg = np.broadcast_to(
        np.nanmean(mats["C"], axis=1, keepdims=True), mats["C"].shape
    )
    np.testing.assert_allclose(out["sector_avg"], expected_avg, equal_nan=True)
    np.testing.assert_allclose(
        out["industry_rank"], np.ones_like(mats["C"]), equal_nan=True
    )
    np.testing.assert_allclose(
        out["date_once"][:, 0], out["date_once"][:, 1], equal_nan=True
    )
    np.testing.assert_allclose(
        out["sym_once"][0, :], out["sym_once"][-1, :], equal_nan=True
    )


def test_cross_universe_correlation_family_uses_filtered_shared_data():
    expr = np.asarray(
        [
            [1.0, 1.0, 4.0],
            [2.0, 2.0, 3.0],
            [3.0, 3.0, 2.0],
            [4.0, 4.0, 1.0],
        ]
    )
    selected = np.asarray([[1.0, 0.0, 1.0]] * 4)
    base = {"C": expr, "selected": selected}
    out = resolve_library(
        {
            "avg": "CorrelAvg(selected, C, 4)",
            "med": "CorrelMed(selected, C, 4)",
            "min": "CorrelMin(selected, C, 4)",
            "max": "CorrelMax(selected, C, 4)",
            "min_sym": "CorrMinSym(selected, C, 4)",
            "max_sym": "CorrelMaxSym(selected, C, 4)",
        },
        base,
        symbols=["AAA", "BBB", "CCC"],
        dtype=np.float64,
    )
    np.testing.assert_allclose(out["avg"][-1], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(out["med"][-1], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(out["min"][-1], [-1.0, -1.0, -1.0])
    np.testing.assert_allclose(out["max"][-1], [1.0, 1.0, 1.0])
    np.testing.assert_allclose(out["min_sym"][-1], [3.0, 3.0, 1.0])
    np.testing.assert_allclose(out["max_sym"][-1], [1.0, 1.0, 3.0])
    assert np.isnan(out["avg"][:3]).all()


def test_cross_universe_correlation_supports_spearman_and_refuses_log_side_effect():
    expr = np.asarray([[1.0, 4.0], [4.0, 3.0], [9.0, 2.0], [16.0, 1.0]])
    base = {"C": expr, "selected": np.ones_like(expr)}
    out = resolve_library(
        {"rank_min": "CorrelMin(selected, C, 4, 1, 0)"},
        base,
        symbols=["AAA", "BBB"],
        dtype=np.float64,
    )
    np.testing.assert_allclose(out["rank_min"][-1], [-1.0, -1.0])
    with pytest.raises(Exception, match="correlation log"):
        resolve_library(
            {"bad": "CorrelAvg(selected, C, 4, 0, 1)"},
            base,
            symbols=["AAA", "BBB"],
            dtype=np.float64,
        )


def test_scalar_param_library_collision_raises():
    """Plan test #6: Library scalar and parameter with different values raises."""
    with pytest.raises(ValueError, match="Conflicting scalar value"):
        preprocess_library(
            {"vp": 30, "x": "MA(C, vp)"},
            parameters={"vp": 50},
        )


def test_missing_precomputed_indicator_error_has_hint():
    with pytest.raises(
        Exception, match=r"did you forget to pre-compute indicator 'rsi_14'\?"
    ):
        resolve_library({"x": "rsi_14"}, _base_mats(), dtype=np.float64)


def test_resolve_library_constant_folding_end_to_end():
    """Full pipeline: ``Sum(C, period + 2)`` with constant folding resolves correctly."""
    mats = _base_mats()

    # Use preprocess_library to perform scalar substitution + constant folding,
    # then resolve_library with the pre-parsed/classified ASTs.
    requests, parsed, classifications = preprocess_library(
        {"period": 0, "x": "Sum(C, period + 2)"}
    )
    out = resolve_library(
        {"x": "Sum(C, period + 2)"},
        mats,
        parsed_asts=parsed,
        classifications=classifications,
        dtype=np.float64,
    )
    expected = _roll_sum_2d(mats["C"].astype(np.float64), 2, np.float64)
    np.testing.assert_allclose(out["x"], expected, equal_nan=True)


def test_rts_min_barnum_period_reaches_tf_preparation():
    from photontest.expr_parser import parse_expression
    from photontest.tf_resolve import evaluate_tf_expressions

    index = pd.MultiIndex.from_product([pd.date_range('2025-01-01', periods=8), ['AAA']],
                                      names=['date', 'symbol'])
    data = pd.DataFrame({'O': 10., 'H': np.arange(10., 18.), 'L': 2., 'C': 10., 'V': 100.}, index=index)
    expressions = {name: parse_expression(f'Highest(H, {name}(bar_num, 7)) / Lowest(L, {name}(bar_num, 7)) > 3')
                   for name in ['min', 'rt_min']}
    actual = evaluate_tf_expressions(data, expressions, ['AAA'], dtype='float64', strict=True)
    np.testing.assert_array_equal(actual['rt_min'], actual['min'])
    np.testing.assert_array_equal(actual['rt_min'], np.ones((8, 1)))
