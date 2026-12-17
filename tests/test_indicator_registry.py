"""Tests for the centralized indicator registry.

These cover the registry's contract directly: AST naming, flat-name request
parsing, parser-synonym interaction, and post-process signature validation.
"""

from __future__ import annotations

from photontest.engine.indicator_registry import (
    INDICATOR_REGISTRY,
    ast_to_indicator_name,
    indicator_name_to_request,
    postprocess_signature,
)
from photontest.expr_ast import BinOp, FuncCall, Number, Variable
from photontest.expr_parser import parse_expression


def test_registry_roundtrip():
    cases = [
        ("ma", [Number(20.0)], "ma_20", {"ma": {20}}),
        ("ma", [Variable("C"), Number(20.0)], "ma_20", {"ma": {20}}),
        ("ma", [Variable("V"), Number(20.0)], "ma_volume_20", {"ma_volume": {20}}),
        (
            "ma",
            [BinOp("*", Variable("C"), Variable("V")), Number(20.0)],
            "ma_dollar_20",
            {"ma_dollar": {20}},
        ),
        (
            "ma",
            [BinOp("*", Variable("V"), Variable("C")), Number(20.0)],
            "ma_dollar_20",
            {"ma_dollar": {20}},
        ),
        ("ema", [Number(20.0)], "ema_20", {"ema": {20}}),
        ("rsi", [Number(14.0)], "rsi_14", {"rsi": {14}}),
        ("atr", [Number(14.0)], "atr_14", {"atr": {14}}),
        ("roc", [Number(5.0)], "roc_5", {"roc": {5}}),
        ("ker", [Number(10.0)], "ker_10", {"ker": {10}}),
        ("ker", [Variable("C"), Number(10.0)], "ker_10", {"ker": {10}}),
        ("adx", [Number(14.0)], "adx_14", {"adx": {14}}),
        ("cci", [Number(14.0)], "cci_14", {"cci": {14}}),
        ("athc", [], "athc", {"athc": True}),
        ("highest", [Number(10.0)], "highest_H_10", {"highest_base": {"H": {10}}}),
        ("lowest", [Number(10.0)], "lowest_L_10", {"lowest_base": {"L": {10}}}),
        ("stddev", [Number(20.0)], "stddev_C_20", {"stddev_base": {"C": {20}}}),
        ("sumsq", [Number(20.0)], "sumsq_C_20", {"sumsq_base": {"C": {20}}}),
        ("kurtosis", [Number(20.0)], "kurtosis_C_20", {"kurtosis_base": {"C": {20}}}),
        ("skewness", [Number(20.0)], "skewness_C_20", {"skewness_base": {"C": {20}}}),
        ("rsquared", [Number(20.0)], "rsquared_C_20", {"rsquared_base": {"C": {20}}}),
        ("macd", [Number(12.0), Number(26.0)], "macd_12_26", {"macd": {(12, 26)}}),
        (
            "macds",
            [Number(12.0), Number(26.0), Number(9.0)],
            "macds_12_26_9",
            {"macds": {(12, 26, 9)}},
        ),
        (
            "macdh",
            [Number(12.0), Number(26.0), Number(9.0)],
            "macdh_12_26_9",
            {"macdh": {(12, 26, 9)}},
        ),
    ]

    for func_name, args, expected_name, expected_request in cases:
        assert func_name in INDICATOR_REGISTRY
        name = ast_to_indicator_name(func_name, args)
        assert name == expected_name
        assert indicator_name_to_request(name) == expected_request


def test_sum_and_avg_never_generate_indicator_names():
    assert ast_to_indicator_name("sum", [Variable("C"), Number(10.0)]) is None
    assert ast_to_indicator_name("avg", [Variable("C"), Number(10.0)]) is None


def test_tr_alias_roundtrip():
    assert ast_to_indicator_name("tr", []) == "TR"
    assert ast_to_indicator_name("truerange", []) == "TR"
    assert indicator_name_to_request("TR") == {"truerange": True}


def test_volrank_roundtrip():
    assert ast_to_indicator_name("volrank", [Number(20.0)]) == "vol_rank_20"
    assert ast_to_indicator_name("volrank", [Variable("V"), Number(50.0)]) == "vol_rank_50"
    assert indicator_name_to_request("vol_rank_20") == {"vol_rank": {20}}


def test_min_barnum_period_roundtrip_for_base_indicators():
    period = FuncCall("min", (Variable("bar_num"), Number(7.0)))

    highest = ast_to_indicator_name("highest", [Variable("H"), period])
    lowest = ast_to_indicator_name("lowest", [Variable("L"), period])

    # Native g_hi_minbn/g_lo_minbn (E2): min(BarNum, n) reads available-bar windows.
    assert highest == "highest_H_7_avail"
    assert indicator_name_to_request(highest) == {"highest_base": {"H": {7}}}
    assert lowest == "lowest_L_7_avail"
    assert indicator_name_to_request(lowest) == {"lowest_base": {"L": {7}}}


def test_avail_indicator_name_maps_to_base_request():
    assert indicator_name_to_request("highest_H_30_avail") == {"highest_base": {"H": {30}}}
    assert indicator_name_to_request("ma_dollar_25_avail") == {"ma_dollar": {25}}


def test_high_value_slice2_roundtrips():
    cases = [
        ("hma", [Number(20.0)], "hma_20", {"hma": {20}}),
        ("kama", [Number(20.0)], "kama_20", {"kama": {20}}),
        ("aema", [Number(20.0)], "aema_20", {"aema": {20}}),
        ("zlema", [Number(20.0)], "zlema_20", {"zlema": {20}}),
        ("mfi", [Number(14.0)], "mfi_14", {"mfi": {14}}),
        ("cmf", [Number(20.0)], "cmf_20", {"cmf": {20}}),
        ("adl", [], "adl", {"adl": True}),
        ("crsi", [Number(3.0), Number(2.0), Number(20.0)], "crsi_3_2_20", {"crsi": {(3, 2, 20)}}),
        (
            "stochrsi",
            [Number(14.0), Number(14.0), Number(3.0)],
            "stochrsi_14_14_3_3",
            {"stochrsi": {(14, 14, 3, 3)}},
        ),
        (
            "supertrend",
            [Number(7.0), Number(3.0)],
            "supertrend_7_3.0",
            {"supertrend": {(7, 3.0)}},
        ),
        (
            "sar",
            [Number(0.02), Number(0.2)],
            "sar_0.02_0.2",
            {"sar": {(0.02, 0.2)}},
        ),
    ]

    for func_name, args, expected_name, expected_request in cases:
        assert ast_to_indicator_name(func_name, args) == expected_name
        assert indicator_name_to_request(expected_name) == expected_request


def test_helper_indicator_roundtrips():
    assert ast_to_indicator_name("ker", [Number(10.0)]) == "ker_10"
    assert ast_to_indicator_name("ker", [Variable("C"), Number(10.0)]) == "ker_10"
    assert indicator_name_to_request("ker_10") == {"ker": {10}}
    assert ast_to_indicator_name("athc", []) == "athc"
    assert indicator_name_to_request("athc") == {"athc": True}


def test_beta_roundtrip_for_simple_base_pairs():
    name = ast_to_indicator_name("beta", [Variable("C"), Variable("O"), Number(20.0)])
    assert name == "beta_C_O_20"
    assert indicator_name_to_request(name) == {"beta_base": {("C", "O"): {20}}}


def test_spearman_roundtrip_for_simple_base_pairs():
    name = ast_to_indicator_name("spearman", [Variable("C"), Variable("O"), Number(20.0)])
    assert name == "spearman_C_O_20"
    assert indicator_name_to_request(name) == {"spearman_base": {("C", "O"): {20}}}


def test_stderr_roundtrip_for_simple_base_forms():
    name_series = ast_to_indicator_name("stderr", [Variable("C"), Number(20.0)])
    assert name_series == "stderr_C_20"
    assert indicator_name_to_request(name_series) == {"stderr_base": {"C": {20}}}

    name_pair = ast_to_indicator_name("stderr", [Variable("C"), Variable("O"), Number(20.0)])
    assert name_pair == "stderr_C_O_20"
    assert indicator_name_to_request(name_pair) == {"stderr_pair_base": {("C", "O"): {20}}}


def test_func_synonyms_resolve_to_registry():
    cases = [
        ("stdev(C, 20)", "stddev", "stddev_C_20"),
        ("hhv(10)", "highest", "highest_H_10"),
        ("llv(10)", "lowest", "lowest_L_10"),
        ("rsif(C, 14)", "rsi", "rsi_14"),
    ]

    for text, expected_func, expected_name in cases:
        parsed = parse_expression(text)
        assert isinstance(parsed, FuncCall)
        assert parsed.name == expected_func
        assert ast_to_indicator_name(parsed.name, list(parsed.args)) == expected_name


def test_postprocess_signature_rejects_nonpositive_period():
    assert postprocess_signature("ma", (Variable("C"), Number(0.0))) is None
    assert postprocess_signature("ma", (Variable("C"), Number(-1.0))) is None
    assert postprocess_signature("ma", (Variable("C"), Number(2.5))) is None


def test_rrsi_postprocess_signature_uses_implicit_close_source():
    sig = postprocess_signature("rrsi", (Number(14.0), Variable("target")))
    assert sig is not None
    inner, params = sig
    assert isinstance(inner, Variable)
    assert inner.name == "C"
    assert params == (14, Variable("target"))
