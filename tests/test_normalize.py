from __future__ import annotations

from photontest.normalize import normalize_expression


def test_photontest_source_ohlcv_only() -> None:
    assert normalize_expression("Close > ma_20", source="photontest") == "C > ma_20"
    assert normalize_expression("volume > 1", source="photontest") == "V > 1"


def test_realtest_full_pipeline_bug7_ma_highest_lowest() -> None:
    assert normalize_expression("MA(Close, MIN(BarNum, 20))", source="realtest", resolve_functions=True) == "ma_20_avail"
    assert normalize_expression("MA(C, MIN(bar_num, 20))", source="realtest", resolve_functions=True) == "ma_20_avail"
    assert (
        normalize_expression("Highest(High, MIN(bar_num, 252))", source="realtest", resolve_functions=True)
        == "highest_H_252_avail"
    )
    assert (
        normalize_expression("Highest(H, MIN(BarNum, 252))", source="realtest", resolve_functions=True)
        == "highest_H_252_avail"
    )
    assert normalize_expression("Lowest(Low, MIN(BarNum, 10))", source="realtest", resolve_functions=True) == "lowest_L_10_avail"
    assert normalize_expression("Lowest(L, MIN(bar_num, 10))", source="realtest", resolve_functions=True) == "lowest_L_10_avail"
    assert normalize_expression("MA(Volume, MIN(BarNum, 5))", source="realtest", resolve_functions=True) == "ma_volume_5_avail"
    assert normalize_expression("MA(V, MIN(bar_num, 5))", source="realtest", resolve_functions=True) == "ma_volume_5_avail"
    # MA(O|H|L, min(BarNum, n)) keeps its field (no close-MA *_avail matrix).
    assert normalize_expression("MA(Open, MIN(BarNum, 7))", source="realtest", resolve_functions=True) == "MA(O, min(bar_num, 7))"
    assert normalize_expression("MA(O, MIN(BarNum, 7))", source="realtest", resolve_functions=True) == "MA(O, min(bar_num, 7))"


def test_realtest_ma_dollar_volume_close() -> None:
    assert normalize_expression("MA(V * C, MIN(bar_num, 3))", source="realtest", resolve_functions=True) == "ma_dollar_3_avail"
    assert (
        normalize_expression("MA(Volume * Close, MIN(BarNum, 3))", source="realtest", resolve_functions=True)
        == "ma_dollar_3_avail"
    )
    assert (
        normalize_expression("MA(Close * Volume, MIN(bar_num, 3))", source="realtest", resolve_functions=True)
        == "ma_dollar_3_avail"
    )


def test_realtest_resolve_functions_false_skips_ma_rewrite() -> None:
    out = normalize_expression("MA(C, MIN(BarNum, 20))", source="realtest", resolve_functions=False)
    assert out == "MA(C, min(bar_num, 20))"
    assert "ma_20_avail" not in out


def test_realtest_combined_positionsum_ordersum_case() -> None:
    assert "combined(" in normalize_expression("Combined(x)", source="realtest", resolve_functions=True).lower()
    assert "positionsum(" in normalize_expression("PositionSum(x)", source="realtest", resolve_functions=True).lower()
    assert "ordersum(" in normalize_expression("OrderSum(x)", source="realtest", resolve_functions=True).lower()


def test_realtest_space_form_cross_sectional_rank_normalizes() -> None:
    assert normalize_expression("#rank Extra <= 10", source="realtest", resolve_functions=True) == "#rank(Extra) <= 10"
    assert (
        normalize_expression(
            "#rank MA(turnover, smoothing_window) <= rank_limit",
            source="realtest",
            resolve_functions=True,
        )
        == "#rank(MA(turnover, smoothing_window)) <= rank_limit"
    )


def test_realtest_space_form_cross_sectional_sum_keeps_predicate_expression() -> None:
    assert (
        normalize_expression("#sum C and CanTrade", source="realtest", resolve_functions=True)
        == "#sum(C and CanTrade)"
    )
    assert (
        normalize_expression("#Sum C > C[10] and CanTrade", source="realtest", resolve_functions=True)
        == "#Sum(C > C[10] and CanTrade)"
    )


def test_ohlcv_preserves_compound_names() -> None:
    assert normalize_expression("volume_factor > 0") == "volume_factor > 0"
    assert normalize_expression("close_price > 0") == "close_price > 0"
    assert normalize_expression("high_water_mark") == "high_water_mark"


def test_ohlcv_replaces_standalone() -> None:
    assert normalize_expression("Volume > 0") == "V > 0"
    assert normalize_expression("Close * 2") == "C * 2"
    assert normalize_expression("Open + High - Low") == "O + H - L"


def test_bar_num_survives_ohlcv_then_normalizes() -> None:
    s = normalize_expression("MA(Close, MIN(BarNum, 20))", source="realtest", resolve_functions=True)
    assert s == "ma_20_avail"
    assert "BarNum" not in s
    assert "bar_num" not in s
