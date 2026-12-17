"""Comprehensive tests for photontest.ast_analysis.

All tests parse real expression strings via parse_expression() rather than
hand-constructing ASTs, so they exercise the full parser -> analysis pipeline.
"""
from __future__ import annotations

import pytest

from photontest.ast_analysis import (
    collect_cross_aggs,
    collect_functions,
    collect_indicators,
    collect_variables,
    max_offset,
    needs_position_context,
    validate,
)
from photontest.expr_parser import parse_expression


# ---------------------------------------------------------------------------
# collect_indicators
# ---------------------------------------------------------------------------

class TestCollectIndicators:
    """Detect indicator names while excluding OHLCV and position vars."""

    @pytest.mark.parametrize(
        "expr_text, expected",
        [
            # 1. Simple indicator references
            ("rsi_14", {"rsi_14"}),
            ("ma_20", {"ma_20"}),
            ("ema_12", {"ema_12"}),
            ("atr_14", {"atr_14"}),
            # 2. Multiple indicators in one expression
            ("rsi_14 < 30 & C > ma_20", {"rsi_14", "ma_20"}),
            # 7. Complex compound expression
            (
                "(rsi_14 < 30) & (C < ma_20) & (atr_14 > 0.5)",
                {"rsi_14", "ma_20", "atr_14"},
            ),
        ],
        ids=[
            "simple-rsi_14",
            "simple-ma_20",
            "simple-ema_12",
            "simple-atr_14",
            "multiple-rsi-and-ma",
            "complex-three-indicators",
        ],
    )
    def test_variable_style_indicators(self, expr_text: str, expected: set[str]):
        node = parse_expression(expr_text)
        assert collect_indicators(node) == expected

    @pytest.mark.parametrize(
        "expr_text, expected",
        [
            # 3. Function-call style indicators
            ("ma(C, 20)", {"ma_20"}),
            ("rsi(14)", {"rsi_14"}),
            ("ema(C, 12)", {"ema_12"}),
            ("NATR(14)", {"natr_14"}),
            ("HVOL(20)", {"hvol_20"}),
            ("DCTOP(20)", {"dctop_20"}),
            ("KCTOP(20, 2)", {"kctop_20_2.0"}),
            ("VolRank(V, 20)", {"vol_rank_20"}),
            ("TR()", {"TR"}),
            ("KER(10)", {"ker_10"}),
            ("ATHC()", {"athc"}),
            # 4. Highest/lowest patterns
            ("highest(H, 20)", {"highest_H_20"}),
            ("lowest(L, 10)", {"lowest_L_10"}),
        ],
        ids=[
            "func-ma_C_20",
            "func-rsi_14",
            "func-ema_C_12",
            "func-natr_14",
            "func-hvol_20",
            "func-dctop_20",
            "func-kctop_20_2",
            "func-volrank_V_20",
            "func-tr",
            "func-ker_10",
            "func-athc",
            "func-highest_H_20",
            "func-lowest_L_10",
        ],
    )
    def test_function_call_indicators(self, expr_text: str, expected: set[str]):
        node = parse_expression(expr_text)
        assert collect_indicators(node) == expected

    def test_helper_migration_function_call_indicators(self):
        node = parse_expression("KER(10) > 0.3 & ATHC() >= ATHC()[1]")
        assert collect_indicators(node) == {"ker_10", "athc"}

    def test_high_value_slice2_function_call_indicators(self):
        node = parse_expression(
            "HMA(20) > KAMA(20) & AEMA(20) > ZLEMA(20) & MFI(14) > 0 & CMF(20) == CMF(20) & "
            "ADL() == ADL() & CRSI(3, 2, 20) >= 0 & STOCHRSI(14, 14, 3) >= 0 & "
            "SuperTrend(7, 3) == SuperTrend(7, 3) & SAR(0.02, 0.2) == SAR(0.02, 0.2)"
        )
        assert collect_indicators(node) == {
            "hma_20",
            "kama_20",
            "aema_20",
            "zlema_20",
            "mfi_14",
            "cmf_20",
            "adl",
            "crsi_3_2_20",
            "stochrsi_14_14_3_3",
            "supertrend_7_3.0",
            "sar_0.02_0.2",
        }

    def test_beta_base_pair_function_call_indicator(self):
        node = parse_expression("Beta(C, O, 20) > 0")
        assert collect_indicators(node) == {"beta_C_O_20"}

    def test_regression_statistics_public_function_call_indicators(self):
        node = parse_expression(
            "RSquared(C, 20) >= 0 & Spearman(C, O, 20) <= 1 & "
            "StdErr(C, 20) >= 0 & StdErr(C, O, 20) >= 0 & "
            "Skewness(C, 20) >= -10 & Kurtosis(C, 20) >= -10 & SumSQ(C, 20) >= 0"
        )
        assert collect_indicators(node) == {
            "rsquared_C_20",
            "spearman_C_O_20",
            "stderr_C_20",
            "stderr_C_O_20",
            "skewness_C_20",
            "kurtosis_C_20",
            "sumsq_C_20",
        }

    @pytest.mark.parametrize(
        "expr_text",
        [
            # 5. OHLCV excluded
            "C > 100",
            "H > L",
            "V > 1000000",
            # 6. Position vars excluded
            "bars_held > 5",
            "fill_price * 0.95",
            # 8. No indicators at all
            "C > O",
        ],
        ids=[
            "ohlcv-C",
            "ohlcv-H-L",
            "ohlcv-V",
            "position-bars_held",
            "position-fill_price",
            "no-indicators-C-gt-O",
        ],
    )
    def test_no_indicators(self, expr_text: str):
        node = parse_expression(expr_text)
        assert collect_indicators(node) == set()


# ---------------------------------------------------------------------------
# collect_variables
# ---------------------------------------------------------------------------

class TestCollectVariables:
    """Collect all variable names including OHLCV."""

    @pytest.mark.parametrize(
        "expr_text, expected",
        [
            # 9. OHLCV included
            ("C > 100", {"C"}),
            # 10. Mix of OHLCV and indicators
            ("C > ma_20 & rsi_14 < 30", {"C", "ma_20", "rsi_14"}),
            # 11. Position variables
            ("bars_held > 5", {"bars_held"}),
            # 12. Nested inside function
            ("if(C > ma_20, rsi_14, atr_7)", {"C", "ma_20", "rsi_14", "atr_7"}),
            # 13. Offset variables deduplicated
            ("C[1] > C[2]", {"C"}),
        ],
        ids=[
            "ohlcv-C",
            "mixed-C-ma-rsi",
            "position-bars_held",
            "nested-if-function",
            "offset-deduplicated",
        ],
    )
    def test_collect_variables(self, expr_text: str, expected: set[str]):
        node = parse_expression(expr_text)
        assert collect_variables(node) == expected


# ---------------------------------------------------------------------------
# collect_functions
# ---------------------------------------------------------------------------

class TestCollectFunctions:
    """Collect all function names called."""

    @pytest.mark.parametrize(
        "expr_text, expected",
        [
            # 14. Simple function
            ("if(a, b, d)", {"if"}),
            # 15. Multiple / nested functions
            ("min(a, max(b, d))", {"min", "max"}),
            # 17. Function that maps to indicator
            ("ma(C, 20)", {"ma"}),
        ],
        ids=[
            "simple-if",
            "nested-min-max",
            "func-to-indicator-ma",
        ],
    )
    def test_functions_found(self, expr_text: str, expected: set[str]):
        node = parse_expression(expr_text)
        assert collect_functions(node) == expected

    def test_no_functions(self):
        # 16. No functions
        node = parse_expression("C > 100")
        assert collect_functions(node) == set()


# ---------------------------------------------------------------------------
# collect_cross_aggs
# ---------------------------------------------------------------------------

class TestCollectCrossAggs:
    """Detect cross-aggregation calls (#rank, #sum, #avg)."""

    @pytest.mark.parametrize(
        "expr_text, expected",
        [
            # 18. Simple cross-agg
            ("#rank(roc_20)", {"rank"}),
            # 19. Multiple cross-aggs
            ("#rank(x) + #sum(y)", {"rank", "sum"}),
        ],
        ids=["single-rank", "rank-plus-sum"],
    )
    def test_cross_aggs_found(self, expr_text: str, expected: set[str]):
        node = parse_expression(expr_text)
        assert collect_cross_aggs(node) == expected

    def test_no_cross_aggs(self):
        # 20. None present
        node = parse_expression("C > 100")
        assert collect_cross_aggs(node) == set()


# ---------------------------------------------------------------------------
# needs_position_context
# ---------------------------------------------------------------------------

class TestNeedsPositionContext:
    """Detect whether position-context variables are referenced."""

    @pytest.mark.parametrize(
        "expr_text",
        [
            # 22. bars_held
            "bars_held > 5",
            # 23. fill_price
            "fill_price * 0.95",
            # 23b. trailing watermark vars
            "high_since_entry > fill_price",
            # 24. Mixed with non-position vars
            "C > ma_20 & bars_held > 5",
            # 25. is_exit
            "if(is_exit, 0, fill_price)",
            # 25b. compatibility alias
            "trailing_high > C",
        ],
        ids=[
            "bars_held",
            "fill_price",
            "high_since_entry",
            "mixed-C-and-bars_held",
            "is_exit-and-fill_price",
            "trailing_high",
        ],
    )
    def test_needs_position_context_true(self, expr_text: str):
        node = parse_expression(expr_text)
        assert needs_position_context(node) is True

    @pytest.mark.parametrize(
        "expr_text",
        [
            # 21. Entry expression (no position vars)
            "C > ma_20",
            # 26. Pure indicator expression
            "rsi_14 < 30",
            # Plain OHLCV
            "C > O",
        ],
        ids=[
            "entry-C-gt-ma",
            "indicator-only",
            "ohlcv-only",
        ],
    )
    def test_needs_position_context_false(self, expr_text: str):
        node = parse_expression(expr_text)
        assert needs_position_context(node) is False


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------

class TestValidate:
    """Validate that all referenced variables are available."""

    def test_all_known(self):
        # 27. All variables in available set
        node = parse_expression("C > ma_20")
        errors = validate(node, {"C", "ma_20"})
        assert errors == []

    def test_unknown_variable(self):
        # 28. Unknown variable produces error
        node = parse_expression("C > xyz")
        errors = validate(node, {"C"})
        assert len(errors) == 1
        assert "xyz" in errors[0]

    def test_builtins_always_valid(self):
        # 29. Built-in names (C, O, H, L, V) do not need to be in available
        node = parse_expression("C > 0")
        errors = validate(node, set())
        assert errors == []

    def test_multiple_unknowns(self):
        # 30. Multiple unknown variables
        node = parse_expression("foo > bar")
        errors = validate(node, set())
        assert len(errors) == 2
        error_text = " ".join(errors)
        assert "foo" in error_text
        assert "bar" in error_text

    @pytest.mark.parametrize(
        "expr_text",
        ["nan", "true", "false", "inf"],
        ids=["nan", "true", "false", "inf"],
    )
    def test_special_names_valid(self, expr_text: str):
        # 31. Special constants are built-in
        node = parse_expression(expr_text)
        errors = validate(node, set())
        assert errors == []

    def test_position_vars_are_builtin(self):
        """Position-context variables should validate without being in available."""
        node = parse_expression("bars_held > 5")
        errors = validate(node, set())
        assert errors == []

    def test_mixed_known_and_unknown(self):
        """Only unknown variables produce errors."""
        node = parse_expression("C > ma_20 & xyz < 10")
        errors = validate(node, {"ma_20"})
        assert len(errors) == 1
        assert "xyz" in errors[0]


# ---------------------------------------------------------------------------
# max_offset
# ---------------------------------------------------------------------------

class TestMaxOffset:
    """Determine maximum static lookback offset."""

    @pytest.mark.parametrize(
        "expr_text, expected",
        [
            # 32. No offset
            ("C > ma_20", 0),
            # 33. Single offset
            ("C[5]", 5),
            # 34. Multiple offsets, takes max
            ("C[3] > C[7]", 7),
            # 35. Nested in function
            ("if(C[1] > ma_20, C[10], 0)", 10),
            # 36. Non-literal offset -> 0 (can't determine)
            ("C[a]", 0),
            # 37. Zero offset
            ("C[0]", 0),
        ],
        ids=[
            "no-offset",
            "single-5",
            "multiple-max-7",
            "nested-max-10",
            "non-literal-0",
            "zero-offset",
        ],
    )
    def test_max_offset(self, expr_text: str, expected: int):
        node = parse_expression(expr_text)
        assert max_offset(node) == expected

    def test_offset_in_both_branches(self):
        """Offset in both if-branches returns the larger."""
        node = parse_expression("if(C[2] > 0, C[8], C[3])")
        assert max_offset(node) == 8


# ---------------------------------------------------------------------------
# Integration / edge cases
# ---------------------------------------------------------------------------

class TestIntegration:
    """Cross-cutting tests combining multiple analysis functions."""

    def test_complex_exit_expression(self):
        """A realistic exit rule exercises multiple analysis dimensions."""
        expr = "bars_held > 5 | C < fill_price * 0.95"
        node = parse_expression(expr)

        assert needs_position_context(node) is True
        assert collect_variables(node) == {"bars_held", "C", "fill_price"}
        assert collect_indicators(node) == set()
        assert max_offset(node) == 0

    def test_complex_entry_expression(self):
        """A realistic entry rule with indicators and offsets."""
        expr = "rsi_14 < 30 & C > ma_20 & C[1] < C[2]"
        node = parse_expression(expr)

        assert needs_position_context(node) is False
        assert collect_indicators(node) == {"rsi_14", "ma_20"}
        assert collect_variables(node) == {"rsi_14", "C", "ma_20"}
        assert max_offset(node) == 2
        assert collect_functions(node) == set()
        assert validate(node, {"rsi_14", "ma_20"}) == []

    def test_cross_agg_entry(self):
        """Entry rule using cross-aggregation."""
        expr = "#rank(roc_20) < 5 & rsi_14 < 30"
        node = parse_expression(expr)

        assert collect_cross_aggs(node) == {"rank"}
        assert collect_indicators(node) == {"roc_20", "rsi_14"}
        assert needs_position_context(node) is False

    def test_function_synonyms_normalized(self):
        """iff -> if, hhv -> highest are resolved by the parser."""
        node = parse_expression("iff(C > ma_20, 1, 0)")
        assert collect_functions(node) == {"if"}

        node = parse_expression("hhv(H, 20)")
        assert collect_functions(node) == {"highest"}
        assert collect_indicators(node) == {"highest_H_20"}

    def test_rma_function_is_collected(self):
        node = parse_expression("RMA(14) > RMA(C, 20)")

        assert collect_functions(node) == {"rma"}
        assert collect_indicators(node) == {"rma_14", "rma_20"}

    def test_deeply_nested(self):
        """Deeply nested expression still yields correct results."""
        expr = "min(max(C[3], ma_20), if(rsi_14 < 30, atr_7, ema_12))"
        node = parse_expression(expr)

        assert collect_functions(node) == {"min", "max", "if"}
        assert collect_indicators(node) == {"ma_20", "rsi_14", "atr_7", "ema_12"}
        assert collect_variables(node) == {"C", "ma_20", "rsi_14", "atr_7", "ema_12"}
        assert max_offset(node) == 3
