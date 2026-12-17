"""Comprehensive tests for the PhotonTest expression parser.

Covers: simple expressions, operator precedence, boolean operators, comparisons,
chained comparisons, function calls, cross-aggregation, offsets, parentheses,
unary ops, name/function normalization, RT syntax normalization, dotted names,
special names, numbers, complex real-world expressions, error cases, and walk().
"""
from __future__ import annotations

import pytest

from photontest.expr_ast import (
    BinOp,
    Compare,
    CrossAgg,
    Expr,
    FuncCall,
    Number,
    Offset,
    String,
    UnaryOp,
    Variable,
    walk,
)
from photontest.expr_parser import (
    ExpressionSyntaxError,
    normalize_func,
    normalize_name,
    parse_expression,
)
from photontest.realtest_normalize import normalize_expression_syntax, normalize_realtest_syntax


# =========================================================================
# Helpers
# =========================================================================

def _parse(text: str) -> Expr:
    """Shorthand: normalize shared Photon/RealTest syntax then parse."""
    return parse_expression(normalize_expression_syntax(text))


# =========================================================================
# 1. Simple expressions
# =========================================================================

class TestSimpleExpressions:

    def test_variable_gt_zero(self):
        result = parse_expression("C > 0")
        assert result == Compare(">", Variable("C"), Number(0.0))

    def test_realtest_metadata_name_and_string_literal_parse(self):
        result = parse_expression('?Sector == "Technology"')
        assert result == Compare("==", Variable("sector"), String("Technology"))

    def test_string_literal_escapes_round_trip(self):
        result = parse_expression(r'"A\\B\"C"')
        assert result == String('A\\B"C')

    def test_scientific_notation_parses_as_number(self):
        assert parse_expression("1e-6") == Number(1e-6)

    def test_realtest_extern_group_literal_parses_after_normalization(self):
        result = _parse("Extern(@shorts, Shares = 0)")
        assert result == FuncCall(
            "extern",
            (Variable("@shorts"), Compare("==", Variable("shares"), Number(0.0))),
        )

    def test_variable_gt_variable(self):
        result = parse_expression("C > ma_20")
        assert result == Compare(">", Variable("C"), Variable("ma_20"))

    def test_addition(self):
        result = parse_expression("a + b")
        assert result == BinOp("+", Variable("a"), Variable("b"))

    def test_mul_then_add(self):
        # NOTE: single-letter 'c' normalizes to 'C' (OHLCV), so use 'd' for a generic variable
        result = parse_expression("a * b + d")
        assert result == BinOp("+", BinOp("*", Variable("a"), Variable("b")), Variable("d"))


# =========================================================================
# 2. Operator precedence
# =========================================================================

class TestOperatorPrecedence:

    def test_add_mul_precedence(self):
        """a + b * d  ->  BinOp(+, a, BinOp(*, b, d))"""
        result = parse_expression("a + b * d")
        assert result == BinOp("+", Variable("a"), BinOp("*", Variable("b"), Variable("d")))

    def test_power_has_higher_precedence_than_multiply(self):
        result = parse_expression("a * b ** d")
        assert result == BinOp("*", Variable("a"), FuncCall("pow", (Variable("b"), Variable("d"))))

    def test_floor_division_parses_as_binary_op(self):
        result = parse_expression("a // b")
        assert result == BinOp("//", Variable("a"), Variable("b"))

    def test_power_is_right_associative(self):
        result = parse_expression("2 ** 3 ** 2")
        assert result == FuncCall("pow", (Number(2.0), FuncCall("pow", (Number(3.0), Number(2.0)))))

    def test_unary_minus_wraps_power_expression(self):
        result = parse_expression("-2 ** 2")
        assert result == UnaryOp("-", FuncCall("pow", (Number(2.0), Number(2.0))))

    def test_and_or_precedence(self):
        """a & b | d  ->  BinOp(|, BinOp(&, a, b), d)"""
        result = parse_expression("a & b | d")
        assert result == BinOp("|", BinOp("&", Variable("a"), Variable("b")), Variable("d"))

    def test_or_and_precedence_right(self):
        """a | b & d  ->  BinOp(|, a, BinOp(&, b, d))"""
        result = parse_expression("a | b & d")
        assert result == BinOp("|", Variable("a"), BinOp("&", Variable("b"), Variable("d")))

    def test_comparison_lower_than_arithmetic(self):
        """a + 1 > b * 2  -> Compare(>, BinOp(+,..), BinOp(*,..))"""
        result = parse_expression("a + 1 > b * 2")
        assert result == Compare(
            ">",
            BinOp("+", Variable("a"), Number(1.0)),
            BinOp("*", Variable("b"), Number(2.0)),
        )

    def test_not_higher_than_and(self):
        """~a & b  ->  BinOp(&, UnaryOp(~, a), b)"""
        result = parse_expression("~a & b")
        assert result == BinOp("&", UnaryOp("~", Variable("a")), Variable("b"))


# =========================================================================
# 3. Boolean operators
# =========================================================================

class TestBooleanOperators:

    @pytest.mark.parametrize("expr_text, expected_op", [
        ("a & b", "&"),
        ("a | b", "|"),
    ])
    def test_symbolic_bool_ops(self, expr_text, expected_op):
        result = parse_expression(expr_text)
        assert result == BinOp(expected_op, Variable("a"), Variable("b"))

    @pytest.mark.parametrize("keyword", ["and", "AND", "And", "aNd"])
    def test_and_keyword_case_insensitive(self, keyword):
        result = parse_expression(f"a {keyword} b")
        assert result == BinOp("&", Variable("a"), Variable("b"))

    @pytest.mark.parametrize("keyword", ["or", "OR", "Or", "oR"])
    def test_or_keyword_case_insensitive(self, keyword):
        result = parse_expression(f"a {keyword} b")
        assert result == BinOp("|", Variable("a"), Variable("b"))

    def test_tilde_not(self):
        result = parse_expression("~x")
        assert result == UnaryOp("~", Variable("x"))

    @pytest.mark.parametrize("keyword", ["not", "NOT", "Not"])
    def test_not_keyword_case_insensitive(self, keyword):
        result = parse_expression(f"{keyword} x")
        assert result == UnaryOp("~", Variable("x"))

    def test_chained_and(self):
        result = parse_expression("a & b & d")
        assert result == BinOp("&", BinOp("&", Variable("a"), Variable("b")), Variable("d"))


# =========================================================================
# 4. Comparisons
# =========================================================================

class TestComparisons:

    @pytest.mark.parametrize("op", [">", "<", ">=", "<=", "==", "!="])
    def test_all_comparison_operators(self, op):
        result = parse_expression(f"a {op} b")
        assert result == Compare(op, Variable("a"), Variable("b"))

    def test_comparison_with_numbers(self):
        result = parse_expression("x >= 3.14")
        assert result == Compare(">=", Variable("x"), Number(3.14))


# =========================================================================
# 5. Chained comparisons
# =========================================================================

class TestChainedComparisons:

    def test_two_part_chain(self):
        """C[1] < C[2] < C[3]  ->  BinOp(&, Compare(<, C[1], C[2]), Compare(<, C[2], C[3]))"""
        result = parse_expression("C[1] < C[2] < C[3]")
        expected = BinOp(
            "&",
            Compare("<", Offset(Variable("C"), Number(1.0)), Offset(Variable("C"), Number(2.0))),
            Compare("<", Offset(Variable("C"), Number(2.0)), Offset(Variable("C"), Number(3.0))),
        )
        assert result == expected

    def test_three_part_chain(self):
        """a < b < d < e -> (&, (&, a<b, b<d), d<e)"""
        result = parse_expression("a < b < d < e")
        expected = BinOp(
            "&",
            BinOp(
                "&",
                Compare("<", Variable("a"), Variable("b")),
                Compare("<", Variable("b"), Variable("d")),
            ),
            Compare("<", Variable("d"), Variable("e")),
        )
        assert result == expected

    def test_mixed_chain_operators(self):
        """a >= b > d  ->  BinOp(&, Compare(>=, a, b), Compare(>, b, d))"""
        result = parse_expression("a >= b > d")
        expected = BinOp(
            "&",
            Compare(">=", Variable("a"), Variable("b")),
            Compare(">", Variable("b"), Variable("d")),
        )
        assert result == expected


# =========================================================================
# 6. Function calls
# =========================================================================

class TestFunctionCalls:

    def test_if_function(self):
        result = parse_expression("if(cond, a, b)")
        assert result == FuncCall("if", (Variable("cond"), Variable("a"), Variable("b")))

    def test_min_two_args(self):
        result = parse_expression("min(a, b)")
        assert result == FuncCall("min", (Variable("a"), Variable("b")))

    def test_max_three_args(self):
        result = parse_expression("max(a, b, d)")
        assert result == FuncCall("max", (Variable("a"), Variable("b"), Variable("d")))

    def test_ma_function(self):
        result = parse_expression("ma(C, 20)")
        assert result == FuncCall("ma", (Variable("C"), Number(20.0)))

    def test_round_function(self):
        result = parse_expression("round(x, 2)")
        assert result == FuncCall("round", (Variable("x"), Number(2.0)))

    def test_nested_function_calls(self):
        result = parse_expression("max(min(a, b), d)")
        assert result == FuncCall(
            "max",
            (FuncCall("min", (Variable("a"), Variable("b"))), Variable("d")),
        )

    def test_function_with_expression_arg(self):
        result = parse_expression("abs(a - b)")
        assert result == FuncCall("abs", (BinOp("-", Variable("a"), Variable("b")),))

    def test_ta_tf_wrapped_input_hoists_with_tf_code_first(self):
        result = parse_expression("ta.rsi(TF(m15, C), 2)")
        expected = parse_expression("TF(m15, ta.rsi(2))")
        assert result == expected

    def test_ta_tf_wrapped_input_with_lag_preserves_tf_argument_order(self):
        result = parse_expression("ta.rsi(TF(m15, C, 1), 2)")
        expected = parse_expression("TF(m15, ta.rsi(2), 1)")
        assert result == expected


# =========================================================================
# 7. Cross-aggregation
# =========================================================================

class TestCrossAggregation:

    def test_rank(self):
        result = parse_expression("#rank(roc_20)")
        assert result == CrossAgg("rank", (Variable("roc_20"),))

    def test_sum(self):
        result = parse_expression("#sum(expr)")
        assert result == CrossAgg("sum", (Variable("expr"),))

    def test_avg(self):
        result = parse_expression("#avg(x)")
        assert result == CrossAgg("avg", (Variable("x"),))

    def test_cross_agg_with_expression_arg(self):
        result = parse_expression("#rank(a + b)")
        assert result == CrossAgg("rank", (BinOp("+", Variable("a"), Variable("b")),))

    def test_cross_agg_in_comparison(self):
        result = parse_expression("#rank(roc_20) < 10")
        assert result == Compare("<", CrossAgg("rank", (Variable("roc_20"),)), Number(10.0))

    def test_rt_space_form_rank_variable_parses(self):
        result = _parse("#rank Extra <= 200")
        assert result == Compare("<=", CrossAgg("rank", (Variable("extra"),)), Number(200.0))

    def test_rt_space_form_rank_function_parses(self):
        result = _parse("#rank MA(turnover, smoothing_window) <= rank_limit")
        expected_rank = CrossAgg(
            "rank",
            (
                FuncCall(
                    "ma",
                    (
                        Variable("turnover"),
                        Variable("smoothing_window"),
                    ),
                ),
            ),
        )
        assert result == Compare("<=", expected_rank, Variable("rank_limit"))


# =========================================================================
# 8. Offsets
# =========================================================================

class TestOffsets:

    def test_simple_offset(self):
        result = parse_expression("C[1]")
        assert result == Offset(Variable("C"), Number(1.0))

    def test_indicator_offset(self):
        result = parse_expression("ma_20[5]")
        assert result == Offset(Variable("ma_20"), Number(5.0))

    def test_expression_offset(self):
        result = parse_expression("C[a + 1]")
        assert result == Offset(Variable("C"), BinOp("+", Variable("a"), Number(1.0)))

    def test_offset_in_comparison(self):
        result = parse_expression("C[1] > C[2]")
        assert result == Compare(
            ">",
            Offset(Variable("C"), Number(1.0)),
            Offset(Variable("C"), Number(2.0)),
        )


# =========================================================================
# 9. Parentheses
# =========================================================================

class TestParentheses:

    def test_parens_override_precedence(self):
        """(a + b) * d  ->  BinOp(*, BinOp(+, a, b), d)"""
        result = parse_expression("(a + b) * d")
        assert result == BinOp("*", BinOp("+", Variable("a"), Variable("b")), Variable("d"))

    def test_nested_parens(self):
        result = parse_expression("((a + b))")
        assert result == BinOp("+", Variable("a"), Variable("b"))

    def test_parens_in_boolean(self):
        result = parse_expression("(a | b) & d")
        assert result == BinOp("&", BinOp("|", Variable("a"), Variable("b")), Variable("d"))


# =========================================================================
# 10. Unary operators
# =========================================================================

class TestUnary:

    def test_unary_minus(self):
        result = parse_expression("-x")
        assert result == UnaryOp("-", Variable("x"))

    def test_unary_plus_is_noop(self):
        result = parse_expression("+x")
        assert result == Variable("x")

    def test_unary_minus_indicator(self):
        result = parse_expression("-rsi_14")
        assert result == UnaryOp("-", Variable("rsi_14"))

    def test_tilde_as_boolean_not(self):
        result = parse_expression("~cond")
        assert result == UnaryOp("~", Variable("cond"))

    def test_double_negation(self):
        result = parse_expression("- -x")
        assert result == UnaryOp("-", UnaryOp("-", Variable("x")))

    def test_unary_minus_in_expression(self):
        result = parse_expression("a + -b")
        assert result == BinOp("+", Variable("a"), UnaryOp("-", Variable("b")))


# =========================================================================
# 11. Name normalization (normalize_name)
# =========================================================================

class TestNameNormalization:

    @pytest.mark.parametrize("raw, expected", [
        ("c",       "C"),
        ("C",       "C"),
        ("o",       "O"),
        ("h",       "H"),
        ("l",       "L"),
        ("v",       "V"),
    ])
    def test_ohlcv_uppercase(self, raw, expected):
        assert normalize_name(raw) == expected

    @pytest.mark.parametrize("raw, expected", [
        ("RSI_14",  "rsi_14"),
        ("MA_20",   "ma_20"),
        ("Roc_5",   "roc_5"),
    ])
    def test_indicator_lowercase(self, raw, expected):
        assert normalize_name(raw) == expected

    def test_dotted_name_preserved(self):
        assert normalize_name("S.Equity") == "S.Equity"
        assert normalize_name("S.Positions") == "S.Positions"

    def test_general_lowercase(self):
        assert normalize_name("FooBar") == "foobar"

    def test_parse_close_lowercase(self):
        """c as expression -> Variable('C')"""
        result = parse_expression("c")
        assert result == Variable("C")

    def test_parse_rsi_uppercase(self):
        """RSI_14 as expression -> Variable('rsi_14')"""
        result = parse_expression("RSI_14")
        assert result == Variable("rsi_14")

    def test_rt_close_becomes_c(self):
        """Close -> C via RT normalization then parsing"""
        result = _parse("Close")
        assert result == Variable("C")


# =========================================================================
# 12. Function name normalization (normalize_func)
# =========================================================================

class TestFuncNormalization:

    @pytest.mark.parametrize("raw, expected", [
        ("IIF",     "if"),
        ("iif",     "if"),
        ("Iif",     "if"),
        ("iff",     "if"),
        ("IFF",     "if"),
        ("HHV",     "highest"),
        ("hhv",     "highest"),
        ("LLV",     "lowest"),
        ("llv",     "lowest"),
        ("stdev",   "stddev"),
        ("STDEV",   "stddev"),
    ])
    def test_synonym_mapping(self, raw, expected):
        assert normalize_func(raw) == expected

    def test_unknown_function_lowercase(self):
        assert normalize_func("MyFunc") == "myfunc"
        assert normalize_func("abs") == "abs"

    def test_iif_parsed(self):
        """IIF(a, b, d) -> FuncCall('if', ...)  via RT normalize + parse"""
        result = _parse("IIF(a, b, d)")
        assert result == FuncCall("if", (Variable("a"), Variable("b"), Variable("d")))

    def test_iff_parsed(self):
        result = _parse("iff(a, b, d)")
        assert result == FuncCall("if", (Variable("a"), Variable("b"), Variable("d")))

    def test_hhv_parsed(self):
        result = parse_expression("HHV(H, 20)")
        assert result == FuncCall("highest", (Variable("H"), Number(20.0)))

    def test_llv_parsed(self):
        result = parse_expression("LLV(L, 20)")
        assert result == FuncCall("lowest", (Variable("L"), Number(20.0)))


# =========================================================================
# 13. RT syntax normalization (normalize_realtest_syntax)
# =========================================================================

class TestRTNormalization:

    @pytest.mark.parametrize("raw, expected_substr", [
        ("BarsHeld",    "bars_held"),
        ("BARSHELD",    "bars_held"),
        ("FillPrice",   "fill_price"),
        ("FILLPRICE",   "fill_price"),
        ("IsExit",      "is_exit"),
        ("ISEXIT",      "is_exit"),
        ("BarNum",      "bar_num"),
    ])
    def test_variable_renames(self, raw, expected_substr):
        assert normalize_realtest_syntax(raw) == expected_substr

    @pytest.mark.parametrize("raw, expected", [
        ("Close",   "C"),
        ("CLOSE",   "C"),
        ("close",   "C"),
        ("Open",    "O"),
        ("High",    "H"),
        ("Low",     "L"),
        ("Volume",  "V"),
    ])
    def test_ohlcv_renames(self, raw, expected):
        assert normalize_realtest_syntax(raw) == expected

    def test_iif_rename(self):
        assert normalize_realtest_syntax("IIF(a, b, c)") == "if(a, b, c)"

    def test_iff_rename(self):
        assert normalize_realtest_syntax("iff(a, b, c)") == "if(a, b, c)"

    def test_standalone_eq_becomes_double_eq(self):
        # The regex requires no space before '=' (lookbehind excludes space char)
        assert normalize_realtest_syntax("a=1") == "a==1"

    def test_standalone_eq_in_context(self):
        # When '=' is surrounded by identifiers without spaces touching it
        result = normalize_realtest_syntax("x=0")
        assert result == "x==0"

    def test_double_eq_untouched(self):
        assert normalize_realtest_syntax("a == 1") == "a == 1"

    def test_gte_untouched(self):
        assert normalize_realtest_syntax("a >= 1") == "a >= 1"

    def test_lte_untouched(self):
        assert normalize_realtest_syntax("a <= 1") == "a <= 1"

    def test_neq_untouched(self):
        assert normalize_realtest_syntax("a != 1") == "a != 1"

    def test_idempotency(self):
        """Shared syntax normalization accepts Photon symbols and is idempotent."""
        texts = [
            "Close > Open & BarsHeld > 5",
            "IIF(Close = Open, 1, 0)",
            "FillPrice * 0.95",
            "a >= 1 & b <= 2 & c != 3 & d == 4",
            "#rank MA(V*C, 25) <= 20",
        ]
        for text in texts:
            once = normalize_expression_syntax(text)
            twice = normalize_expression_syntax(once)
            assert once == twice, f"Not idempotent for: {text!r}"

    def test_empty_string(self):
        assert normalize_realtest_syntax("") == ""

    def test_complex_rt_expression(self):
        raw = "IIF(BarsHeld > 5, FillPrice * 0.95, Close)"
        normalized = normalize_realtest_syntax(raw)
        assert "if(" in normalized
        assert "bars_held" in normalized
        assert "fill_price" in normalized
        assert normalized.endswith("C)")


# =========================================================================
# 14. Dotted names
# =========================================================================

class TestDottedNames:

    @pytest.mark.parametrize("name", ["S.Equity", "S.Positions", "S.M2M"])
    def test_dotted_parsed_as_variable(self, name):
        result = parse_expression(name)
        assert isinstance(result, Variable)
        assert result.name == name

    def test_dotted_in_comparison(self):
        result = parse_expression("S.Equity > 0")
        assert result == Compare(">", Variable("S.Equity"), Number(0.0))


# =========================================================================
# 15. Special names
# =========================================================================

class TestSpecialNames:

    @pytest.mark.parametrize("name, expected_normalized", [
        ("nan",   "nan"),
        ("inf",   "inf"),
    ])
    def test_special_constants(self, name, expected_normalized):
        result = parse_expression(name)
        assert result == Variable(expected_normalized)

    @pytest.mark.parametrize("name", ["True", "False"])
    def test_bool_like_names(self, name):
        result = parse_expression(name)
        assert isinstance(result, Variable)
        assert result.name == name.lower()


# =========================================================================
# 16. Numbers
# =========================================================================

class TestNumbers:

    @pytest.mark.parametrize("text, value", [
        ("42",    42.0),
        ("3.14",  3.14),
        ("0",     0.0),
        ("100",   100.0),
        ("0.5",   0.5),
    ])
    def test_numeric_literals(self, text, value):
        result = parse_expression(text)
        assert result == Number(value)


# =========================================================================
# 17. Complex real-world expressions
# =========================================================================

class TestComplexExpressions:

    def test_multi_condition_entry_signal(self):
        """(rsi_14 < 30) & (C < ma_20) & (volume_ratio > 1.5)"""
        result = parse_expression("(rsi_14 < 30) & (C < ma_20) & (volume_ratio > 1.5)")
        # Should be left-folded: ((...) & (...)) & (...)
        assert isinstance(result, BinOp)
        assert result.op == "&"
        assert isinstance(result.left, BinOp)
        assert result.left.op == "&"
        # Innermost conditions
        assert result.left.left == Compare("<", Variable("rsi_14"), Number(30.0))
        assert result.left.right == Compare("<", Variable("C"), Variable("ma_20"))
        assert result.right == Compare(">", Variable("volume_ratio"), Number(1.5))

    def test_if_with_position_vars(self):
        """if(bars_held > 5, fill_price * 0.95, fill_price * 0.90)"""
        result = parse_expression(
            "if(bars_held > 5, fill_price * 0.95, fill_price * 0.90)"
        )
        assert isinstance(result, FuncCall)
        assert result.name == "if"
        assert len(result.args) == 3
        # condition
        assert result.args[0] == Compare(">", Variable("bars_held"), Number(5.0))
        # then branch
        assert result.args[1] == BinOp("*", Variable("fill_price"), Number(0.95))
        # else branch
        assert result.args[2] == BinOp("*", Variable("fill_price"), Number(0.90))

    def test_rank_comparison(self):
        """#rank(roc_20) < 10"""
        result = parse_expression("#rank(roc_20) < 10")
        assert result == Compare("<", CrossAgg("rank", (Variable("roc_20"),)), Number(10.0))

    def test_mixed_bool_no_parens(self):
        """C > ma_20 & rsi_14 < 70 | roc_5 > 0
        Precedence: comparisons bind tightest, then &, then |
        -> (C > ma_20) & (rsi_14 < 70) | (roc_5 > 0)
        -> ((C > ma_20) & (rsi_14 < 70)) | (roc_5 > 0)
        """
        result = parse_expression("C > ma_20 & rsi_14 < 70 | roc_5 > 0")
        assert isinstance(result, BinOp)
        assert result.op == "|"
        # Left: (C > ma_20) & (rsi_14 < 70)
        left = result.left
        assert isinstance(left, BinOp)
        assert left.op == "&"
        assert left.left == Compare(">", Variable("C"), Variable("ma_20"))
        assert left.right == Compare("<", Variable("rsi_14"), Number(70.0))
        # Right: roc_5 > 0
        assert result.right == Compare(">", Variable("roc_5"), Number(0.0))

    def test_arithmetic_product(self):
        """roc_20 * volume_ratio"""
        result = parse_expression("roc_20 * volume_ratio")
        assert result == BinOp("*", Variable("roc_20"), Variable("volume_ratio"))

    def test_full_rt_entry_expression(self):
        """Full RT-style expression through normalize + parse."""
        raw = "Close > Open & BarsHeld == 0 & IIF(Volume > 1000, 1, 0) == 1"
        result = _parse(raw)
        # Should parse without error and be a nested BinOp(&, ...)
        assert isinstance(result, BinOp)
        assert result.op == "&"

    def test_modulo_operator(self):
        result = parse_expression("bar_num % 5")
        assert result == BinOp("%", Variable("bar_num"), Number(5.0))

    def test_division_operator(self):
        result = parse_expression("C / O")
        assert result == BinOp("/", Variable("C"), Variable("O"))


# =========================================================================
# 18. Error cases
# =========================================================================

class TestErrorCases:

    def test_empty_string(self):
        with pytest.raises(ExpressionSyntaxError, match="Empty expression"):
            parse_expression("")

    def test_whitespace_only(self):
        with pytest.raises(ExpressionSyntaxError, match="Empty expression"):
            parse_expression("   ")

    def test_unclosed_paren(self):
        with pytest.raises(ExpressionSyntaxError):
            parse_expression("(a + b")

    def test_unclosed_bracket(self):
        with pytest.raises(ExpressionSyntaxError):
            parse_expression("C[1")

    def test_unexpected_token(self):
        with pytest.raises(ExpressionSyntaxError):
            parse_expression("a +")

    def test_double_operator_parses_as_unary(self):
        # a ++ b is valid: the second + is unary, so it's a + (+b) = a + b
        result = parse_expression("a ++ b")
        assert result == BinOp("+", Variable("a"), Variable("b"))

    def test_consecutive_binary_ops(self):
        with pytest.raises(ExpressionSyntaxError):
            parse_expression("a * * b")

    def test_lone_operator(self):
        with pytest.raises(ExpressionSyntaxError):
            parse_expression("+")

    def test_mismatched_parens(self):
        with pytest.raises(ExpressionSyntaxError):
            parse_expression("a + b)")


# =========================================================================
# 19. Comments (// single-line and /* */ multi-line)
# =========================================================================

class TestComments:

    def test_floor_division_with_trailing_comment(self):
        result = parse_expression("10 // 3 // rounded lots")
        assert result == BinOp("//", Number(10.0), Number(3.0))

    def test_single_line_end_of_expr(self):
        result = parse_expression("RSI(2) < 10 // oversold filter")
        assert result == Compare("<", FuncCall("rsi", (Number(2.0),)), Number(10.0))

    def test_single_line_before_expr(self):
        result = parse_expression("// trend filter\nC > MA(C, 200)")
        assert result == Compare(">", Variable("C"),
                                 FuncCall("ma", (Variable("C"), Number(200.0))))

    def test_block_comment_inline(self):
        result = parse_expression("RSI(2) < 10 /* oversold */ & C > MA(C, 200)")
        expected = BinOp("&",
            Compare("<", FuncCall("rsi", (Number(2.0),)), Number(10.0)),
            Compare(">", Variable("C"), FuncCall("ma", (Variable("C"), Number(200.0)))),
        )
        assert result == expected

    def test_multiline_with_comments(self):
        expr = """
            // Entry conditions:
            RSI(2) < 10            // extreme oversold
            & C > MA(C, 200)       // long-term uptrend
            /* Volume filter disabled:
            & V > MA(V, 20) * 1.5
            */
        """
        result = parse_expression(expr)
        expected = BinOp("&",
            Compare("<", FuncCall("rsi", (Number(2.0),)), Number(10.0)),
            Compare(">", Variable("C"), FuncCall("ma", (Variable("C"), Number(200.0)))),
        )
        assert result == expected

    def test_comment_only_raises(self):
        with pytest.raises(ExpressionSyntaxError):
            parse_expression("// just a comment")

    def test_block_comment_only_raises(self):
        with pytest.raises(ExpressionSyntaxError):
            parse_expression("/* nothing here */")

    def test_hash_rank_not_treated_as_comment(self):
        """#rank() must still work — # is NOT a comment character."""
        result = parse_expression("#rank(ROC(252)) >= 0.7")
        assert isinstance(result, Compare)
        assert isinstance(result.left, CrossAgg)
        assert result.left.func == "rank"

    def test_ta_field_accessor_rewrites_to_dotted_function_name(self):
        result = parse_expression("ta.kc(20, 1.5).upper > C")
        assert isinstance(result, Compare)
        assert isinstance(result.left, FuncCall)
        assert result.left.name == "ta.kc.upper"

    def test_ta_keyword_and_string_args_parse(self):
        result = parse_expression('ta.cdl_pattern(name="doji") > 0')
        assert isinstance(result, Compare)
        assert isinstance(result.left, FuncCall)
        assert result.left.name == "ta.cdl_pattern"


# =========================================================================
# 20. walk() from expr_ast
# =========================================================================

class TestWalk:

    def test_walk_number(self):
        n = Number(42.0)
        assert list(walk(n)) == [n]

    def test_walk_variable(self):
        v = Variable("x")
        assert list(walk(v)) == [v]

    def test_walk_binop(self):
        a, b = Variable("a"), Variable("b")
        node = BinOp("+", a, b)
        visited = list(walk(node))
        assert visited == [node, a, b]

    def test_walk_compare(self):
        a, b = Variable("a"), Number(1.0)
        node = Compare(">", a, b)
        visited = list(walk(node))
        assert visited == [node, a, b]

    def test_walk_unaryop(self):
        x = Variable("x")
        node = UnaryOp("-", x)
        visited = list(walk(node))
        assert visited == [node, x]

    def test_walk_offset(self):
        v = Variable("C")
        n = Number(1.0)
        node = Offset(v, n)
        visited = list(walk(node))
        assert visited == [node, v, n]

    def test_walk_funccall(self):
        a, b = Variable("a"), Variable("b")
        node = FuncCall("min", (a, b))
        visited = list(walk(node))
        assert visited == [node, a, b]

    def test_walk_crossagg(self):
        x = Variable("x")
        node = CrossAgg("rank", (x,))
        visited = list(walk(node))
        assert visited == [node, x]

    def test_walk_complex_tree(self):
        """Walk a multi-level tree: (a + b) > d"""
        a, b, d = Variable("a"), Variable("b"), Variable("d")
        add = BinOp("+", a, b)
        cmp = Compare(">", add, d)
        visited = list(walk(cmp))
        assert visited == [cmp, add, a, b, d]

    def test_walk_counts_all_nodes(self):
        """Parse a real expression and check walk visits every node."""
        result = parse_expression("if(a > b, a + 1, b)")
        nodes = list(walk(result))
        # FuncCall, Compare, Variable(a), Variable(b), BinOp, Variable(a), Number(1), Variable(b)
        types = [type(n) for n in nodes]
        assert FuncCall in types
        assert Compare in types
        assert BinOp in types
        assert Variable in types
        assert Number in types
        # Total: FuncCall(if) -> [Compare(>, a, b), BinOp(+, a, 1), Variable(b)]
        #   Compare -> [a, b]
        #   BinOp -> [a, 1]
        # = 1 + 3 + 2 + 2 = 8
        assert len(nodes) == 8

    def test_walk_nested_offset(self):
        """Walk visits offset inner expression and offset index."""
        result = parse_expression("C[a + 1]")
        nodes = list(walk(result))
        assert isinstance(nodes[0], Offset)
        # Offset -> Variable(C), BinOp(+, a, 1)
        #   BinOp -> Variable(a), Number(1)
        assert len(nodes) == 5
