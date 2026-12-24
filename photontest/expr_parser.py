"""Lark-based parser for the PhotonTest expression language.

Transforms raw expression text into a frozen AST (see ``expr_ast``).
The grammar lives in ``expression_grammar.lark`` (same directory).

Usage::

    from photontest.expr_parser import parse_expression
    ast = parse_expression("C > ma_20 & rsi_14 < 30")
"""
from __future__ import annotations

from functools import lru_cache

from pathlib import Path
import json
import re
import warnings

from lark import Lark, Token, Transformer, v_args
from lark.exceptions import UnexpectedCharacters, UnexpectedToken

from photontest.expr_constants import OHLCV_MAP as _OHLCV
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
)
from photontest.ta_namespace import normalize_ta_expression_syntax

# ---------------------------------------------------------------------------
# Grammar — loaded once, compiled to LALR table at import time
# ---------------------------------------------------------------------------

_GRAMMAR_PATH = Path(__file__).parent / "expression_grammar.lark"
_GRAMMAR_TEXT = _GRAMMAR_PATH.read_text()
_parser = Lark(_GRAMMAR_TEXT, parser="lalr", maybe_placeholders=False)

# ---------------------------------------------------------------------------
# Name / function normalisation
# ---------------------------------------------------------------------------

# Function synonym mapping (lowercase canonical)
_FUNC_SYNONYMS: dict[str, str] = {
    "iff":     "if",
    "iif":     "if",
    "hhv":     "highest",
    "llv":     "lowest",
    "stdev":   "stddev",
    "rsif":    "rsi",
    "avgtr":   "atr",
    "havg":    "hma",
    "sarf":    "sar",
    "kbtop":   "kctop",
    "kbbot":   "kcbot",
    "kbmid":   "kcmid",
}


def normalize_name(name: str) -> str:
    """Normalise a variable name.

    - Single-letter OHLCV → uppercase  (``c`` → ``C``)
    - Indicator-style names → lowercase (``RSI_14`` → ``rsi_14``)
    - Everything else → unchanged
    """
    if name.startswith("?"):
        name = name[1:]
    low = name.lower()
    if low in _OHLCV:
        return _OHLCV[low]
    # Keep dotted names as-is (S.Equity, S.Positions)
    if "." in name:
        return name
    # General rule: lowercase everything
    return low


def normalize_func(name: str) -> str:
    """Normalise a function name to its canonical lowercase form."""
    low = name.lower()
    return _FUNC_SYNONYMS.get(low, low)


# ---------------------------------------------------------------------------
# Transformer helpers
# ---------------------------------------------------------------------------

def _left_fold(op: str, args: tuple) -> Expr:
    """Fold ``(a, b, c, ...)`` into ``BinOp(op, BinOp(op, a, b), c)``."""
    result = args[0]
    for arg in args[1:]:
        result = BinOp(op, result, arg)
    return result


def _left_fold_interleaved(args: tuple) -> Expr:
    """Fold ``(a, op1, b, op2, c, ...)`` into nested BinOp.

    Used for ``arith_expr`` and ``term`` where operators alternate with operands.
    """
    result = args[0]
    i = 1
    while i < len(args):
        op = str(args[i])
        right = args[i + 1]
        result = BinOp(op, result, right)
        i += 2
    return result


class _Name(str):
    """A NAME token's text with its (start, end) offset in the parsed text."""

    __slots__ = ("span",)

    def __new__(cls, token: Token) -> "_Name":
        name = super().__new__(cls, str(token))
        # A NAME rebuilt from text by another rule has no position: no span.
        start, end = getattr(token, "start_pos", None), getattr(token, "end_pos", None)
        name.span = (start, end) if start is not None and end is not None else None
        return name


def _span(value: object) -> tuple[int, int] | None:
    return getattr(value, "span", None)


# ---------------------------------------------------------------------------
# Lark Transformer  →  AST nodes
# ---------------------------------------------------------------------------

@v_args(inline=True)
class ExprTransformer(Transformer):
    """Transform Lark parse tree into frozen AST nodes."""

    # -- Terminals --

    def NUMBER(self, token: Token) -> Number:
        return Number(float(token), (token.start_pos, token.end_pos))

    def STRING(self, token: Token) -> String:
        return String(json.loads(str(token)))

    def DOLLAR_SYMBOL(self, token: Token) -> str:
        return str(token)

    def NAME(self, token: Token) -> str:
        return _Name(token)

    # Discard operator tokens (returned as raw strings by rules that need them)
    def OR_OP(self, token: Token) -> str:
        return str(token)

    def AND_OP(self, token: Token) -> str:
        return str(token)

    def NOT_OP(self, token: Token) -> str:
        return str(token)

    def COMP_OP(self, token: Token) -> str:
        return str(token)

    def ADD_OP(self, token: Token) -> str:
        return str(token)

    def MUL_OP(self, token: Token) -> str:
        return str(token).upper()

    # -- Atoms --

    def variable(self, name: str, off: Expr | None = None) -> Expr:
        var = Variable(normalize_name(name), _span(name))
        if off is not None:
            return Offset(var, off)
        return var

    def static_symbol(self, name: str) -> Variable:
        return Variable(str(name), _span(name))  # $SPY: a name of its own, which has a value beside Symbol (tf_resolve)

    def offset(self, n: Expr) -> Expr:
        return n

    def func_call(self, name: str, *args: Expr) -> FuncCall:
        if args and isinstance(args[0], Variable) and args[0].name.startswith("$") and name.lower() == "extern":
            args = (String(args[0].name[1:]), *args[1:])
        elif name.lower() == "inset":
            args = _symbols_beside_symbol(args)
        return FuncCall(normalize_func(name), tuple(args), _span(name))

    def func_with_offset(self, fc: FuncCall, off: Expr | None = None) -> Expr:
        if off is not None:
            return Offset(fc, off)
        return fc

    def paren_with_offset(self, inner: Expr, off: Expr | None = None) -> Expr:
        if off is not None:
            return Offset(inner, off)
        return inner

    def cross_agg(self, name: str, *args: Expr) -> CrossAgg:
        return CrossAgg(name.lower(), tuple(args))

    # -- Boolean layer --

    @v_args(inline=False)
    def or_expr(self, args: list) -> Expr:
        # Filter out operator tokens — keep only Expr nodes
        exprs = [a for a in args if not isinstance(a, str)]
        return _left_fold("|", tuple(exprs))

    @v_args(inline=False)
    def and_expr(self, args: list) -> Expr:
        exprs = [a for a in args if not isinstance(a, str)]
        return _left_fold("&", tuple(exprs))

    def not_expr(self, _op: str, operand: Expr) -> UnaryOp:
        return UnaryOp("~", operand)

    # -- Comparison layer --

    @v_args(inline=False)
    def comparison(self, args: list) -> Expr:
        # Separate expressions and operators
        exprs: list[Expr] = []
        ops: list[str] = []
        for a in args:
            if isinstance(a, str):
                ops.append(a)
            else:
                exprs.append(a)

        if len(exprs) == 1:
            return exprs[0]
        if len(exprs) == 2:
            return Compare(ops[0], *_symbols_beside_symbol(tuple(exprs)))
        # Chained: a < b < c → (a < b) & (b < c)
        pairs = []
        for i in range(len(ops)):
            pairs.append(Compare(ops[i], exprs[i], exprs[i + 1]))
        result: Expr = pairs[0]
        for p in pairs[1:]:
            result = BinOp("&", result, p)
        return result

    # -- Arithmetic layer --

    @v_args(inline=False)
    def arith_expr(self, args: list) -> Expr:
        return _left_fold_interleaved(tuple(args))

    @v_args(inline=False)
    def term(self, args: list) -> Expr:
        return _left_fold_interleaved(tuple(args))

    @v_args(inline=False)
    def caret(self, args: list) -> Expr:
        # RealTest x ^ y, folded left to right; a zero base gives 0, as x / 0 gives 0.
        result = args[0]
        for exponent in args[2::2]:
            result = FuncCall("if", (Compare("==", result, Number(0.0)), Number(0.0),
                                     FuncCall("pow", (result, exponent))))
        return result

    @v_args(inline=False)
    def unary(self, args: list) -> Expr:
        if len(args) == 2:
            op = str(args[0])
            operand = args[1]
            if op == "-":
                return UnaryOp("-", operand)
            # unary + is a no-op
            return operand
        return args[0]

    def power(self, left: Expr, _op: str | None = None, right: Expr | None = None) -> Expr:
        if right is None:
            return left
        return FuncCall("pow", (left, right))


def _symbols_beside_symbol(parts: tuple[Expr, ...]) -> tuple[Expr, ...]:
    """``Symbol == "SPY"`` names the symbol as ``$SPY`` does: the text beside ``Symbol`` becomes that name."""
    if not any(isinstance(part, Variable) and part.name == "symbol" for part in parts):
        return parts
    return tuple(Variable("$" + part.value) if isinstance(part, String) else part for part in parts)


# Singleton transformer
_transformer = ExprTransformer()

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class ExpressionSyntaxError(Exception):
    """Raised when an expression cannot be parsed."""
    pass


def _find_rightmost_line_comment(text: str) -> int | None:
    in_block_comment = False
    last_comment = None
    i = 0
    while i < len(text) - 1:
        pair = text[i:i + 2]
        if not in_block_comment and pair == "/*":
            in_block_comment = True
            i += 2
            continue
        if in_block_comment:
            if pair == "*/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if pair == "//":
            last_comment = i
            i += 2
            continue
        i += 1
    return last_comment


def _strip_line_comment_at(text: str, start: int) -> str:
    end = text.find("\n", start)
    if end == -1:
        return text[:start]
    return text[:start] + text[end:]


def _source_caret(text: str, line: int, column: int) -> str:
    source_lines = text.split("\n")
    source_line = source_lines[line - 1] if 0 < line <= len(source_lines) else ""
    return f"{source_line.rstrip(chr(13))}\n{' ' * max(0, column - 1)}^"


_WORD_AFTER_FLOOR_DIV = re.compile(r"//\s*[A-Za-z_]")


def _without_spans(node: Expr) -> Expr:
    match node:
        case Number(value):
            return Number(value)
        case Variable(name):
            return Variable(name)
        case FuncCall(name, args):
            return FuncCall(name, tuple(_without_spans(arg) for arg in args))
        case CrossAgg(func, args):
            return CrossAgg(func, tuple(_without_spans(arg) for arg in args))
        case Offset(inner, n):
            return Offset(_without_spans(inner), _without_spans(n))
        case BinOp(op, left, right):
            return BinOp(op, _without_spans(left), _without_spans(right))
        case Compare(op, left, right):
            return Compare(op, _without_spans(left), _without_spans(right))
        case UnaryOp(op, operand):
            return UnaryOp(op, _without_spans(operand))
    return node


@lru_cache(maxsize=16384)
def parse_expression(text: str) -> Expr:
    """Parse an expression string into a frozen AST.

    Results are cached by text: the AST is immutable, and one run parses the
    same field and library texts thousands of times.

    This is the single public entry point for expression parsing.
    The expression should already be normalised via
    ``realtest_normalize.normalize_realtest_syntax()`` if it originates
    from RealTest syntax.

    Raises ``ExpressionSyntaxError`` with position information on failure.
    """
    if not text or not text.strip():
        raise ExpressionSyntaxError("Empty expression")

    candidate = text
    last_parse_error: Exception | None = None
    while True:
        if not candidate or not candidate.strip():
            raise ExpressionSyntaxError("Empty expression") from last_parse_error
        try:
            normalized = normalize_ta_expression_syntax(candidate)
            tree = _parser.parse(normalized)
            result = _transformer.transform(tree)
            if normalized != text:
                # Offsets would point into rewritten text; keep only exact spans.
                result = _without_spans(result)
        except UnexpectedToken as e:
            last_parse_error = e
        except UnexpectedCharacters as e:
            last_parse_error = e
        except Exception as e:
            raise ExpressionSyntaxError(f"Parse error: {e}") from e
        else:
            if _WORD_AFTER_FLOOR_DIV.search(candidate):
                warnings.warn(
                    f"{candidate.strip()!r}: '//' followed by a word is read as floor division, "
                    "not a comment; use /* ... */ for a comment",
                    stacklevel=2,
                )
            return result

        comment_start = _find_rightmost_line_comment(candidate)
        if comment_start is None:
            break
        candidate = _strip_line_comment_at(candidate, comment_start)

    if isinstance(last_parse_error, UnexpectedToken):
        display = {
            "ADD_OP": "'+' or '-'",
            "CARET": "'^'",
            "AND_OP": "'&'",
            "COMP_OP": "a comparison operator",
            "DOLLAR_SYMBOL": "a '$symbol' reference",
            "HASH": "'#'",
            "LPAR": "'('",
            "MUL_OP": "'*', '/', '%' or 'MOD'",
            "NAME": "a name",
            "NOT_OP": "'~'",
            "NUMBER": "a number",
            "OR_OP": "'|'",
            "RPAR": "')'",
            "STRING": "a quoted string",
        }
        expected_tokens = sorted(last_parse_error.expected or set())[:5]
        expected = ", ".join(display.get(token, "an expression") for token in expected_tokens) or "an expression"
        if last_parse_error.token.type == "$END":
            line = candidate.count("\n") + 1
            column = len(candidate.rsplit("\n", 1)[-1]) + 1
            raise ExpressionSyntaxError(
                f"Expression ends too early at line {line}, column {column}; expected {expected}.\n"
                f"{_source_caret(candidate, line, column)}"
            ) from last_parse_error
        line, column = last_parse_error.line, last_parse_error.column
        raise ExpressionSyntaxError(
            f"Unexpected token {str(last_parse_error.token)!r} at line {line}, column {column}; "
            f"expected {expected}.\n{_source_caret(candidate, line, column)}"
        ) from last_parse_error
    if isinstance(last_parse_error, UnexpectedCharacters):
        line, column = last_parse_error.line, last_parse_error.column
        raise ExpressionSyntaxError(
            f"Unexpected character {last_parse_error.char!r} at line {line}, column {column}.\n"
            f"{_source_caret(candidate, line, column)}"
        ) from last_parse_error
    raise ExpressionSyntaxError("Parse error") from last_parse_error
