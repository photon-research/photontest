"""AST node types for the PhotonTest expression language.

Frozen dataclasses representing a parsed expression tree.  These nodes
are pure data — no evaluation logic, no I/O, no numpy dependency.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Iterator, Union


# ---------------------------------------------------------------------------
# AST nodes
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Number:
    """Numeric literal.

    ``span`` is the literal's (start, end) offset in the parsed text, when the
    parser read that text unchanged; it never affects equality or hashing.
    """
    value: float
    span: tuple[int, int] | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class String:
    """Quoted string literal."""
    value: str


@dataclass(frozen=True, slots=True)
class Variable:
    """Named reference (column, indicator, parameter, special var); ``span`` as on Number."""
    name: str
    span: tuple[int, int] | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class Offset:
    """Lookback offset: ``expr[n]``."""
    expr: Expr
    n: Expr


@dataclass(frozen=True, slots=True)
class BinOp:
    """Binary operation: arithmetic (+, -, *, /, %, MOD) or boolean (&, |)."""
    op: str
    left: Expr
    right: Expr


@dataclass(frozen=True, slots=True)
class UnaryOp:
    """Unary operation: negation (-) or boolean not (~)."""
    op: str
    operand: Expr


@dataclass(frozen=True, slots=True)
class Compare:
    """Comparison: >, <, >=, <=, ==, !=."""
    op: str
    left: Expr
    right: Expr


@dataclass(frozen=True, slots=True)
class FuncCall:
    """Function call: ``name(arg, ...)``; ``span`` covers the name, as on Number."""
    name: str
    args: tuple[Expr, ...]
    span: tuple[int, int] | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class CrossAgg:
    """Cross-symbol aggregation: ``#rank(expr)``, ``#sum(expr)``, etc."""
    func: str
    args: tuple[Expr, ...]


# Union of all node types — the recursive "Expr" type.
Expr = Union[String, Number, Variable, Offset, BinOp, UnaryOp, Compare, FuncCall, CrossAgg]


# ---------------------------------------------------------------------------
# Tree traversal
# ---------------------------------------------------------------------------

def walk(node: Expr) -> Iterator[Expr]:
    """Depth-first walk over every node in the AST."""
    yield node
    match node:
        case BinOp(_, left, right) | Compare(_, left, right):
            yield from walk(left)
            yield from walk(right)
        case UnaryOp(_, operand):
            yield from walk(operand)
        case Offset(inner, n):
            yield from walk(inner)
            yield from walk(n)
        case FuncCall(_, args) | CrossAgg(_, args):
            for arg in args:
                yield from walk(arg)
        case String() | Number() | Variable():
            pass


# ---------------------------------------------------------------------------
# AST → string serialization
# ---------------------------------------------------------------------------

def ast_to_string(node: Expr) -> str:
    """Serialize an AST back to a parseable expression string.

    Wraps binary/comparison/unary nodes in parens to preserve semantics
    without needing precedence-aware emission.
    """
    match node:
        case Number(v):
            return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)
        case String(v):
            return json.dumps(v, ensure_ascii=False)
        case Variable(name):  # Symbol == "BTC/USDT": a symbol that $ cannot spell is written as a text
            return json.dumps(name[1:], ensure_ascii=False) if name[:1] == "$" and not re.fullmatch(r"\$[^\W\d][\w.]*", name) else name
        case Offset(inner, n):
            return f"{ast_to_string(inner)}[{ast_to_string(n)}]"
        case BinOp(op, left, right):
            return f"({ast_to_string(left)} {op} {ast_to_string(right)})"
        case Compare(op, left, right):
            return f"({ast_to_string(left)} {op} {ast_to_string(right)})"
        case UnaryOp(op, operand):
            return f"({op}{ast_to_string(operand)})"
        case FuncCall(name, args):
            return f"{name}({', '.join(ast_to_string(a) for a in args)})"
        case CrossAgg(func, args):
            return f"#{func}({', '.join(ast_to_string(a) for a in args)})"
    raise TypeError(f"Unknown AST node type: {type(node)}")
