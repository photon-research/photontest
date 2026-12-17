"""Static analysis over PhotonTest expression ASTs.

All functions walk the AST without evaluating it — no numpy, no data
dependency.  Used for indicator auto-derivation, validation, and
determining evaluation mode (vectorised vs per-bar).
"""
from __future__ import annotations

import re
from typing import Iterator

from photontest.expr_ast import (
    BinOp,
    Compare,
    CrossAgg,
    Expr,
    FuncCall,
    Number,
    Offset,
    UnaryOp,
    Variable,
    walk,
)

# ---------------------------------------------------------------------------
# Indicator name detection
# ---------------------------------------------------------------------------

# Known indicator families: name_period pattern
_INDICATOR_RX = re.compile(
    r"^(ma|ema|rma|rsi|atr|roc|adx|cci|stddev|variance|esd|bbmid|bbtop|bbbot|bbtrend|chaikinvol|hvol|natr|dctop|dcbot|dcmid|vol_rank|ker|"
    r"highest|lowest|ma_volume|ma_dollar)_"
    r"([a-zA-Z]_)?(\d+)(_avail)?$",
    re.IGNORECASE,
)

# Function names that map to indicators
_FUNC_TO_INDICATOR: set[str] = {
    "ma", "ema", "rma", "rsi", "atr", "roc", "adx", "cci",
    "highest", "lowest", "stddev", "variance", "esd", "bbtrend", "chaikinvol",
    "hvol", "natr", "dctop", "dcbot", "dcmid", "kctop", "kcbot", "kcmid",
    "volrank", "tr", "truerange", "adl", "pvt", "ker", "athc",
    "hhv", "llv",
}

# OHLCV and built-in names (not indicators)
_BUILTINS: set[str] = {
    "O", "H", "L", "C", "V",
    "o", "h", "l", "c", "v",
    "bars_held", "fill_price", "is_exit", "position_shares",
    "high_since_entry", "low_since_entry",
    "close_high_since_entry", "close_low_since_entry",
    "highest_since_entry", "lowest_since_entry",
    "trailing_high", "trailing_low",
    "trail_high", "trail_low",
    "bar_num",
    "nan", "inf", "true", "false",
}

# Position-context variables
_POSITION_VARS: set[str] = {
    "bars_held", "fill_price", "is_exit", "position_shares",
    "high_since_entry", "low_since_entry",
    "close_high_since_entry", "close_low_since_entry",
    "highest_since_entry", "lowest_since_entry",
    "trailing_high", "trailing_low",
    "trail_high", "trail_low",
}


# ---------------------------------------------------------------------------
# Public analysis functions
# ---------------------------------------------------------------------------

def collect_indicators(node: Expr) -> set[str]:
    """Return the set of indicator names referenced in the AST.

    Detects both variable-style references (``ma_20``, ``rsi_14``) and
    function-call patterns (``ma(C, 20)`` → ``ma_20``).

    Does NOT include OHLCV (C, O, H, L, V) or position variables.
    """
    indicators: set[str] = set()
    for n in walk(node):
        match n:
            case Variable(name):
                if name.lower() not in {k.lower() for k in _BUILTINS} and _indicator_request_for_name(name) is not None:
                    indicators.add(name)
            case FuncCall(name, args):
                col = _func_call_to_indicator(name, list(args))
                if col:
                    indicators.add(col)
    return indicators


def collect_variables(node: Expr) -> set[str]:
    """Return all variable names referenced in the AST (including OHLCV)."""
    return {n.name for n in walk(node) if isinstance(n, Variable)}


def collect_functions(node: Expr) -> set[str]:
    """Return all function names called in the AST."""
    return {n.name for n in walk(node) if isinstance(n, FuncCall)}


def collect_cross_aggs(node: Expr) -> set[str]:
    """Return all cross-aggregation function names (rank, sum, avg, ...)."""
    return {n.func for n in walk(node) if isinstance(n, CrossAgg)}


def needs_position_context(node: Expr) -> bool:
    """True if the expression references position-context variables.

    Position-context variables (``bars_held``, ``fill_price``, etc.) are only
    available in per-bar exit evaluation, not in vectorised row compilation.
    """
    for n in walk(node):
        if isinstance(n, Variable) and n.name in _POSITION_VARS:
            return True
    return False


def validate(node: Expr, available: set[str]) -> list[str]:
    """Check that all referenced names exist in *available*.

    Returns a list of error messages (empty = valid).  Ignores built-in
    names, numeric literals, and function/cross-agg calls.
    """
    errors: list[str] = []
    check = available | _BUILTINS
    for n in walk(node):
        if isinstance(n, Variable) and n.name not in check and n.name.lower() not in {k.lower() for k in check}:
            errors.append(f"Unknown variable '{n.name}'")
    return errors


def max_offset(node: Expr) -> int:
    """Return the maximum static lookback offset in the AST.

    For ``C[5]`` returns 5.  For ``C[a]`` where *a* is non-literal returns 0
    (can't determine statically).  Used for warmup period calculation.
    """
    best = 0
    for n in walk(node):
        if isinstance(n, Offset) and isinstance(n.n, Number):
            best = max(best, int(n.n.value))
    return best


# ---------------------------------------------------------------------------
# AST-based auto-indicator derivation
# ---------------------------------------------------------------------------

def derive_indicator_requests(expressions: list[str]) -> dict:
    """Derive indicator requests from expression strings using AST analysis.

    Parses each expression, walks the AST to find indicator references, and
    converts them to the structured request format consumed by
    ``engine.indicators.compute_indicators()``.

    Returns a dict with indicator families and their periods, matching the
    format of ``expr_analysis.collect_indicator_requests()``.
    """
    from photontest.expr_parser import parse_expression
    from photontest.realtest_normalize import normalize_expression_syntax

    flat_indicators: set[str] = set()

    for expr in expressions:
        if not expr:
            continue
        try:
            normalized = normalize_expression_syntax(expr)
            ast = parse_expression(normalized)
            flat_indicators |= collect_indicators(ast)
        except Exception:
            pass  # skip unparseable expressions

    return _flat_indicators_to_requests(flat_indicators)


def _flat_indicators_to_requests(indicators: set[str]) -> dict:
    """Convert flat indicator names (``ma_20``, ``rsi_14``) to structured request dict."""
    from photontest.expr_analysis import collect_indicator_requests

    req = collect_indicator_requests([])

    for name in indicators:
        single = _indicator_request_for_name(name)
        if single is None:
            continue
        _merge_request_dict(req, single)

        for family in ("highest", "lowest"):
            for _, periods in (single.get(f"{family}_base", {}) or {}).items():
                req.setdefault(family, set()).update(periods)

    return req


# ---------------------------------------------------------------------------
# High-level expression validation
# ---------------------------------------------------------------------------

def ast_validate_expression(
    expr: str,
    *,
    available: set[str] | None = None,
    vars_dict: dict[str, str] | None = None,
) -> list[str]:
    """Validate an expression string using the AST pipeline.

    Returns a list of error messages (empty = valid).

    Steps:
      1. Apply variable substitution (if *vars_dict* given)
      2. Normalize RealTest syntax
      3. Parse into AST
      4. Validate referenced names against *available* (if given)

    Compared to the legacy ``eval()`` approach, this gives precise syntax-error
    messages with position information rather than generic ``SyntaxError``.
    """
    from photontest.expr_parser import parse_expression, ExpressionSyntaxError
    from photontest.realtest_normalize import normalize_expression_syntax

    errors: list[str] = []
    if not expr or not isinstance(expr, str):
        return errors

    # Step 1: variable substitution
    final_expr = expr
    if vars_dict:
        from photontest.vars_substitute import substitute_vars
        final_expr = substitute_vars(final_expr, vars_dict)

    # Step 2+3: normalize and parse
    try:
        normalized = normalize_expression_syntax(final_expr)
        node = parse_expression(normalized)
    except ExpressionSyntaxError as e:
        errors.append(f"Syntax error: {e}")
        return errors
    except Exception as e:
        errors.append(f"Parse error: {e}")
        return errors

    # Step 4: validate names
    if available is not None:
        errors.extend(validate(node, available))

    return errors


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _func_call_to_indicator(name: str, args: list[Expr]) -> str | None:
    """Try to derive an indicator column name from a function call.

    ``ma(C, 20)`` → ``"ma_20"``
    ``highest(H, 20)`` → ``"highest_H_20"``
    """
    from photontest.engine.indicator_registry import ast_to_indicator_name

    return ast_to_indicator_name(name, args)


def _indicator_request_for_name(name: str) -> dict | None:
    from photontest.engine.indicator_registry import indicator_name_to_request

    return indicator_name_to_request(name)


def _merge_request_dict(target: dict, fragment: dict) -> None:
    for key, value in fragment.items():
        if isinstance(value, dict):
            existing = target.setdefault(key, {})
            for sub_key, sub_values in value.items():
                existing.setdefault(sub_key, set()).update(sub_values)
        elif isinstance(value, set):
            target.setdefault(key, set()).update(value)
        else:
            target[key] = value
