"""Variable substitution for the PhotonTest expression language.

Supports ``vars`` (per-strategy) and ``library`` (portfolio-wide) text
substitution.  Applied *before* AST parsing so variables are purely
syntactic shortcuts — no new evaluation semantics.

Usage::

    from photontest.vars_substitute import substitute_vars, validate_var_names

    merged = {"fast": "ma_10", "slow": "ma_50", "thresh": "1.02"}
    result = substitute_vars("C / fast > thresh & C > slow", merged)
    # → "C / ma_10 > 1.02 & C > ma_50"
"""
from __future__ import annotations

import copy
import re
from typing import Any, Sequence

from .dsl_field_contract import STRATEGY_EXPRESSION_FIELDS, rewrite_target_events, target_event_formulas
from .position_context import TRAILING_WATERMARK_NAMES

# ---------------------------------------------------------------------------
# Built-in names that cannot be used as var names
# ---------------------------------------------------------------------------

_RESERVED_NAMES: set[str] = {
    # OHLCV
    "O", "H", "L", "C", "V",
    "o", "h", "l", "c", "v",
    "open", "high", "low", "close", "volume",
    # Position context
    "bars_held", "fill_price", "is_exit", "position_shares", "bar_num",
    # Bar context
    "barnum", "bardate", "dayofweek", "datemonth", "dateyear", "day",
    "datebars", "barsleft", "endofweek", "endofyear", "nthofmonth", "tradingdayofmonth", "tradingdaysleftinmonth",
    "periodselected",
    "endofmonth", "endofquarter", "endofday", "bartime", "sessionbarnum",
    # Special values
    "nan", "inf", "true", "false",
    # Built-in functions
    "if", "iff", "iif", "min", "max", "abs", "round", "sqrt", "log", "pow",
    "ma", "ema", "rma", "rsi", "rrsi", "atr", "roc", "adx", "cci", "highest", "lowest",
    "hhv", "llv", "stddev", "hvol", "natr", "dctop", "dcbot", "dcmid", "kctop", "kcbot", "kcmid",
    # numpy
    "np",
}
_RESERVED_NAMES.update(TRAILING_WATERMARK_NAMES)

# Valid var name pattern: must start with letter/underscore, contain only
# alphanumeric/underscore, and be at least 2 chars to avoid collisions
# with single-letter OHLCV names.
_VAR_NAME_RX = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]+$")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class VarNameError(Exception):
    """Raised when a variable name is invalid or collides with a built-in."""
    pass


def validate_var_names(
    names: Sequence[str],
    *,
    extra_reserved: set[str] | None = None,
) -> list[str]:
    """Validate variable names.  Returns list of error messages (empty = ok).

    Rules:
      - Must match ``[a-zA-Z_][a-zA-Z0-9_]+`` (2+ chars)
      - Must not collide with built-in names (case-insensitive)
      - Must not look like an indicator name (``ma_20``, ``rsi_14``, etc.)
    """
    errors: list[str] = []
    reserved = _RESERVED_NAMES | (extra_reserved or set())
    reserved_lower = {n.lower() for n in reserved}

    indicator_rx = re.compile(
        r"^(ma|ema|rma|rsi|atr|roc|adx|cci|stddev|variance|esd|bbmid|bbtop|bbbot|bbtrend|chaikinvol|hvol|natr|dctop|dcbot|dcmid|kctop|kcbot|kcmid|"
        r"highest|lowest|ma_volume|ma_dollar)_\d+",
        re.IGNORECASE,
    )

    for name in names:
        if not _VAR_NAME_RX.match(name):
            errors.append(
                f"Invalid var name '{name}': must be 2+ chars, "
                f"alphanumeric/underscore, start with letter or underscore"
            )
        elif name.lower() in reserved_lower:
            errors.append(f"Var name '{name}' collides with built-in name")
        elif indicator_rx.match(name):
            errors.append(
                f"Var name '{name}' looks like an indicator name — "
                f"use a different name to avoid confusion"
            )
    return errors


# ---------------------------------------------------------------------------
# Substitution
# ---------------------------------------------------------------------------

def merge_vars(
    library: dict[str, str] | None,
    strategy_vars: dict[str, str] | None,
) -> dict[str, str]:
    """Merge portfolio library and per-strategy vars.

    Strategy vars take precedence over library vars.
    """
    merged: dict[str, str] = {}
    if library:
        merged.update(library)
    if strategy_vars:
        merged.update(strategy_vars)
    return merged


def substitute_vars(expr: str, vars_dict: dict[str, str]) -> str:
    """Apply variable substitution to an expression string.

    Each key in *vars_dict* is replaced with its value using word-boundary
    matching.  Substitution is truly single-pass (no recursion) — all matches
    are found and replaced simultaneously so that a replacement value is never
    itself subject to further substitution.

    Longer var names are matched first to prevent partial matches
    (e.g., ``slow_ma`` is matched before ``slow``).
    """
    if not expr or not vars_dict:
        return expr

    # Build a single combined regex: \b(name1|name2|...)\b
    # Sort by length descending so longer names match first
    sorted_names = sorted(vars_dict, key=len, reverse=True)
    combined = r"\b(" + "|".join(re.escape(n) for n in sorted_names) + r")\b"

    def _replace(m: re.Match) -> str:
        value = vars_dict[m.group(0)]
        # Parenthesise compound values so `rng / C` with rng: H - L keeps its precedence.
        return value if re.fullmatch(r"\s*[\w.]+\s*", value) else f"({value})"

    return re.sub(combined, _replace, expr)


# Every strategy field whose text ``vars`` apply to: each expression field plus
# ``daily_setup``. Selector expressions are handled separately (they live in the
# strategy's resolved selector contract).
STRATEGY_VAR_FIELDS: tuple[str, ...] = STRATEGY_EXPRESSION_FIELDS + ("daily_setup",)


def _strategy_getter(strategy: Any):
    if isinstance(strategy, dict):
        return strategy.get
    return lambda name, default=None: getattr(strategy, name, default)


def apply_strategy_vars(strategies: list[Any]) -> list[Any]:
    """Substitute each strategy's ``vars`` into all of its expression text, once.

    Every run path calls this before any expression is analysed, prepared, or
    compiled, so a var means the same thing in every field. Each strategy with
    vars is returned as a copy whose ``vars`` are cleared, which makes a second
    call a no-op and stops any later stage from substituting again (vars are
    single-pass). The input list is returned unchanged when no strategy has vars.
    """
    rewritten: list[Any] = []
    changed = False
    for strategy in strategies:
        get = _strategy_getter(strategy)
        variables = dict(get("vars", None) or {})
        if not variables:
            rewritten.append(strategy)
            continue
        updates: dict[str, Any] = {"vars": None}
        for field in STRATEGY_VAR_FIELDS:
            value = get(field, None)
            if isinstance(value, str) and value:
                updates[field] = substitute_vars(value, variables)
        events = rewrite_target_events(strategy, lambda text: substitute_vars(text, variables))
        if events is not None:
            updates["target_events"] = events
        selector = get("_selector_contract", None)
        if hasattr(selector, "to_dict") and callable(selector.to_dict):
            selector = selector.to_dict()
        if isinstance(selector, dict):
            from .selectors.contracts import SELECTOR_EXPRESSION_KEYS

            selector = dict(selector)
            for key in SELECTOR_EXPRESSION_KEYS:
                value = selector.get(key)
                if isinstance(value, str) and value:
                    selector[key] = substitute_vars(value, variables)
            updates["_selector_contract"] = selector
        if isinstance(strategy, dict):
            new_strategy = {**strategy, **updates}
        else:
            new_strategy = copy.copy(strategy)
            for field, value in updates.items():
                setattr(new_strategy, field, value)
        rewritten.append(new_strategy)
        changed = True
    return rewritten if changed else strategies


def compiled_expression_texts(strategy: Any) -> list[str]:
    """Each expression field's text as the compiler compiles it (vars applied)."""
    substituted = apply_strategy_vars([strategy])[0]
    get = _strategy_getter(substituted)
    texts: list[str] = []
    for field in STRATEGY_EXPRESSION_FIELDS:
        value = get(field, None)
        if isinstance(value, str):
            texts.append(value)
    texts.extend(text for _, text in target_event_formulas(substituted))
    return texts
