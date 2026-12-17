"""Pre-parse text normalisation of RealTest syntax to PhotonTest canonical form.

Applied *before* the Lark parser sees the text.  Only handles syntax-level
differences that the grammar cannot accommodate.  Idempotent — applying twice
produces the same result.

This module intentionally has **zero** imports from the rest of photontest.
"""
from __future__ import annotations

import re

CROSS_GROUP_COLUMNS = {
    "bysect": ("sector", "sect", "gics_sector"),
    "byindu": ("industry", "indu", "gics_industry"),
    "bygroup": ("group", "group_code"),
    "bymkt": ("market", "market_code"),
    "byecon": ("econ", "economic_sector"),
    "bycii": ("cii", "cii_code"),
    "bylistnum": ("list_num", "listnum"),
}
GROUP_METADATA_COLUMNS = frozenset(column for columns in CROSS_GROUP_COLUMNS.values() for column in columns)
# Classification IDs and decimal price grids retain precision in float32 caches.
FLOAT64_METADATA_COLUMNS = GROUP_METADATA_COLUMNS | {
    "binance_tick_size", "tick_size", "price_step", "price_increment",
    "infoshares", "infofloat", "infogics", "infodelist",
    # The exchange grid of StoreValue(specs, ...) (MinOrder: specs compares quantities with it exactly)
    *(f"sv__specs__{field}" for field in ("tick_size", "lot_step", "min_qty", "max_qty", "market_lot_step",
                                          "market_min_qty", "market_max_qty", "min_notional")),
}

# ---------------------------------------------------------------------------
# OHLCV column names  (word-boundary, case-insensitive)
# ---------------------------------------------------------------------------
_OHLCV_MAP: list[tuple[re.Pattern, str]] = [
    (re.compile(r"(?<![\w.])\b[Cc][Ll][Oo][Ss][Ee]\b(?![\w.])"),   "C"),
    (re.compile(r"(?<![\w.])\b[Oo][Pp][Ee][Nn]\b(?![\w.])"),        "O"),
    (re.compile(r"(?<![\w.])\b[Hh][Ii][Gg][Hh]\b(?![\w.])"),        "H"),
    (re.compile(r"(?<![\w.])\b[Ll][Oo][Ww]\b(?![\w.])"),            "L"),
    (re.compile(r"(?<![\w.])\b[Vv][Oo][Ll][Uu][Mm][Ee]\b(?![\w.])"), "V"),
]

# ---------------------------------------------------------------------------
# Function renames  (IIF/iff → if, case-normalise built-ins)
# ---------------------------------------------------------------------------
_FUNC_RENAMES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"(?<![\w.])\b[Ii][Ii][Ff]\s*\("),   "if("),
    (re.compile(r"(?<![\w.])\biff\s*\(",   re.I),    "if("),
    (re.compile(r"(?<![\w.])\bAbs\s*\(",   re.I),    "abs("),
    (re.compile(r"(?<![\w.])\bMIN\s*\("),            "min("),
    (re.compile(r"(?<![\w.])\bMAX\s*\("),            "max("),
    (re.compile(r"(?<![\w.])\bSQRT\s*\(",  re.I),    "sqrt("),
    (re.compile(r"(?<![\w.])\bLOG\s*\(",   re.I),    "log("),
    (re.compile(r"(?<![\w.])\bROUND\s*\(", re.I),    "round("),
]

_REALTEST_SEMANTIC_RENAMES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"(?<![\w.])\bSqr\s*\(", re.I), "sqrt("),
    (re.compile(r"(?<![\w.])\bRound\s*\(", re.I), "rt_round("),
    (re.compile(r"#DenseRank\b(?![\w.])", re.I), "#rtdenserank"),
    (re.compile(r"#PercentRank\b(?![\w.])", re.I), "#rtpctrank"),
    (re.compile(r"(?<![\w.])\b(?:EMA|XAvg)\s*\(", re.I), "rtema("),
    (re.compile(r"(?<![\w.])\bArcSin\s*\(", re.I), "rt_asin("),
    (re.compile(r"(?<![\w.])\bArcCos\s*\(", re.I), "rt_acos("),
    (re.compile(r"(?<![\w.])\bArcTan\s*\(", re.I), "rt_atan("),
    (re.compile(r"(?<![\w.])\bBound\s*\(", re.I), "clamp("),
    (re.compile(r"(?<![\w.])\bSine\s*\(", re.I), "rt_sin("),
    (re.compile(r"(?<![\w.])\bCosine\s*\(", re.I), "rt_cos("),
    (re.compile(r"(?<![\w.])\bTangent\s*\(", re.I), "rt_tan("),
    (re.compile(r"#StdDev\b(?![\w.])", re.I), "#std"),
]

# ---------------------------------------------------------------------------
# RealTest special variable names → PhotonTest canonical names
# ---------------------------------------------------------------------------
_VAR_RENAMES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"(?<![\w.])\bBarsHeld\b(?![\w.])", re.I),  "bars_held"),
    (re.compile(r"(?<![\w.])\bFillPrice\b(?![\w.])",  re.I),  "fill_price"),
    (re.compile(r"(?<![\w.])\bIsExit\b(?![\w.])",     re.I),  "is_exit"),
    (re.compile(r"(?<![\w.])\bBarNum\b(?![\w.])",     re.I),  "bar_num"),
    (re.compile(r"(?<![\w.])\bHighSinceEntry\b(?![\w.])", re.I), "high_since_entry"),
    (re.compile(r"(?<![\w.])\bLowSinceEntry\b(?![\w.])", re.I), "low_since_entry"),
    (re.compile(r"(?<![\w.])\bCloseHighSinceEntry\b(?![\w.])", re.I), "close_high_since_entry"),
    (re.compile(r"(?<![\w.])\bCloseLowSinceEntry\b(?![\w.])", re.I), "close_low_since_entry"),
    (re.compile(r"(?<![\w.])\bHighestSinceEntry\b(?![\w.])", re.I), "highest_since_entry"),
    (re.compile(r"(?<![\w.])\bLowestSinceEntry\b(?![\w.])", re.I), "lowest_since_entry"),
    (re.compile(r"(?<![\w.])\bTrailingHigh\b(?![\w.])", re.I), "trailing_high"),
    (re.compile(r"(?<![\w.])\bTrailingLow\b(?![\w.])", re.I), "trailing_low"),
    (re.compile(r"(?<![\w.])\bTrailHigh\b(?![\w.])", re.I), "trail_high"),
    (re.compile(r"(?<![\w.])\bTrailLow\b(?![\w.])", re.I), "trail_low"),
]

# ---------------------------------------------------------------------------
# Operator: standalone '=' (comparison) → '=='
# Must NOT touch >=, <=, !=, ==.
# Strategy: negative lookbehind for [><!]=? and negative lookahead for =.
# ---------------------------------------------------------------------------
_SINGLE_EQ = re.compile(r"(?<![><!=])=(?!=)")

# ---------------------------------------------------------------------------
# RealTest symbol literals: "$BTCUSDT" → "BTCUSDT".
# The Lark grammar's NAME token excludes "$", so any symbol-literal prefix must be stripped before
# parsing. In RealTest "$" denotes a symbol literal (e.g. Extern($BTCUSDT, expr)); stripping yields a
# bare symbol name that the cross-symbol Extern evaluator / grammar accept. A name that is not an
# ASCII identifier (digit-leading or non-ASCII, e.g. $1INCH, $币安人生USDT) becomes a quoted literal.
# ---------------------------------------------------------------------------
_SYMBOL_LITERAL = re.compile(r"\$(\w+)")


def _symbol_literal(match: re.Match) -> str:
    name = match.group(1)
    return name if name.isascii() and not name[0].isdigit() else '"' + name + '"'

_CROSS_AGG_NAMES = {
    "rank",
    "denserank",
    "pctrank",
    "avg",
    "sum",
    "count",
    "std",
    "median",
    "highest",
    "lowest",
    "percentile",
    "zscore",
    "oneperdate",
    "onepersym",
    "bysect",
    "byindu",
    "bygroup", "bymkt", "byecon", "bycii", "bylistnum",
    "slowcalc",
    "rtdenserank",
    "rtpctrank",
}
_CROSS_AGG_PREDICATE_SPACE_FORM_NAMES = {"sum", "count"}
_CROSS_AGG_SPACE_FORM = re.compile(r"#(?P<name>[A-Za-z_]\w*)[ \t]+", re.S)


def _find_matching_paren(text: str, open_idx: int) -> int | None:
    depth = 0
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return idx
    return None


def _space_form_operand_end(text: str, start: int, *, include_predicate: bool = False) -> int:
    depth = 0
    idx = start
    while idx < len(text):
        ch = text[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                break
            depth -= 1
        if depth == 0:
            if ch == ",":
                break
            if include_predicate:
                idx += 1
                continue
            if ch.isspace():
                lookahead = idx + 1
                while lookahead < len(text) and text[lookahead].isspace():
                    lookahead += 1
                if lookahead >= len(text) or text[lookahead] in ",<>=&|)":
                    break
                if text[lookahead] == "!" and lookahead + 1 < len(text) and text[lookahead + 1] == "=":
                    break
            if ch in "<>=":
                break
            if ch == "!" and idx + 1 < len(text) and text[idx + 1] == "=":
                break
            tail = text[idx:]
            if re.match(r"\s+(?:and|or)\b", tail, flags=re.I):
                break
            if re.match(r"\s*[&|]", tail):
                break
        idx += 1
    return idx


def _normalize_cross_agg_space_form(text: str) -> str:
    """Canonicalize RealTest ``#rank Expr`` style aggregate calls."""
    out: list[str] = []
    idx = 0
    while idx < len(text):
        match = _CROSS_AGG_SPACE_FORM.search(text, idx)
        if match is None:
            out.append(text[idx:])
            break
        hash_idx = match.start()
        name = match.group("name")
        rest_idx = match.end()
        out.append(text[idx:hash_idx])
        if name.lower() not in _CROSS_AGG_NAMES:
            out.append(text[hash_idx:rest_idx])
            idx = rest_idx
            continue
        while rest_idx < len(text) and text[rest_idx].isspace():
            rest_idx += 1
        if rest_idx >= len(text):
            out.append(text[hash_idx:])
            break
        if text[rest_idx] == "(":
            close_idx = _find_matching_paren(text, rest_idx)
            if close_idx is None:
                out.append(text[hash_idx:])
                break
            operand = _normalize_cross_agg_space_form(text[rest_idx + 1:close_idx])
            out.append(f"#{name}({operand})")
            idx = close_idx + 1
            continue
        end_idx = _space_form_operand_end(
            text,
            rest_idx,
            include_predicate=name.lower() in _CROSS_AGG_PREDICATE_SPACE_FORM_NAMES,
        )
        operand = _normalize_cross_agg_space_form(text[rest_idx:end_idx].strip())
        out.append(f"#{name}({operand})" if operand else text[hash_idx:end_idx])
        idx = end_idx
    return "".join(out)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

QUOTED_LITERAL = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')


def _preserve_quoted_literals(text, transform):
    """Run regex syntax rewrites while preserving the bytes of string literals."""
    prefix = "__quoted_literal_"
    while prefix in text:
        prefix += "_"
    literals = []
    def mask(match):
        literals.append(match.group(0))
        return f'"{prefix}{len(literals)-1}"'
    masked = QUOTED_LITERAL.sub(mask, text)
    result = transform(masked)
    for index, literal in enumerate(literals):
        result = result.replace(f'"{prefix}{index}"', literal)
    return result


def normalize_expression_syntax(text: str) -> str:
    """Normalize shared expression syntax without changing native function meaning."""
    if not text:
        return text

    def transform(s):
        for pat, repl in _OHLCV_MAP:
            s = pat.sub(repl, s)
        for pat, repl in _FUNC_RENAMES:
            s = pat.sub(repl, s)
        for pat, repl in _VAR_RENAMES:
            s = pat.sub(repl, s)
        s = _SINGLE_EQ.sub("==", s)
        s = _SYMBOL_LITERAL.sub(_symbol_literal, s)
        return _normalize_cross_agg_space_form(s)
    return _preserve_quoted_literals(text, transform)


def normalize_realtest_syntax(text: str) -> str:
    """Transform RealTest expression syntax and semantics to canonical form.

    Only syntax-level differences that the Lark grammar cannot accommodate.
    Applied **before** parsing.

    Transforms:
      - OHLCV column names: Close/CLOSE → C, Open → O, etc.
      - Function renames: IIF/iff → if, Abs → abs, MIN → min, MAX → max
      - Variable renames: BarsHeld → bars_held, FillPrice → fill_price
      - Operator: standalone = → == (not >=, <=, !=, ==)
    """
    # Preserve PhotonTest's native sqr/round/cross-rank meanings. Only source
    # identified as RealTest is lowered onto these explicit compatibility ops.
    def transform(s):
        # Preserve RTS symbol literals before the shared Photon syntax pass.
        s = re.sub(r"(?<![\w.])\$\$?(\w[\w.]*)",
                   lambda m: 'rt_symbol_literal("' + ('$' if m.group(0).startswith('$$') else '') + m.group(1) + '")', s)
        # The tickers just written are string literals too: $R is Ryder System, not the bar range.
        return _preserve_quoted_literals(s, rewrite_words)

    def rewrite_words(s):
        # RealTest's intraday bar size names (`Extern(~4-Hour, x)`, `~30-Minute`) are not names to the grammar
        # (`4-Hour` is a subtraction): write them as the timeframe aliases H4 / M30 (strategy_clock); a size
        # PhotonTest has no clock for stays an unknown timeframe there
        s = re.sub(r"(\bExtern\s*\(\s*~\s*)(\d+)-(minute|hour)s?\b",
                   lambda m: m.group(1) + m.group(3)[0].upper() + m.group(2), s, flags=re.I)
        s = re.sub(r"(?<![\w.])\?Symbol\b(?![\w.])", "__rts_symbol_text", s, flags=re.I)
        for name, canonical in (("Month", "DateMonth"), ("Year", "DateYear"),
                                ("Week", "RTWeek"), ("Symbol", "__rts_symbol"),
                                ("Contracts", "Shares")):
            s = re.sub(r"(?<![\w.])" + name + r"\b(?![\w.]|\s*\()", canonical, s, flags=re.I)
        s = re.sub(r"(?<![\w.])(?:Range|R)\b(?![\w.]|\s*\()", "(H - L)", s, flags=re.I)
        s = re.sub(r"(?<![\w.])WAvg\s*\(", "WMA(", s, flags=re.I)
        s = re.sub(r"(?<![\w.])PctChg\s*\(", "ROC(", s, flags=re.I)
        s = s.replace("<>", "!=")
        for pat, repl in _REALTEST_SEMANTIC_RENAMES:
            s = pat.sub(repl, s)
        return normalize_expression_syntax(s)
    return _preserve_quoted_literals(text, transform)
