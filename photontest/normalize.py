"""Canonical expression normalization (PhotonTest + RealTest).

OHLCV word→letter canonicalization matches complete unqualified tokens, so
compound identifiers and qualified item names are preserved.

Invariants / gotchas:
- OHLCV full-word → single-letter must run before RealTest syntax pass when
  inputs use Close/High/… so MA/Highest/Lowest rewrites still match.
- BAR_NUM: function rewrites accept both BarNum and bar_num; final pass maps
  BarNum → bar_num (BUG-7: full OHLCV names + either BarNum alias work).
- realtest_normalize.normalize_realtest_syntax is applied last for source=realtest
  so MIN→min, IIF→if, standalone = → ==, etc.
- Native RTS NaN folds and Boolean provenance refusals belong to the importer;
  shared RealTest normalization also serves prepared Photon/legacy expressions.
"""
from __future__ import annotations

import re

from photontest.realtest_normalize import _preserve_quoted_literals, normalize_realtest_syntax

_BAR_NUM_MIN = r"(?:MIN|min)\s*\(\s*(?:BarNum|bar_num)\s*,\s*(\d+)\s*\)"
_OHLCV_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<![\w.])\b[Cc][Ll][Oo][Ss][Ee]\b(?![\w.])"), "C"),
    (re.compile(r"(?<![\w.])\b[Oo][Pp][Ee][Nn]\b(?![\w.])"), "O"),
    (re.compile(r"(?<![\w.])\b[Hh][Ii][Gg][Hh]\b(?![\w.])"), "H"),
    (re.compile(r"(?<![\w.])\b[Ll][Oo][Ww]\b(?![\w.])"), "L"),
    (re.compile(r"(?<![\w.])\b[Vv][Oo][Ll][Uu][Mm][Ee]\b(?![\w.])"), "V"),
]
_LEGACY_RT_NAMES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<![\w.])\bBarsHeld\b(?![\w.])", re.I), "bars_held"),
    (re.compile(r"(?<![\w.])\bFillPrice\b(?![\w.])", re.I), "fill_price"),
    (re.compile(r"(?<![\w.])\bIsExit\b(?![\w.])", re.I), "is_exit"),
    # S.Equity[k] is a statistic series (strategy_numbers.STATISTIC_SERIES), lowered by the RealTest catalogue pass
    (re.compile(r"(?<![\w.])\bS\.Equity\b(?![\w.])(?!\s*\[)", re.I), "equity"),
    (re.compile(r"(?<![\w.])\bS\.Cash\b(?![\w.])", re.I), "cash"),
    (re.compile(r"(?<![\w.])\bS\.Positions\b(?![\w.])", re.I), "PosCount"),
    (re.compile(r"(?<![\w.])\bS\.Pending\b(?![\w.])", re.I), "PendingCount"),
    (re.compile(r"(?<![\w.])\bS\.NetExp\b(?![\w.])", re.I), "NetExp"),
    (re.compile(r"(?<![\w.])\bS\.LongExp\b(?![\w.])", re.I), "LongExp"),
    (re.compile(r"(?<![\w.])\bS\.ShortExp\b(?![\w.])", re.I), "ShortExp"),
    (re.compile(r"(?<![\w.])\bS\.GrossExp\b(?![\w.])", re.I), "GrossExp"),
]


def _norm_ws(s: str) -> str:
    return _preserve_quoted_literals(str(s), lambda text: " ".join(text.replace("\t", " ").strip().split()))


def _ohlcv_token_to_base(tok: str) -> str:
    t = tok.strip()
    if len(t) == 1:
        return t.upper()
    return {"close": "C", "open": "O", "high": "H", "low": "L", "volume": "V"}[t.lower()]


def _normalize_ohlcv_words(s: str) -> str:
    out = s
    for pat, repl in _OHLCV_PATTERNS:
        out = pat.sub(repl, out)
    return out


def _normalize_legacy_rt_names(s: str) -> str:
    out = s
    for pat, repl in _LEGACY_RT_NAMES:
        out = pat.sub(repl, out)
    return out


def _ma_avail_prefix(tok: str) -> str:
    return "ma_volume" if _ohlcv_token_to_base(tok).upper() == "V" else "ma"


def _realtest_resolve_functions(s: str) -> str:
    ohlcv_arg = r"(Close|Open|High|Low|Volume|[OHLCV])"
    out = s
    out = re.sub(
        rf"(?<![\w.])\bLowest\s*\(\s*{ohlcv_arg}\s*,\s*{_BAR_NUM_MIN}\s*\)",
        lambda m: f"lowest_{_ohlcv_token_to_base(m.group(1))}_{m.group(2)}_avail",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        rf"(?<![\w.])\bHighest\s*\(\s*{ohlcv_arg}\s*,\s*{_BAR_NUM_MIN}\s*\)",
        lambda m: f"highest_{_ohlcv_token_to_base(m.group(1))}_{m.group(2)}_avail",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        rf"(?<![\w.])\bMA\s*\(\s*(?:V|Volume)\s*\*\s*(?:C|Close)\s*,\s*{_BAR_NUM_MIN}\s*\)",
        r"ma_dollar_\1_avail",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        rf"(?<![\w.])\bMA\s*\(\s*(?:C|Close)\s*\*\s*(?:V|Volume)\s*,\s*{_BAR_NUM_MIN}\s*\)",
        r"ma_dollar_\1_avail",
        out,
        flags=re.IGNORECASE,
    )
    # Only C and V have *_avail MA matrices; MA(O|H|L, min(BarNum, n)) stays a call (the engine's rt_ma over
    # available bars), never the close MA.
    out = re.sub(
        rf"(?<![\w.])\bMA\s*\(\s*(Close|Volume|[CV])\s*,\s*{_BAR_NUM_MIN}\s*\)",
        lambda m: f"{_ma_avail_prefix(m.group(1))}_{m.group(2)}_avail",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(r"(?<![\w.])\bCombined\s*\(", "combined(", out, flags=re.IGNORECASE)
    out = re.sub(r"(?<![\w.])\bPositionSum\s*\(", "positionsum(", out, flags=re.IGNORECASE)
    out = re.sub(r"(?<![\w.])\bOrderSum\s*\(", "ordersum(", out, flags=re.IGNORECASE)
    return out


def normalize_expression(
    expr: str,
    *,
    source: str = "photontest",
    resolve_functions: bool = False,
) -> str:
    s = str(expr or "")
    def transform(text):
        text = _normalize_ohlcv_words(text)
        text = _normalize_legacy_rt_names(text)
        text = re.sub(r"(?<![<>=!])=(?![=])", "==", text)
        if source == "realtest":
            text = normalize_realtest_syntax(text)
            if resolve_functions:
                text = _realtest_resolve_functions(text)
        return text
    s = _preserve_quoted_literals(s, transform)
    if source == "realtest":
        s = _realtest_catalogue_functions(s)
    return _norm_ws(s)


_CATALOGUE_CALL = re.compile(
    r"(?<!#)\b(?:Sum|Avg|MinN|SumSince|Top|Date|DateDay|DateMonth|DateYear|DateBars|UntilTrue|Random|AEMA|AESD|"
    r"SymRef|rt_symbol_literal|ToNum|ToDate|Length|Find|Match|Left|Right|Mid|GetField|Replace|ToLower|ToUpper|Format|FormatDate|"
    r"WhenTrue|Peak|PeakBars|Trough|TroughBars|Product|Sequence|Rank|PercentRank|RankN|PercentRankN|"
    r"YInt|Slope|LinReg|StdErr|Skewness|CountTrue|Cross|RRSI|RsiF|ICDF|KAMA|HVOL|SigSpike|NthOfMonth|Days|Item|InSet|Select|Switch|Assert|DataType|DebugEval|Reason|StratRef|TargetPrice|Text|TradeStatAvg|TradeStatMin|TradeStatMax|TradeStatSum|TradeStatStdDev)\s*\(", re.I)


def _realtest_catalogue_functions(text: str) -> str:
    """Lower only native-settled forms; keep Photon-native expressions unchanged."""
    if not re.search(r"\bS\.(?:Equity|Alloc)\s*\[", text, re.I) and not re.search(r"\bS\.(?:FreeCash|RiskFreeRate|Number|StartEquity|WinAmt|LossAmt|Exposure|Exits|Wins|Losses|WinPct|LossPct|WinPctAlloc|LossPctAlloc|NetPct|TWEQ|DDPct|DDDlr|DDBars|MaxDDPct|MaxDDDlr|MaxDDBars|Entries|Compounded|Invested|LongInv|ShortInv|Dividends|FuturesMargin|RollCosts)\b", text, re.I) and not _CATALOGUE_CALL.search(text) and "__rts_symbol" not in text.lower() and not re.search(r'"[^"\n]*"\s*(?:==|!=)|(?:==|!=)\s*"', text) and not re.search(r"#(?:ByGroup|ByMkt|ByEcon|ByCII|ByListNum|ByIndu|BySect|OnePerDate|OnePerSym|SlowCalc)\b", text, re.I):
        return text
    from photontest.expr_ast import (BinOp, Compare, CrossAgg, FuncCall, Number,
                                    Offset, String, UnaryOp, Variable, ast_to_string)
    from photontest.expr_parser import parse_expression

    string_functions = {"tonum", "todate", "length", "find", "match", "left", "right", "mid",
                        "getfield", "replace", "tolower", "toupper", "format", "formatdate"}
    folded_strings = []

    def literal(node):
        if isinstance(node, Number):
            return node.value
        if isinstance(node, UnaryOp) and node.op == "-" and isinstance(node.operand, Number):
            return -node.operand.value
        return None

    def fold_string(name, args):
        # Only preparation-time constants are folded; string matrices do not exist.
        import fnmatch
        if any(not isinstance(arg, String) and literal(arg) is None for arg in args):
            raise ValueError(f"RealTest {name} requires constant arguments; no string runtime")
        values = [arg.value if isinstance(arg, String) else literal(arg) for arg in args]
        def require(types):
            if len(values) != len(types) or any(not isinstance(value, kind) for value, kind in zip(values, types)):
                raise ValueError(f"RealTest {name} has no supported constant argument form")
        def index(value):
            if not isinstance(value, (int, float)) or value != int(value):
                raise ValueError(f"RealTest {name} requires literal integer indices")
            return int(value)
        if name == "length":
            require((str,)); result = len(values[0])
        elif name in {"find", "match"}:
            require((str, str))
            result = (values[0].casefold().find(values[1].casefold()) + 1 if name == "find"
                      else int(fnmatch.fnmatchcase(values[0].casefold(), values[1].casefold())))
        elif name == "tonum":
            if len(values) not in {1, 2} or not isinstance(values[0], str):
                raise ValueError("RealTest ToNum requires a constant string[,integer occurrence]")
            pattern = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
            if len(values) == 1:
                match = re.match(r"\s*(" + pattern + ")", values[0])
                result = float(match.group(1)) if match else 0
            else:
                occurrence = index(values[1]); matches = re.findall(pattern, values[0])
                if occurrence < 1:
                    raise ValueError("RealTest ToNum requires positive occurrence")
                result = float(matches[occurrence-1]) if occurrence <= len(matches) else 0
        elif name == "todate":
            require((str,))
            if re.search(r"[0-9]", values[0]):
                raise ValueError("RealTest ToDate date-text forms error natively: TestScan produces no output; date conversion refused")
            result = 0
        elif name in {"left", "right"}:
            require((str, (int, float))); count = index(values[1])
            if count < 0:
                raise ValueError(f"RealTest {name} requires nonnegative count")
            result = values[0][:count] if name == "left" else values[0][-count:] if count else ""
        elif name == "mid":
            require((str, (int, float), (int, float)))
            start, count = index(values[1]), index(values[2])
            if start < 0 or count < 0:
                raise ValueError("RealTest Mid requires nonnegative start and count")
            start = max(0, start-1); result = values[0][start:start+count]
        elif name == "getfield":
            require((str, str, (int, float))); number = index(values[2])
            if not values[1] or number < 1:
                raise ValueError("RealTest GetField requires a nonempty separator and positive field number")
            fields = values[0].split(values[1]); result = fields[number-1] if number <= len(fields) else ""
        elif name == "replace":
            require((str, str, str)); result = values[0].replace(values[1], values[2])
        elif name in {"tolower", "toupper"}:
            require((str,)); result = values[0].lower() if name == "tolower" else values[0].upper()
        elif name == "format":
            require((str, (int, float))); match = re.fullmatch(r"\{#([0-9]+)\}", values[0])
            if not match or int(match.group(1)) > 12:
                raise ValueError("RealTest Format supports only constant {#n} numeric formatting, n=0..12")
            result = format(values[1], f".{int(match.group(1))}f")
        else:
            raise ValueError(f"RealTest {name} has no supported constant form")
        if isinstance(result, str):
            folded = String(result)
            folded_strings.append(folded)
            return folded
        return Number(float(result))

    def symbol_constant(node):
        return Variable("__rts_symbol_expr_" + ast_to_string(node).encode().hex())

    def contains_symbol_text(node):
        from photontest.expr_ast import walk
        return any(isinstance(child, Variable) and child.name == "__rts_symbol_text" for child in walk(node))

    def rewrite(node):
        if isinstance(node, (BinOp, Compare)):
            left, right = rewrite(node.left), rewrite(node.right)
            if isinstance(node, Compare) and node.op in {"==", "!="}:
                if isinstance(left, String) and isinstance(right, String):
                    equal = left.value.casefold() == right.value.casefold()
                    return Number(float(equal if node.op == "==" else not equal))
                # Symbol = "AAA": the text names a symbol, as $AAA does (its native code; never equal when it
                # names none). The core binds it (tf_resolve._bind_symbol_aliases), on every clock alike.
                if isinstance(left, Variable) and left.name == "__rts_symbol" and isinstance(right, String):
                    right = Variable("__rts_symtext_" + right.value.encode().hex())
                elif isinstance(right, Variable) and right.name == "__rts_symbol" and isinstance(left, String):
                    left = Variable("__rts_symtext_" + left.value.encode().hex())
                candidate = Compare(node.op, left, right)
                if contains_symbol_text(candidate):
                    # Equality is numeric; only the static string side is legal.
                    if not ((contains_symbol_text(left) and isinstance(right, String))
                            or (contains_symbol_text(right) and isinstance(left, String))):
                        raise ValueError("RealTest ?Symbol comparisons require a constant string")
                    return symbol_constant(candidate)
            return type(node)(node.op, left, right)
        if isinstance(node, UnaryOp):
            return UnaryOp(node.op, rewrite(node.operand))
        if isinstance(node, Offset):
            if literal(node.n) == 0:
                return rewrite(node.expr)
            inner = rewrite(node.expr)
            if isinstance(inner, Variable) and inner.name.lower() == 'rtfuturesmargin':
                import math
                count = literal(node.n)
                if ((count is not None and math.isfinite(count) and count >= 0 and count.is_integer())
                    or (isinstance(node.n, Variable) and node.n.name.lower() not in {'nan', 'inf'})):
                    # A bare parameter is inlined and validated before compilation.
                    return Offset(inner, rewrite(node.n))
                raise ValueError('FuturesMargin history offset requires a finite nonnegative integer literal or resolved parameter')
            if literal(node.n) is not None and literal(node.n) < 0:
                raise ValueError("RealTest future bar references are refused: look-ahead")
            from photontest.engine.strategy_numbers import LAGGED_STATISTIC_MAX_BARS
            if isinstance(inner, Variable) and inner.name.lower() in {'s.equity', 's.alloc'}:
                # A statistic series k periods back (strategy_numbers.STATISTIC_SERIES)
                count = literal(node.n)
                if count is not None and count == int(count) and 1 <= count <= LAGGED_STATISTIC_MAX_BARS:
                    return Offset(Variable('RTEquity' if inner.name.lower() == 's.equity' else 'RTAlloc'),
                                  Number(float(count)))
                raise ValueError(f"RealTest {inner.name}[n] needs n a whole-number constant from 1 to "
                                 f"{LAGGED_STATISTIC_MAX_BARS}")
            from photontest.dsl_field_contract import (REALTEST_RUNTIME_NAMES, REALTEST_PREVIOUS_STATISTICS,
                                                       REALTEST_STATISTIC_SERIES_NAMES)
            from photontest.expr_ast import walk
            names = {name.lower() for name in REALTEST_RUNTIME_NAMES + REALTEST_STATISTIC_SERIES_NAMES}
            if any(isinstance(child, Variable) and child.name.lower() in names for child in walk(inner)):
                count = literal(node.n)
                if isinstance(inner, Variable) and inner.name.lower() == 'rtnumber' and count is not None and count >= 0 and count == int(count):
                    return FuncCall('if', (Compare('>', inner, Number(count)),
                                           BinOp('-', inner, Number(count)), Variable('nan')))
                if isinstance(inner, Variable) and count == 1:
                    for statistic in REALTEST_PREVIOUS_STATISTICS:
                        if inner.name.lower() == ('RT'+statistic).lower():
                            return Variable('RTPrev'+statistic)
                from photontest.engine.strategy_numbers import LAGGED_STATISTICS
                if (isinstance(inner, Variable) and inner.name.lower() in LAGGED_STATISTICS and count is not None
                        and count == int(count) and 1 <= count <= LAGGED_STATISTIC_MAX_BARS):
                    # A PhotonTest extension: an equity statistic k periods back (strategy_numbers.LAGGED_STATISTICS)
                    return Offset(inner, Number(float(count)))
                raise ValueError("RealTest statistic history is native-accepted (d4_positive_history_*), but this form needs unimplemented historical or compounding state; only literal S.Number offsets and bare [1] WinAmt/WinPct/Exits/Entries/NetPct/compounded TWEQ are supported")
            return Offset(inner, rewrite(node.n))
        if isinstance(node, Variable):
            if node.name.lower() == 's.riskfreerate':
                raise ValueError("RealTest S.RiskFreeRate is refused: native reference-series rates have no end-to-end runtime mapping")
            if node.name.lower() == "t.points":
                raise ValueError("RealTest T.Points is refused: net split-adjusted points are not a mapped trade alias; use supported trade fields explicitly")
            if node.name.lower() == "t.dividends":
                raise ValueError("RealTest T.Dividends is refused: the pinned native engine rejects this trade formula field; use S.Dividends for test-date dividends")
            if node.name.lower() in {'entrydate', 'bardate'}:
                return Variable('EntryDate' if node.name.lower() == 'entrydate' else 'BarDate')
            from photontest.dsl_field_contract import REALTEST_RUNTIME_STATISTICS
            for statistic in REALTEST_RUNTIME_STATISTICS:
                if node.name.lower() == 's.'+statistic.lower():
                    return Variable('RT'+statistic)
        if isinstance(node, CrossAgg):
            if (node.func.lower() == "oneperdate" and len(node.args) == 1
                    and isinstance(node.args[0], FuncCall) and node.args[0].name.lower() == "extern"
                    and len(node.args[0].args) == 2):
                selector = node.args[0].args[0]
                if (isinstance(selector, Variable) and not selector.name.startswith("@")
                        or isinstance(selector, FuncCall) and selector.name.lower() == "rt_symbol_literal"
                        and len(selector.args) == 1 and isinstance(selector.args[0], String)):
                    # Native f_oneperdate_extern{,_gap,_ma}: identical to the plain symbol Extern.
                    return rewrite(node.args[0])
            if node.func.lower() == "oneperdate":
                raise ValueError("RealTest #OnePerDate is refused except on a symbol Extern: native "
                                 "#OnePerDate C returns 0 for every symbol (f_oneperdate_c)")
            if node.func.lower() == "slowcalc":
                raise ValueError(f"RealTest #{node.func} is unsettled: storage probe failed before executing; rerun required")
            args = tuple(rewrite(a) for a in node.args)
            groups = {"bygroup", "bymkt", "byecon", "bycii", "bylistnum", "byindu", "bysect"}
            if args and isinstance(args[0], CrossAgg) and args[0].func.lower() in groups:
                group = args[0]
                return CrossAgg(group.func, (CrossAgg(node.func, group.args + args[1:]),))
            return CrossAgg(node.func, args)
        if not isinstance(node, FuncCall):
            return node
        name = node.name.lower()
        if name in {"rt_symbol_literal", "symref"}:
            if len(node.args) != 1:
                raise ValueError("RealTest SymRef requires one static string or symbol number")
            arg = rewrite(node.args[0])
            if isinstance(arg, String):
                return Variable(("__rts_symbol_literal_" if name == "rt_symbol_literal" else "__rts_symref_") + arg.value.encode().hex())
            if isinstance(arg, Variable) and arg.name in {"__rts_symbol", "__rts_symbol_text"}:
                return Variable("__rts_symbol")
            if isinstance(arg, Variable) and arg.name.startswith(("__rts_symref_", "__rts_symbol_literal_")):
                return arg
            number = literal(arg)
            if number is not None and int(number) == number:
                return Variable("__rts_symref_num_" + ("neg_" + str(-int(number)) if number < 0 else str(int(number))))
            raise ValueError("RealTest SymRef requires a static symbol string or literal integer; dynamic selectors are unsupported")
        if name == "extern" and len(node.args) == 2:
            selector = rewrite(node.args[0])
            inner = rewrite(node.args[1])
            if isinstance(selector, Variable) and selector.name == "__rts_symbol":
                return inner
            if isinstance(selector, Variable) and selector.name.startswith("__rts_symbol_literal_"):
                return FuncCall(node.name, (String(bytes.fromhex(selector.name[len("__rts_symbol_literal_"):]).decode()), inner))
            return FuncCall(node.name, (selector, inner))
        if name in {"date", "dateyear", "formatdate"}:
            raise ValueError(f"RealTest {node.name} errors natively in the tested form: TestScan produces no output; imported form refused")
        if name in {"untiltrue", "datebars"}:
            raise ValueError(f"RealTest {node.name} is refused: native searches future observations")
        if name == "random":
            raise ValueError("RealTest Random is refused: native RNG values/draw order have not been reproduced")
        if name in {"aema", "aesd"}:
            raise ValueError(f"RealTest {node.name} adaptive initialization is unsettled; factor cannot map to Photon's count")
        if name in {"rrsi", "icdf"}:
            raise ValueError(f"RealTest {node.name} is refused: native numeric values differ from Photon's implementation; exact source semantics remain unsettled")
        if name in {"datatype", "debugeval", "reason", "stratref", "targetprice", "text"}:
            raise ValueError(f"RealTest {node.name} is refused: its diagnostic, string or execution-context behavior has no supported numeric translation")
        args = tuple(rewrite(a) for a in node.args)
        if name == "assert":
            if len(args) not in {1, 2}:
                raise ValueError("RealTest Assert requires condition[, constant text]")
            if len(args) == 2 and not isinstance(args[1], String):
                raise ValueError("RealTest Assert requires constant text; dynamic text is unsupported")
            if isinstance(args[0], String):
                raise ValueError("RealTest Assert requires a numeric condition; string conditions are unsupported")
            constant = literal(args[0])
            if constant is not None and constant != 0:
                return Number(constant)
            return FuncCall("rt_assert", args)
        if name in {"if", "iif"} and len(args) == 3:
            from photontest.expr_ast import walk
            if any(isinstance(child, FuncCall) and child.name in {"rt_assert", "rt_assert_if"}
                   for arg in args for child in walk(arg)):
                return FuncCall("rt_assert_if", args)
        if name in {"positionsum", "ordersum", "setupsum"} and len(args) == 2:
            selector = args[1]
            if isinstance(selector, Variable) and selector.name == "__rts_symbol":
                return FuncCall(node.name, (args[0], Variable("symbol")))
            if isinstance(selector, Variable) and selector.name.startswith(("__rts_symbol_literal_", "__rts_symref_")):
                raise ValueError(f"RealTest {node.name} literal symbol filter is unsupported; use Symbol or an explicit Boolean filter")
        if name == "avg":
            return FuncCall("rt_ma", args)
        if name == "sum" and len(args) == 2 and literal(args[1]) is not None:
            return FuncCall("rt_sum", args)
        if name == "minn" and args and literal(args[0]) is not None:
            # Native rank arguments truncate rather than Photon rounding them.
            return FuncCall(node.name, (Number(float(int(literal(args[0])))), *args[1:]))
        if name == 'combined' and len(args) == 1:
            from photontest.dsl_field_contract import REALTEST_RUNTIME_NAMES, REALTEST_STATISTIC_SERIES_NAMES
            from photontest.expr_ast import walk
            names = {statistic.lower() for statistic in REALTEST_RUNTIME_NAMES + REALTEST_STATISTIC_SERIES_NAMES}
            if any(isinstance(item, Variable) and item.name.lower() in names for item in walk(args[0])):
                return FuncCall('Extern', (Variable('@combined'), args[0]))
        if name in string_functions:
            candidate = FuncCall(node.name, args)
            if contains_symbol_text(candidate):
                from photontest.expr_ast import walk
                if any(isinstance(child, Variable) and child.name != "__rts_symbol_text" for child in walk(candidate)):
                    raise ValueError("RealTest ?Symbol string functions require static arguments; no string runtime")
                if name in {"length", "find", "match", "tonum", "todate"}:
                    return symbol_constant(candidate)
                return candidate
            return fold_string(name, args)
        if name == "top":
            if len(args) != 2 or literal(args[1]) is None:
                raise ValueError("RealTest Top requires value and a positive literal digit count")
            from photontest.realtest_math import leading_digits
            leading_digits(literal(args[0]) if literal(args[0]) is not None else 0, literal(args[1]))
            return FuncCall("rt_top", args)
        if name in {"dateday", "datemonth"}:
            if len(args) != 1:
                raise ValueError(f"RealTest {name} requires one numeric date")
            return FuncCall("rt_date_day" if name == "dateday" else "rt_date_month", args)
        if name in {"tradestatavg", "tradestatmin", "tradestatmax", "tradestatsum", "tradestatstddev"}:
            if not 1 <= len(args) <= 3:
                raise ValueError(f"RealTest {name} requires value[,count[,symbol]]")
            count = FuncCall("tradestatsum", (Number(1),) + args[1:])
            return FuncCall("if", (Compare("==", count, Number(0)), Variable("nan"), FuncCall(name, args)))
        if name == "item":
            if not args or not isinstance(args[0], String):
                raise ValueError("RealTest Item requires a constant item name; no string runtime")
            value = args[0].value
            if len(args) == 2 and literal(args[1]) is not None and "{#}" in value:
                number = literal(args[1])
                if int(number) != number:
                    raise ValueError("RealTest Item formatting is settled only for an integer {#} argument")
                value = value.replace("{#}", str(int(number)))
            elif len(args) != 1:
                raise ValueError("RealTest Item supports a constant name or one constant integer {#} argument")
            if not re.fullmatch(r"[A-Za-z_][\w.]*", value):
                raise ValueError("RealTest Item name has no settled numeric item mapping")
            return Variable(value)
        if name == "inset" and any(isinstance(a, String) for a in args):
            if not all(isinstance(a, String) for a in args):
                raise ValueError("RealTest InSet strings must be constant; no string runtime")
            return Number(float(args[0].value.casefold() in {a.value.casefold() for a in args[1:]}))
        if name == "nthofmonth":
            if len(args) != 2:
                raise ValueError("RealTest NthOfMonth requires weekday and signed ordinal")
            return FuncCall("rt_nthofmonth", tuple(Variable(n) for n in ("DayOfWeek", "Day", "DateMonth", "DateYear")) + args)
        if name == "days":
            from photontest.expr_ast import walk
            if any(isinstance(item, Offset) and literal(item.n) != 0 for arg in args for item in walk(arg)):
                raise ValueError("RealTest Days with lagged dates is refused: native returns a finite startup value before prior bars exist; causal reproduction is unsupported")
            if len(args) not in {2,3} or (len(args) == 3 and not (isinstance(args[2], Variable) and args[2].name == 'false' or literal(args[2]) == 0)):
                raise ValueError("RealTest Days market-calendar/outside-history semantics remain unsettled; use calendar Days(date1,date2)")
            if isinstance(args[0], Variable) and args[0].name.lower() == 'entrydate' and isinstance(args[1], Variable) and args[1].name.lower() == 'bardate':
                args = (args[0], Variable('RTBarDate')) + args[2:]
            return FuncCall("rt_days", args[:2])
        if name in {"whentrue", "sumsince"}:
            if not 2 <= len(args) <= 4:
                raise ValueError(f"RealTest {name} requires condition,value[,count[,occurrence]]")
            count = literal(args[2]) if len(args)>2 else 0
            occurrence = literal(args[3]) if len(args)>3 else 1
            if count is None or count < 0 or count != int(count) or occurrence is None or occurrence <= 0 or occurrence != int(occurrence):
                raise ValueError(f"RealTest {name} requires literal nonnegative count and positive occurrence; forward searches refused")
            if name == "sumsince" and count == 0 and occurrence != 1:
                raise ValueError("RealTest SumSince with count=0 and occurrence=2 errors natively: TestScan produces no output; unbounded multiple-occurrence forms refused")
            return FuncCall("rt_" + name, args[:2] + (Number(count), Number(occurrence)))
        if name in {"peak", "peakbars", "trough", "troughbars"}:
            if len(args) not in {2,3}:
                raise ValueError(f"RealTest {name} requires expr,reversal[,occurrence]")
            return FuncCall("rt_" + name, args)
        if name == "sigspike":
            return FuncCall("rt_sigspike", (Variable("C"),) + args)
        if name == "counttrue":
            if len(args) not in {1,2}:
                raise ValueError("RealTest CountTrue requires condition[,count]")
            return FuncCall("rt_counttrue", args if len(args)==2 else args+(Number(0),))
        if name == "cross":
            if len(args) != 2:
                raise ValueError("RealTest Cross requires two series")
            return FuncCall("rt_cross", args)
        if name == "kama":
            raise ValueError("RealTest KAMA is refused: native initialization/repeated-scan values are not reproduced; materialized Data rerun required")
        if name == "hvol" and len(args) == 2:
            return FuncCall("rt_hvol", (Variable("C"),) + args)
        if name == "percentrank" and len(args) == 2 and literal(args[1]) is not None and literal(args[1]) > 1 and isinstance(args[0], Variable) and args[0].name.lower() not in {"o", "h", "l", "c", "v"}:
            # The existing arbitrary-series kernel already has native tie and
            # full-window semantics. Retain its established formula identity.
            return FuncCall(node.name, args)
        if name in {"product", "sequence", "rank", "percentrank", "rankn", "percentrankn", "yint", "slope", "linreg", "stderr", "skewness"}:
            return FuncCall("rt_" + name, args)
        if name in {"select", "switch"}:
            if len(args) < (2 if name == "select" else 3):
                raise ValueError(f"RealTest {name} requires at least one condition/key and result")
            start = 0 if name == "select" else 1
            pairs = args[start:]
            fallback = pairs[-1] if len(pairs)%2 else Variable("nan")
            for i in range((len(pairs)//2-1)*2, -1, -2):
                condition = pairs[i] if name == "select" else Compare("==", args[0], pairs[i])
                fallback = FuncCall("if", (condition, pairs[i+1], fallback))
            return fallback
        return FuncCall(node.name, args)

    original = parse_expression(text)
    rewritten = rewrite(original)
    from photontest.expr_ast import walk
    folded_ids = {id(item) for item in folded_strings}
    if isinstance(rewritten, String) or contains_symbol_text(rewritten) or any(id(item) in folded_ids for item in walk(rewritten)):
        raise ValueError("RealTest string functions must terminate in a numeric expression; no string runtime")
    return text if rewritten == original else ast_to_string(rewritten)
