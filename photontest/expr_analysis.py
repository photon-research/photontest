"""
Expression analysis for shared indicator requests.

Lightweight parser that scans strategy expressions to infer indicator families,
their parameters, and base lookbacks. This initial version is conservative and
handles the common "name_param" and simple function forms.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, Optional, Sequence

from photontest.dsl_field_contract import STRATEGY_EXPRESSION_FIELDS, target_event_formulas
from photontest.expr_ast import FuncCall, Variable, walk
from photontest.expr_parser import parse_expression
from photontest.ta_namespace import ta_ast_to_matrix_name


INDICATOR_PATTERNS = {
    # Patterns handle both name_N and name(C,N) or name(N) formats
    # Support: RSI14, rsi_14, RSI(14), RSI(C,14)
    "rsi": re.compile(r"\brsi(?:_(\d+)|(\d+)|\s*\(\s*(?:[OHLCV]\s*,\s*)?(\d+)\s*\))", re.IGNORECASE),
    # Support: ATR14, atr_14, ATR(14)
    "atr": re.compile(r"\batr(?:_(\d+)|(\d+)|\s*\(\s*(\d+)\s*\))", re.IGNORECASE),
    # MA handles: ma_5, MA(5), MA(C,5), MA(C, 5)
    "ma": re.compile(r"\bma(?:_(\d+)|(\d+)|\s*\(\s*(?:C\s*,\s*)?(\d+)\s*\))", re.IGNORECASE),
    # EMA handles: ema_5, EMA(5), EMA(C,5)
    "ema": re.compile(r"\bema(?:_(\d+)|(\d+)|\s*\(\s*(?:C\s*,\s*)?(\d+)\s*\))", re.IGNORECASE),
    # RMA handles: rma_5, RMA(5), RMA(C,5)
    "rma": re.compile(r"\brma(?:_(\d+)|(\d+)|\s*\(\s*(?:C\s*,\s*)?(\d+)\s*\))", re.IGNORECASE),
    # KER handles: ker_10, KER(10), KER(C,10)
    "ker": re.compile(r"\bker(?:_(\d+)|(\d+)|\s*\(\s*(?:C\s*,\s*)?(\d+)\s*\))", re.IGNORECASE),
    # Support: ROC30, roc_30, ROC(30), ROC(C,30)
    "roc": re.compile(r"\broc(?:_(\d+)|(\d+)|\s*\(\s*(?:C\s*,\s*)?(\d+)\s*\))", re.IGNORECASE),
    # Support: ADX30, adx_30, ADX(30), PDI(30), MDI(30)
    "adx": re.compile(r"\b(?:adx|pdi|mdi)(?:_(\d+)|(\d+)|\s*\(\s*(\d+)\s*\))", re.IGNORECASE),
    # Support: CCI14, cci_14, CCI(14), CCI(C,14)
    "cci": re.compile(r"\bcci(?:_(\d+)|(\d+)|\s*\(\s*(?:C\s*,\s*)?(\d+)\s*\))", re.IGNORECASE),
    "lowest": re.compile(r"\blowest[_\(]?(\d+)?", re.IGNORECASE),
    "highest": re.compile(r"\bhighest[_\(]?(\d+)?", re.IGNORECASE),
    # Bollinger band aliases
    "bbmid": re.compile(r"\bbb(mid|middle)?[_\(]?(\d+)?", re.IGNORECASE),
    "bbtop": re.compile(r"\bbb(top|upper)?[_\(]?(\d+)?", re.IGNORECASE),
    "bbbot": re.compile(r"\bbb(bot|lower)?[_\(]?(\d+)?", re.IGNORECASE),
}

_MA_DOLLAR_RX = re.compile(
    r"\bMA\s*\(\s*(?:V\s*\*\s*C|C\s*\*\s*V)\s*,\s*(\d+)\s*\)",
    re.IGNORECASE,
)


def _ensure_set(d: Dict, key: str):
    if key not in d:
        d[key] = set()


def collect_lookbacks(expressions: Iterable[str]) -> Dict[str, set]:
    """Collect base lookbacks like C[N], H[N], L[N], O[N], V[N]."""
    lb = {"C": set(), "H": set(), "L": set(), "O": set(), "V": set()}
    pat = re.compile(r"\b([OHLCV])\s*\[(\d+)\]")
    for expr in expressions:
        if not expr:
            continue
        for m in pat.finditer(expr):
            col = m.group(1)
            off = int(m.group(2))
            lb[col].add(off)
    return {k: v for k, v in lb.items() if v}


def _ints_from_matches(rx: re.Pattern, expr: str) -> set:
    vals = set()
    for m in rx.finditer(expr):
        # Check all groups for a valid integer
        for g in m.groups():
            if g is None or not g.strip():
                continue
            try:
                vals.add(int(float(g)))
                break  # Take first valid match
            except Exception:
                pass
    return vals


_SHORTHAND_VAR_RX = re.compile(r"^(ma|ema|rsi|roc|cci|atr|adx)(\d+)$", re.IGNORECASE)


def _canonical_indicator_variable_name(name: str) -> str:
    match = _SHORTHAND_VAR_RX.match(str(name))
    if not match:
        return str(name)
    return f"{match.group(1).lower()}_{int(match.group(2))}"


def _merge_request(dst: Dict, src: Dict) -> None:
    for key, value in src.items():
        if isinstance(value, dict):
            target = dst.setdefault(key, {})
            for subkey, subvalue in value.items():
                if isinstance(subvalue, dict):
                    inner = target.setdefault(subkey, {})
                    for inner_key, inner_value in subvalue.items():
                        inner.setdefault(inner_key, set()).update(inner_value)
                else:
                    target.setdefault(subkey, set()).update(subvalue)
            continue
        if isinstance(value, set):
            dst.setdefault(key, set()).update(value)
            continue
        if isinstance(value, bool):
            dst[key] = bool(dst.get(key) or value)


def collect_indicator_requests(
    strategies: Sequence[object],
    library_exprs: Optional[Iterable[str]] = None,
) -> Dict:
    """Walk strategy expressions and infer indicator families and params.

    Returns a request spec suitable for engine.indicators.compute_indicators.
    """
    from photontest.engine.indicator_registry import ast_to_indicator_name, indicator_name_to_request

    # Aggregate expressions of interest
    exprs = []
    for s in strategies:
        for attr in STRATEGY_EXPRESSION_FIELDS:
            v = getattr(s, attr, None)
            if isinstance(v, str):
                exprs.append(v)
        exprs.extend(text for _, text in target_event_formulas(s))
    for expr in (library_exprs or ()):
        if isinstance(expr, str):
            exprs.append(expr)

    req = {
        "ma": set(),
        "ema": set(),
        "rtema": set(),
        "rma": set(),
        "rsi": set(),
        "atr": set(),
        "roc": set(),
        "adx": set(),
        "cci": set(),
        "lowest": set(),
        "highest": set(),
        "lowest_base": {},   # e.g., {'C': {10,20}}
        "highest_base": {},  # e.g., {'C': {10}}
        "ma_volume": set(),
        "ma_dollar": set(),
        "vol_rank": set(),
        "bb": set(),  # tuples of (period, k)
        "sum": set(),  # rolling sum periods
        "sum_base": {},  # e.g., {'C': {10}} for Sum(C, 10)
        "sumsq_base": {},  # e.g., {'C': {10}} for SumSQ(C, 10)
        "percentrank": set(),  # periods for PercentRank(C, n)
        "percentrank_base": {},  # e.g., {'C': {20}} for PercentRank(C, 20)
        "stddev": set(),  # periods for StdDev(C, n)
        "stddev_base": {},  # e.g., {'C': {20}} for StdDev(C, 20)
        "variance_base": {},  # e.g., {'C': {20}} for Variance(C, 20)
        "esd_base": {},  # e.g., {'C': {20}} for ESD(C, 20)
        "stderr_base": {},  # e.g., {'C': {20}} for StdErr(C, 20)
        "stderr_pair_base": {},  # e.g., {('C', 'O'): {20}} for StdErr(C, O, 20)
        "kurtosis_base": {},  # e.g., {'C': {20}} for Kurtosis(C, 20)
        "skewness_base": {},  # e.g., {'C': {20}} for Skewness(C, 20)
        "down_days": set(),  # periods for CountTrue(C < C[1], n)
        "up_days": set(),  # periods for CountTrue(C > C[1], n)
        "since_high": set(),  # periods for SinceHigh(n)
        "since_low": set(),  # periods for SinceLow(n)
        "down_days_in_row": set(),  # periods for TrueInRow(C < C[1], n)
        "up_days_in_row": set(),  # periods for TrueInRow(C > C[1], n)
        "bbpct": set(),  # tuples of (period, mult) for BBPct
        "bbwidth": set(),  # tuples of (period, mult) for BBWidth
        "bbtrend": set(),  # tuples of (len1, len2, mult) for BBTrend
        "truerange": False,  # TrueRange/TR indicator
        "vwma": set(),  # periods for VWMA(C, n)
        "slope": set(),  # periods for Slope(C, n)
        "slope_base": {},  # e.g., {'C': {10}} for Slope(C, 10)
        "correl_base": {},  # e.g., {('C', 'V'): {20}} for Correl(C, V, 20)
        "beta_base": {},  # e.g., {('C', 'O'): {20}} for Beta(C, O, 20)
        "spearman_base": {},  # e.g., {('C', 'V'): {20}} for Spearman(C, V, 20)
        "rsquared_base": {},  # e.g., {'C': {20}} for RSquared(C, 20)
        "median_base": {},  # e.g., {'C': {20}} for Median(C, 20)
        "macd": set(),  # tuples of (len1, len2) for MACD(len1, len2)
        "macds": set(),  # tuples of (len1, len2, len3) for MACDS
        "macdh": set(),  # tuples of (len1, len2, len3) for MACDH
        "linreg_base": {},  # e.g., {'C': {20}} for LinReg(C, 20)
        "obv": set(),  # periods for OBV(n)
        "stoc": set(),  # tuples of (len, avg) for STOC(len, avg)
        "wma": set(),  # periods for WMA(C, n)
        "dema": set(),  # periods for DEMA(C, n)
        "tema": set(),  # periods for TEMA(C, n)
        "hma": set(),
        "kama": set(),
        "aema": set(),
        "zlema": set(),
        "mfi": set(),
        "willr": set(),
        "cmo": set(),
        "tsi": set(),
        "trix": set(),
        "ppo": set(),
        "uo": set(),
        "natr": set(),
        "cmf": set(),
        "hvol": set(),
        "chaikinvol": set(),
        "ker": set(),
        "eom": set(),
        "vo": set(),
        "chaikinosc": set(),
        "crsi": set(),
        "stochrsi": set(),
        "supertrend": set(),
        "sar": set(),
        "kc": set(),
        "dctop": set(),
        "dcbot": set(),
        "dcmid": set(),
        "adl": False,
        "pvt": False,
        "athc": False,
        "ta_names": set(),
    }

    # Simple extraction of numbers after names (supports name_20 or name(20))
    for e in exprs:
        if not e:
            continue
        # MA(V*C, n) -> ma_dollar_n
        for m in _MA_DOLLAR_RX.finditer(e):
            try:
                req["ma_dollar"].add(int(m.group(1)))
            except Exception:
                pass
        for fam, rx in INDICATOR_PATTERNS.items():
            vals = _ints_from_matches(rx, e)
            if not vals:
                continue
            if fam in ("bbmid", "bbtop", "bbbot"):
                for p in vals:
                    req["bb"].add((p, 2.0))  # assume k=2.0 as common default
            else:
                req[fam] |= vals
        # crude hints for volume metrics
        if re.search(r"ma_volume[_\(]?(\d+)?", e, re.IGNORECASE):
            vals = _ints_from_matches(re.compile(r"ma_volume[_\(]?(\d+)?", re.IGNORECASE), e)
            req["ma_volume"] |= vals or {20}
        for m in re.finditer(r"\bVolRank\s*\(\s*(?:V\s*,\s*)?(\d+)\s*\)", e, flags=re.IGNORECASE):
            req["vol_rank"].add(int(m.group(1)))
        for m in re.finditer(r"\bvol_rank_(\d+)\b", e, flags=re.IGNORECASE):
            req["vol_rank"].add(int(m.group(1)))
        try:
            ast = parse_expression(e)
        except Exception:
            ast = None
        if ast is not None:
            for node in walk(ast):
                if isinstance(node, FuncCall):
                    ta_name = ta_ast_to_matrix_name(str(node.name), list(node.args))
                    if ta_name is not None:
                        req["ta_names"].add(ta_name)
                    indicator_name = ast_to_indicator_name(str(node.name), list(node.args))
                    if indicator_name is not None:
                        indicator_request = indicator_name_to_request(indicator_name)
                        if indicator_request is not None:
                            _merge_request(req, indicator_request)
                    continue
                if isinstance(node, Variable):
                    alias = node.name.lower()
                    if alias == "rsi":
                        req["rsi"].add(14)
                        continue
                    if alias == "volume_ratio":
                        req["ma_volume"].add(20)
                        continue
                    match = re.fullmatch(r"(low|high|volrank)_(\d+)", alias)
                    if match:
                        family = {"low": "lowest", "high": "highest", "volrank": "vol_rank"}[match.group(1)]
                        req[family].add(int(match.group(2)))
                        continue
                    match = re.fullmatch(r"bb_(middle|upper|lower)_(\d+)", alias)
                    if match:
                        req["bb"].add((int(match.group(2)), 2.0))
                        continue
                    indicator_name = _canonical_indicator_variable_name(node.name)
                    indicator_request = indicator_name_to_request(indicator_name)
                    if indicator_request is not None:
                        _merge_request(req, indicator_request)
        # Lowest/Highest function forms with explicit base
        for m in re.finditer(r"LOWEST\s*\(\s*(O|H|L|C|V)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            base = m.group(1).upper(); n = int(m.group(2))
            s = req["lowest_base"].get(base, set()); s.add(n); req["lowest_base"][base] = s
        for m in re.finditer(r"HIGHEST\s*\(\s*(O|H|L|C|V)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            base = m.group(1).upper(); n = int(m.group(2))
            s = req["highest_base"].get(base, set()); s.add(n); req["highest_base"][base] = s
        # Sum function forms: Sum(expr, n) - detect Sum with OHLCV base or simple expressions
        for m in re.finditer(r"\bSum\s*\(\s*([^,]+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            inner_expr = m.group(1).strip(); n = int(m.group(2))
            # If inner is a simple OHLCV base, add to sum_base
            if inner_expr.upper() in ('O', 'H', 'L', 'C', 'V'):
                base = inner_expr.upper()
                s = req["sum_base"].get(base, set()); s.add(n); req["sum_base"][base] = s
            else:
                # Complex expressions like Abs(C - C[1]) need runtime evaluation
                # For now, we just track the period for potential precomputation
                req["sum"].add(n)
        # PercentRank function forms: PercentRank(expr, n)
        for m in re.finditer(r"\bPercentRank\s*\(\s*([^,]+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            inner_expr = m.group(1).strip(); n = int(m.group(2))
            if inner_expr.upper() in ('O', 'H', 'L', 'C', 'V'):
                base = inner_expr.upper()
                s = req["percentrank_base"].get(base, set()); s.add(n); req["percentrank_base"][base] = s
            else:
                req["percentrank"].add(n)
        # SumSQ(expr, n) - rolling sum of squares
        for m in re.finditer(r"\bSumSQ\s*\(\s*([^,]+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            inner_expr = m.group(1).strip(); n = int(m.group(2))
            if inner_expr.upper() in ('O', 'H', 'L', 'C', 'V'):
                base = inner_expr.upper()
                s = req["sumsq_base"].get(base, set()); s.add(n); req["sumsq_base"][base] = s
        # StdDev function forms: StdDev(expr, n)
        for m in re.finditer(r"\bStdDev\s*\(\s*([^,]+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            inner_expr = m.group(1).strip(); n = int(m.group(2))
            if inner_expr.upper() in ('O', 'H', 'L', 'C', 'V'):
                base = inner_expr.upper()
                s = req["stddev_base"].get(base, set()); s.add(n); req["stddev_base"][base] = s
            else:
                req["stddev"].add(n)
        # Variance(expr, n)
        for m in re.finditer(r"\bVariance\s*\(\s*([^,]+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            inner_expr = m.group(1).strip(); n = int(m.group(2))
            if inner_expr.upper() in ('O', 'H', 'L', 'C', 'V'):
                base = inner_expr.upper()
                s = req["variance_base"].get(base, set()); s.add(n); req["variance_base"][base] = s
        # ESD(expr, n)
        for m in re.finditer(r"\bESD\s*\(\s*([^,]+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            inner_expr = m.group(1).strip(); n = int(m.group(2))
            if inner_expr.upper() in ('O', 'H', 'L', 'C', 'V'):
                base = inner_expr.upper()
                s = req["esd_base"].get(base, set()); s.add(n); req["esd_base"][base] = s
        # StdErr(expr, n)
        for m in re.finditer(r"\bStdErr\s*\(\s*([^,]+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            inner_expr = m.group(1).strip(); n = int(m.group(2))
            if inner_expr.upper() in ('O', 'H', 'L', 'C', 'V'):
                base = inner_expr.upper()
                s = req["stderr_base"].get(base, set()); s.add(n); req["stderr_base"][base] = s
        # StdErr(expr, expr2, n)
        for m in re.finditer(r"\bStdErr\s*\(\s*(O|H|L|C|V)\s*,\s*(O|H|L|C|V)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            key = (m.group(1).upper(), m.group(2).upper()); n = int(m.group(3))
            s = req["stderr_pair_base"].get(key, set()); s.add(n); req["stderr_pair_base"][key] = s
        # Kurtosis(expr, n) - rolling kurtosis
        for m in re.finditer(r"\bKurtosis\s*\(\s*([^,]+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            inner_expr = m.group(1).strip(); n = int(m.group(2))
            if inner_expr.upper() in ('O', 'H', 'L', 'C', 'V'):
                base = inner_expr.upper()
                s = req["kurtosis_base"].get(base, set()); s.add(n); req["kurtosis_base"][base] = s
        # Skewness(expr, n) - rolling skewness
        for m in re.finditer(r"\bSkewness\s*\(\s*([^,]+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            inner_expr = m.group(1).strip(); n = int(m.group(2))
            if inner_expr.upper() in ('O', 'H', 'L', 'C', 'V'):
                base = inner_expr.upper()
                s = req["skewness_base"].get(base, set()); s.add(n); req["skewness_base"][base] = s
        # CountTrue common patterns: CountTrue(C < C[1], n) and CountTrue(C > C[1], n)
        for m in re.finditer(r"\bCountTrue\s*\(\s*C\s*<\s*C\s*\[\s*1\s*\]\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            req["down_days"].add(int(m.group(1)))
        for m in re.finditer(r"\bCountTrue\s*\(\s*C\s*>\s*C\s*\[\s*1\s*\]\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            req["up_days"].add(int(m.group(1)))
        # SinceHigh(n) and SinceLow(n) patterns
        for m in re.finditer(r"\bSinceHigh\s*\(\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            req["since_high"].add(int(m.group(1)))
        for m in re.finditer(r"\bSinceLow\s*\(\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            req["since_low"].add(int(m.group(1)))
        # TrueInRow common patterns: TrueInRow(C < C[1], n) and TrueInRow(C > C[1], n)
        for m in re.finditer(r"\bTrueInRow\s*\(\s*C\s*<\s*C\s*\[\s*1\s*\]\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            req["down_days_in_row"].add(int(m.group(1)))
        for m in re.finditer(r"\bTrueInRow\s*\(\s*C\s*>\s*C\s*\[\s*1\s*\]\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            req["up_days_in_row"].add(int(m.group(1)))
        # BBPct(period, mult) and BBWidth(period, mult)
        for m in re.finditer(r"\bBBPct\s*\(\s*(\d+)\s*,\s*([0-9.]+)\s*\)", e, flags=re.IGNORECASE):
            req["bbpct"].add((int(m.group(1)), float(m.group(2))))
        for m in re.finditer(r"\bBBWidth\s*\(\s*(\d+)\s*,\s*([0-9.]+)\s*\)", e, flags=re.IGNORECASE):
            req["bbwidth"].add((int(m.group(1)), float(m.group(2))))
        for m in re.finditer(r"\bBBTrend\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*([0-9.]+)\s*\)", e, flags=re.IGNORECASE):
            req["bbtrend"].add((int(m.group(1)), int(m.group(2)), float(m.group(3))))
        # TrueRange / TR
        if re.search(r"\b(TrueRange|TR)\b", e, flags=re.IGNORECASE):
            req["truerange"] = True
        # VWMA(C, n) or VWMA(n) - volume-weighted moving average
        for m in re.finditer(r"\bVWMA\s*\(\s*(?:C\s*,\s*)?(\d+)\s*\)", e, flags=re.IGNORECASE):
            req["vwma"].add(int(m.group(1)))
        # Slope(expr, n) - linear regression slope
        for m in re.finditer(r"\bSlope\s*\(\s*([^,]+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            inner_expr = m.group(1).strip(); n = int(m.group(2))
            if inner_expr.upper() in ('O', 'H', 'L', 'C', 'V'):
                base = inner_expr.upper()
                s = req["slope_base"].get(base, set()); s.add(n); req["slope_base"][base] = s
            else:
                req["slope"].add(n)
        # Correl(expr1, expr2, n) - Pearson correlation
        for m in re.finditer(r"\bCorrel\s*\(\s*([^,]+)\s*,\s*([^,]+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            e1 = m.group(1).strip().upper(); e2 = m.group(2).strip().upper(); n = int(m.group(3))
            if e1 in ('O', 'H', 'L', 'C', 'V') and e2 in ('O', 'H', 'L', 'C', 'V'):
                key = (e1, e2)
                s = req["correl_base"].get(key, set()); s.add(n); req["correl_base"][key] = s
        # Beta(expr1, expr2, n) - regression slope of expr1 against expr2
        for m in re.finditer(r"\bBeta\s*\(\s*([^,]+)\s*,\s*([^,]+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            e1 = m.group(1).strip().upper(); e2 = m.group(2).strip().upper(); n = int(m.group(3))
            if e1 in ('O', 'H', 'L', 'C', 'V') and e2 in ('O', 'H', 'L', 'C', 'V'):
                key = (e1, e2)
                s = req["beta_base"].get(key, set()); s.add(n); req["beta_base"][key] = s
        # Spearman(expr1, expr2, n) - rank correlation of two series
        for m in re.finditer(r"\bSpearman\s*\(\s*([^,]+)\s*,\s*([^,]+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            e1 = m.group(1).strip().upper(); e2 = m.group(2).strip().upper(); n = int(m.group(3))
            if e1 in ('O', 'H', 'L', 'C', 'V') and e2 in ('O', 'H', 'L', 'C', 'V'):
                key = (e1, e2)
                s = req["spearman_base"].get(key, set()); s.add(n); req["spearman_base"][key] = s
        # RSquared(expr, n) - coefficient of determination against time
        for m in re.finditer(r"\bRSquared\s*\(\s*([^,]+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            inner_expr = m.group(1).strip().upper(); n = int(m.group(2))
            if inner_expr in ('O', 'H', 'L', 'C', 'V'):
                s = req["rsquared_base"].get(inner_expr, set()); s.add(n); req["rsquared_base"][inner_expr] = s
        # Median(expr, n) - rolling median
        for m in re.finditer(r"\bMedian\s*\(\s*([^,]+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            inner_expr = m.group(1).strip().upper(); n = int(m.group(2))
            if inner_expr in ('O', 'H', 'L', 'C', 'V'):
                s = req["median_base"].get(inner_expr, set()); s.add(n); req["median_base"][inner_expr] = s
        # MACD(len1, len2) - Moving Average Convergence Divergence
        for m in re.finditer(r"\bMACD\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            l1, l2 = int(m.group(1)), int(m.group(2))
            req["macd"].add((l1, l2))
        # MACDS(len1, len2, len3) - MACD Signal Line
        for m in re.finditer(r"\bMACDS\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            l1, l2, l3 = int(m.group(1)), int(m.group(2)), int(m.group(3))
            req["macds"].add((l1, l2, l3))
        # MACDH(len1, len2, len3) - MACD Histogram
        for m in re.finditer(r"\bMACDH\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            l1, l2, l3 = int(m.group(1)), int(m.group(2)), int(m.group(3))
            req["macdh"].add((l1, l2, l3))
        # LinReg(expr, n) - linear regression endpoint
        for m in re.finditer(r"\bLinReg\s*\(\s*([^,]+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            inner_expr = m.group(1).strip().upper(); n = int(m.group(2))
            if inner_expr in ('O', 'H', 'L', 'C', 'V'):
                s = req["linreg_base"].get(inner_expr, set()); s.add(n); req["linreg_base"][inner_expr] = s
        # OBV(n) - On Balance Volume
        for m in re.finditer(r"\bOBV\s*\(\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            req["obv"].add(int(m.group(1)))
        # STOC(len, avg) - Stochastic Oscillator
        for m in re.finditer(r"\bSTOC\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            req["stoc"].add((int(m.group(1)), int(m.group(2))))
        # WMA(C, n) or WMA(n) - Weighted Moving Average
        for m in re.finditer(r"\bWMA\s*\(\s*(?:C\s*,\s*)?(\d+)\s*\)", e, flags=re.IGNORECASE):
            req["wma"].add(int(m.group(1)))
        # DEMA(C, n) or DEMA(n) - Double Exponential MA
        for m in re.finditer(r"\bDEMA\s*\(\s*(?:C\s*,\s*)?(\d+)\s*\)", e, flags=re.IGNORECASE):
            req["dema"].add(int(m.group(1)))
        # TEMA(C, n) or TEMA(n) - Triple Exponential MA
        for m in re.finditer(r"\bTEMA\s*\(\s*(?:C\s*,\s*)?(\d+)\s*\)", e, flags=re.IGNORECASE):
            req["tema"].add(int(m.group(1)))
        # Advanced moving averages and volatility helpers
        for fam in ("HMA", "KAMA", "AEMA", "ZLEMA", "HVOL", "ChaikinVol"):
            for m in re.finditer(rf"\b{fam}\s*\(\s*(?:C\s*,\s*)?(\d+)\s*\)", e, flags=re.IGNORECASE):
                req[fam.lower()].add(int(m.group(1)))
        for fam in ("MFI", "NATR", "CMF", "EOM"):
            for m in re.finditer(rf"\b{fam}\s*\(\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
                req[fam.lower()].add(int(m.group(1)))
        for fam in ("WILLR", "CMO"):
            for m in re.finditer(rf"\b{fam}(?:_(\d+)|(\d+)|\s*\(\s*(\d+)\s*\))", e, flags=re.IGNORECASE):
                period = m.group(1) or m.group(2) or m.group(3)
                if period is not None:
                    req[fam.lower()].add(int(period))
        for m in re.finditer(r"\bTSI(?:_(\d+)_(\d+)(?:_(\d+))?|\s*\(\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*(\d+))?\s*\))", e, flags=re.IGNORECASE):
            if m.group(1) is not None:
                slow = int(m.group(1)); fast = int(m.group(2)); signal = int(m.group(3)) if m.group(3) is not None else None
            else:
                slow = int(m.group(4)); fast = int(m.group(5)); signal = int(m.group(6)) if m.group(6) is not None else None
            req["tsi"].add((slow, fast, signal) if signal is not None else (slow, fast))
        for m in re.finditer(r"\bTRIX(?:_(\d+)(?:_(\d+))?|\s*\(\s*(\d+)(?:\s*,\s*(\d+))?\s*\))", e, flags=re.IGNORECASE):
            if m.group(1) is not None:
                length = int(m.group(1)); signal = int(m.group(2)) if m.group(2) is not None else None
            else:
                length = int(m.group(3)); signal = int(m.group(4)) if m.group(4) is not None else None
            req["trix"].add((length, signal) if signal is not None else (length,))
        for m in re.finditer(r"\bPPO(?:_(\d+)_(\d+)(?:_(\d+))?|\s*\(\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*(\d+))?\s*\))", e, flags=re.IGNORECASE):
            if m.group(1) is not None:
                fast = int(m.group(1)); slow = int(m.group(2)); signal = int(m.group(3)) if m.group(3) is not None else None
            else:
                fast = int(m.group(4)); slow = int(m.group(5)); signal = int(m.group(6)) if m.group(6) is not None else None
            req["ppo"].add((fast, slow, signal) if signal is not None else (fast, slow))
        for m in re.finditer(r"\bVO(?:_(\d+)_(\d+)|\s*\(\s*(\d+)\s*,\s*(\d+)\s*\))", e, flags=re.IGNORECASE):
            if m.group(1) is not None:
                fast = int(m.group(1)); slow = int(m.group(2))
            else:
                fast = int(m.group(3)); slow = int(m.group(4))
            req["vo"].add((fast, slow))
        for m in re.finditer(r"\bChaikinOsc(?:_(\d+)_(\d+)|\s*\(\s*(\d+)\s*,\s*(\d+)\s*\))", e, flags=re.IGNORECASE):
            if m.group(1) is not None:
                fast = int(m.group(1)); slow = int(m.group(2))
            else:
                fast = int(m.group(3)); slow = int(m.group(4))
            req["chaikinosc"].add((fast, slow))
        for m in re.finditer(r"\bUO(?:_(\d+)_(\d+)_(\d+)|\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\))", e, flags=re.IGNORECASE):
            if m.group(1) is not None:
                fast = int(m.group(1)); medium = int(m.group(2)); slow = int(m.group(3))
            else:
                fast = int(m.group(4)); medium = int(m.group(5)); slow = int(m.group(6))
            req["uo"].add((fast, medium, slow))
        if re.search(r"\bADL\s*\(\s*\)", e, flags=re.IGNORECASE):
            req["adl"] = True
        if re.search(r"\bPVT\s*\(\s*\)", e, flags=re.IGNORECASE):
            req["pvt"] = True
        if re.search(r"\bATHC\s*\(\s*\)", e, flags=re.IGNORECASE):
            req["athc"] = True
        for fam in ("DCTOP", "DCBOT", "DCMID"):
            for m in re.finditer(rf"\b{fam}\s*\(\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
                req[fam.lower()].add(int(m.group(1)))
        for m in re.finditer(r"\b(?:KCTOP|KCBOT|KCMID)\s*\(\s*(\d+)\s*,\s*([0-9.]+)\s*\)", e, flags=re.IGNORECASE):
            req["kc"].add((int(m.group(1)), float(m.group(2))))
        for m in re.finditer(r"\bSuperTrend\s*\(\s*(\d+)\s*,\s*([0-9.]+)\s*\)", e, flags=re.IGNORECASE):
            req["supertrend"].add((int(m.group(1)), float(m.group(2))))
        for m in re.finditer(r"\bSAR\s*\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\)", e, flags=re.IGNORECASE):
            req["sar"].add((float(m.group(1)), float(m.group(2))))
        for m in re.finditer(r"\bCRSI\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", e, flags=re.IGNORECASE):
            req["crsi"].add((int(m.group(1)), int(m.group(2)), int(m.group(3))))
        for m in re.finditer(r"\bSTOCHRSI\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*(\d+))?\s*\)", e, flags=re.IGNORECASE):
            d = int(m.group(4)) if m.group(4) is not None else int(m.group(3))
            req["stochrsi"].add((int(m.group(1)), int(m.group(2)), int(m.group(3)), d))

    # Also capture Bollinger function forms with (period,k)
    for e in exprs:
        if not e:
            continue
        for m in re.finditer(r"BB(?:TOP|MID|BOT)\s*\(\s*(\d+)\s*,\s*([0-9.]+)\s*\)", e, flags=re.IGNORECASE):
            try:
                p = int(m.group(1)); k = float(m.group(2))
                req["bb"].add((p, k))
            except Exception:
                pass

    return req
