"""Photon engine analysis pass (parse/validate/hoist/extract).

Invariants / gotchas:
- Offsets use **positive** integers for lookback: ``C[1]`` means 1 bar ago.
  Any negative literal offset (e.g. ``C[-1]``) implies lookahead and is rejected.
- Cross-sectional ops are written as ``#rank(...)``, ``#avg(...)``, etc. The leading
  ``#`` is **not** a comment marker in PhotonTest expressions; avoid treating
  continuation lines starting with ``#rank`` as comments.
- Hoisting is intentionally string-level: it replaces each ``#func(...)`` call
  with a synthetic variable name (``_xsec_<k>``) and returns a synthetic library
  mapping from that name back to the original call string.
"""

from __future__ import annotations

import hashlib
import itertools
import re
from dataclasses import dataclass, is_dataclass, replace
from types import SimpleNamespace
from typing import Any

import numpy as np

from photontest.expr_analysis import collect_indicator_requests as _collect_indicator_requests_v1
from photontest.expr_ast import BinOp, Compare, CrossAgg, Expr, FuncCall, Number, Offset, UnaryOp, Variable, ast_to_string, walk
from photontest.expr_parser import parse_expression
from photontest.normalize import normalize_expression

# Names analysis generates for hoisted cross-sectionals and rolling helpers; each is a series over the current bar.
GENERATED_ALIAS_RE = re.compile(r"^_(xsec|prn|rankn|beta|spearman|correl|stderr)_")
_XSEC_COUNTER = itertools.count()
_PRN_COUNTER = itertools.count()
_RANKN_COUNTER = itertools.count()
_STDERR_COUNTER = itertools.count()


@dataclass(frozen=True)
class AnalysisResult:
    indicator_requests: dict
    use_available_bars: bool
    adx_use_available_bars: bool | None
    adx_realtest_seed: bool
    synthetic_library: dict[str, str]
    strategies_rewritten: list
    percentrankn_requests: list["PercentRankNRequest"]
    rankn_requests: list["RankNRequest"]
    beta_requests: list["BetaRequest"]
    correl_requests: list["CorrelRequest"]
    spearman_requests: list["SpearmanRequest"]
    stderr_requests: list["StdErrRequest"]


@dataclass(frozen=True)
class PercentRankNRequest:
    name: str
    pctl: float
    count: int
    inner_expr: str


@dataclass(frozen=True)
class RankNRequest:
    name: str
    rank: float
    count: int
    inner_expr: str


@dataclass(frozen=True)
class BetaRequest:
    name: str
    left_expr: str
    right_expr: str
    count: int


@dataclass(frozen=True)
class CorrelRequest:
    name: str
    left_expr: str
    right_expr: str
    count: int


@dataclass(frozen=True)
class SpearmanRequest:
    name: str
    left_expr: str
    right_expr: str
    count: int


@dataclass(frozen=True)
class StdErrRequest:
    name: str
    left_expr: str
    right_expr: str
    count: int


def hoist_cross_sectionals(expr: str) -> tuple[str, dict[str, str]]:
    s = str(expr or "")
    out: list[str] = []
    synthetic: dict[str, str] = {}
    i = 0
    while i < len(s):
        if s[i] != "#":
            out.append(s[i])
            i += 1
            continue
        j = i + 1
        while j < len(s) and (s[j].isalnum() or s[j] == "_"):
            j += 1
        if j >= len(s) or s[j] != "(":
            out.append(s[i])
            i += 1
            continue
        depth = 0
        m = j
        while m < len(s):
            if s[m] == "(":
                depth += 1
            elif s[m] == ")":
                depth -= 1
                if depth == 0:
                    break
            m += 1
        if depth != 0:
            raise ValueError(f"unbalanced cross-sectional call in: {expr!r}")
        call = s[i : m + 1]
        var = f"_xsec_{next(_XSEC_COUNTER)}"
        synthetic[var] = call
        out.append(var)
        i = m + 1
    return "".join(out), synthetic


def _rewrite_percentrankn(ast: Expr) -> tuple[Expr, list[PercentRankNRequest]]:
    reqs: list[PercentRankNRequest] = []

    def _mk_name(pctl: float, count: int, inner_expr: str) -> str:
        h = hashlib.md5(f"{pctl}|{count}|{inner_expr}".encode("utf-8")).hexdigest()[:8]
        seq = next(_PRN_COUNTER)
        p = int(pctl) if float(pctl).is_integer() else float(pctl)
        return f"_prn_{p}_{int(count)}_{h}_{seq}"

    def _rw(node: Expr) -> Expr:
        match node:
            case FuncCall(name, args):
                low = str(name).lower()
                if low == "percentrankn" and len(args) == 3:
                    a0, a1, a2 = args
                    if isinstance(a0, Number) and isinstance(a2, Number):
                        pctl = float(a0.value)
                        count = int(a2.value)
                        inner = _rw(a1)
                        inner_s = ast_to_string(inner)
                        var = _mk_name(pctl, count, inner_s)
                        reqs.append(PercentRankNRequest(name=var, pctl=pctl, count=count, inner_expr=inner_s))
                        return Variable(var)
                return FuncCall(str(name), tuple(_rw(a) for a in args))
            case Offset(inner, n):
                return Offset(_rw(inner), _rw(n))
            case BinOp(op, left, right):
                return BinOp(op, _rw(left), _rw(right))
            case Compare(op, left, right):
                return Compare(op, _rw(left), _rw(right))
            case UnaryOp(op, operand):
                return UnaryOp(op, _rw(operand))
            case CrossAgg(func, args):
                return CrossAgg(str(func), tuple(_rw(a) for a in args))
            case _:
                return node

    return _rw(ast), reqs


def _rewrite_rankn(ast: Expr) -> tuple[Expr, list[RankNRequest]]:
    reqs: list[RankNRequest] = []

    def _mk_name(rank: int, count: int, inner_expr: str) -> str:
        h = hashlib.md5(f"{rank}|{count}|{inner_expr}".encode("utf-8")).hexdigest()[:8]
        seq = next(_RANKN_COUNTER)
        return f"_rankn_{int(rank)}_{int(count)}_{h}_{seq}"

    def _rw(node: Expr) -> Expr:
        match node:
            case FuncCall(name, args):
                low = str(name).lower()
                if low == "rankn" and len(args) == 3:
                    a0, a1, a2 = args
                    if isinstance(a0, Number) and isinstance(a2, Number):
                        rank = float(a0.value)
                        count = int(a2.value)
                        inner = _rw(a1)
                        inner_s = ast_to_string(inner)
                        var = _mk_name(rank, count, inner_s)
                        reqs.append(RankNRequest(name=var, rank=rank, count=count, inner_expr=inner_s))
                        return Variable(var)
                return FuncCall(str(name), tuple(_rw(a) for a in args))
            case Offset(inner, n):
                return Offset(_rw(inner), _rw(n))
            case BinOp(op, left, right):
                return BinOp(op, _rw(left), _rw(right))
            case Compare(op, left, right):
                return Compare(op, _rw(left), _rw(right))
            case UnaryOp(op, operand):
                return UnaryOp(op, _rw(operand))
            case CrossAgg(func, args):
                return CrossAgg(str(func), tuple(_rw(a) for a in args))
            case _:
                return node

    return _rw(ast), reqs


def _rewrite_beta(ast: Expr) -> tuple[Expr, list[BetaRequest]]:
    reqs: list[BetaRequest] = []

    def _mk_name(left_expr: str, right_expr: str, count: int) -> str:
        h = hashlib.md5(f"{left_expr}|{right_expr}|{count}".encode("utf-8")).hexdigest()[:8]
        return f"_beta_{int(count)}_{h}"

    def _rw(node: Expr) -> Expr:
        match node:
            case FuncCall(name, args):
                low = str(name).lower()
                if low == "beta" and len(args) == 3:
                    left_arg, right_arg, count_arg = args
                    if isinstance(count_arg, Number):
                        count = int(count_arg.value)
                        left_inner = _rw(left_arg)
                        right_inner = _rw(right_arg)
                        left_s = ast_to_string(left_inner)
                        right_s = ast_to_string(right_inner)
                        var = _mk_name(left_s, right_s, count)
                        reqs.append(BetaRequest(name=var, left_expr=left_s, right_expr=right_s, count=count))
                        return Variable(var)
                return FuncCall(str(name), tuple(_rw(a) for a in args))
            case Offset(inner, n):
                return Offset(_rw(inner), _rw(n))
            case BinOp(op, left, right):
                return BinOp(op, _rw(left), _rw(right))
            case Compare(op, left, right):
                return Compare(op, _rw(left), _rw(right))
            case UnaryOp(op, operand):
                return UnaryOp(op, _rw(operand))
            case CrossAgg(func, args):
                return CrossAgg(str(func), tuple(_rw(a) for a in args))
            case _:
                return node

    return _rw(ast), reqs


def _rewrite_spearman(ast: Expr) -> tuple[Expr, list[SpearmanRequest]]:
    reqs: list[SpearmanRequest] = []

    def _mk_name(left_expr: str, right_expr: str, count: int) -> str:
        h = hashlib.md5(f"{left_expr}|{right_expr}|{count}".encode("utf-8")).hexdigest()[:8]
        return f"_spearman_{int(count)}_{h}"

    def _rw(node: Expr) -> Expr:
        match node:
            case FuncCall(name, args):
                low = str(name).lower()
                if low == "spearman" and len(args) == 3:
                    left_arg, right_arg, count_arg = args
                    if isinstance(count_arg, Number):
                        count = int(count_arg.value)
                        left_inner = _rw(left_arg)
                        right_inner = _rw(right_arg)
                        left_s = ast_to_string(left_inner)
                        right_s = ast_to_string(right_inner)
                        var = _mk_name(left_s, right_s, count)
                        reqs.append(SpearmanRequest(name=var, left_expr=left_s, right_expr=right_s, count=count))
                        return Variable(var)
                return FuncCall(str(name), tuple(_rw(a) for a in args))
            case Offset(inner, n):
                return Offset(_rw(inner), _rw(n))
            case BinOp(op, left, right):
                return BinOp(op, _rw(left), _rw(right))
            case Compare(op, left, right):
                return Compare(op, _rw(left), _rw(right))
            case UnaryOp(op, operand):
                return UnaryOp(op, _rw(operand))
            case CrossAgg(func, args):
                return CrossAgg(str(func), tuple(_rw(a) for a in args))
            case _:
                return node

    return _rw(ast), reqs


def _rewrite_correl(ast: Expr) -> tuple[Expr, list[CorrelRequest]]:
    reqs: list[CorrelRequest] = []

    def _rw(node: Expr) -> Expr:
        match node:
            case FuncCall(name, args) if str(name).lower() == "correl" and len(args) == 3:
                left_arg, right_arg, count_arg = args
                if isinstance(count_arg, Number):
                    # Preserve the established simple indicator name/path.
                    if (
                        isinstance(left_arg, Variable)
                        and isinstance(right_arg, Variable)
                        and left_arg.name.upper() in {"O", "H", "L", "C", "V"}
                        and right_arg.name.upper() in {"O", "H", "L", "C", "V"}
                    ):
                        return FuncCall(str(name), tuple(_rw(arg) for arg in args))
                    count = int(count_arg.value)
                    left = _rw(left_arg)
                    right = _rw(right_arg)
                    left_s = ast_to_string(left)
                    right_s = ast_to_string(right)
                    digest = hashlib.md5(
                        f"{left_s}|{right_s}|{count}".encode("utf-8")
                    ).hexdigest()[:8]
                    var = f"_correl_{count}_{digest}"
                    reqs.append(CorrelRequest(var, left_s, right_s, count))
                    return Variable(var)
                return FuncCall(str(name), tuple(_rw(arg) for arg in args))
            case FuncCall(name, args):
                return FuncCall(str(name), tuple(_rw(arg) for arg in args))
            case Offset(inner, n):
                return Offset(_rw(inner), _rw(n))
            case BinOp(op, left, right):
                return BinOp(op, _rw(left), _rw(right))
            case Compare(op, left, right):
                return Compare(op, _rw(left), _rw(right))
            case UnaryOp(op, operand):
                return UnaryOp(op, _rw(operand))
            case CrossAgg(func, args):
                return CrossAgg(str(func), tuple(_rw(arg) for arg in args))
            case _:
                return node

    return _rw(ast), reqs


def _rewrite_stderr(ast: Expr) -> tuple[Expr, list[StdErrRequest]]:
    reqs: list[StdErrRequest] = []

    def _mk_name(left_expr: str, right_expr: str, count: int) -> str:
        h = hashlib.md5(f"{left_expr}|{right_expr}|{count}".encode("utf-8")).hexdigest()[:8]
        seq = next(_STDERR_COUNTER)
        return f"_stderr_{int(count)}_{h}_{seq}"

    def _rw(node: Expr) -> Expr:
        match node:
            case FuncCall(name, args):
                low = str(name).lower()
                if low == "stderr" and len(args) == 3:
                    left_arg, right_arg, count_arg = args
                    if isinstance(count_arg, Number):
                        count = int(count_arg.value)
                        left_inner = _rw(left_arg)
                        right_inner = _rw(right_arg)
                        left_s = ast_to_string(left_inner)
                        right_s = ast_to_string(right_inner)
                        var = _mk_name(left_s, right_s, count)
                        reqs.append(StdErrRequest(name=var, left_expr=left_s, right_expr=right_s, count=count))
                        return Variable(var)
                return FuncCall(str(name), tuple(_rw(a) for a in args))
            case Offset(inner, n):
                return Offset(_rw(inner), _rw(n))
            case BinOp(op, left, right):
                return BinOp(op, _rw(left), _rw(right))
            case Compare(op, left, right):
                return Compare(op, _rw(left), _rw(right))
            case UnaryOp(op, operand):
                return UnaryOp(op, _rw(operand))
            case CrossAgg(func, args):
                return CrossAgg(str(func), tuple(_rw(a) for a in args))
            case _:
                return node

    return _rw(ast), reqs


@dataclass(frozen=True)
class RollingHelperRequests:
    """Named matrices that stand in for PercentRankN/RankN/rolling-pair calls."""

    percentrankn_requests: list[PercentRankNRequest]
    rankn_requests: list[RankNRequest]
    beta_requests: list[BetaRequest]
    correl_requests: list[CorrelRequest]
    spearman_requests: list[SpearmanRequest]
    stderr_requests: list[StdErrRequest]


_ROLLING_HELPER_FIELDS = (
    "percentrankn_requests",
    "rankn_requests",
    "beta_requests",
    "correl_requests",
    "spearman_requests",
    "stderr_requests",
)


def rewrite_rolling_helpers(ast: Expr) -> tuple[Expr, RollingHelperRequests]:
    """Replace PercentRankN/RankN and expression-pair Beta/Correl/Spearman/StdErr calls."""
    ast, percentrankn = _rewrite_percentrankn(ast)
    ast, rankn = _rewrite_rankn(ast)
    ast, beta = _rewrite_beta(ast)
    ast, correl = _rewrite_correl(ast)
    ast, spearman = _rewrite_spearman(ast)
    ast, stderr = _rewrite_stderr(ast)
    return ast, RollingHelperRequests(percentrankn, rankn, beta, correl, spearman, stderr)


def materialize_rolling_helpers(
    requests: Any,
    matrices: dict[str, Any],
    evaluate_static: Any,
) -> None:
    """Compute each requested helper matrix into ``matrices`` once.

    ``evaluate_static(expression, label)`` returns the static float64 operand
    matrix on the caller's clock, or raises when the operand is not static.
    """
    from photontest.engine.rt_funcs import (
        beta_2d,
        correl_2d,
        percentrankn_2d,
        rankn_2d,
        spearman_2d,
        stderr_2d,
    )

    for req in requests.percentrankn_requests:
        if req.name not in matrices:
            inner = evaluate_static(req.inner_expr, "PercentRankN inner")
            matrices[req.name] = percentrankn_2d(
                inner, pctl=float(req.pctl), window=int(req.count), physical=matrices.get("C")
            ).astype(np.float32, copy=False)
    for req in requests.rankn_requests:
        if req.name not in matrices:
            inner = evaluate_static(req.inner_expr, "RankN inner")
            matrices[req.name] = rankn_2d(
                inner, rank=float(req.rank), window=int(req.count), physical=matrices.get("C")
            ).astype(np.float32, copy=False)
    for label, calculator, pairs in (
        ("Beta", beta_2d, requests.beta_requests),
        ("Correl", correl_2d, requests.correl_requests),
        ("Spearman", spearman_2d, requests.spearman_requests),
        ("StdErr", stderr_2d, requests.stderr_requests),
    ):
        for req in pairs:
            if req.name in matrices:
                continue
            left = evaluate_static(req.left_expr, f"{label} left")
            right = evaluate_static(req.right_expr, f"{label} right")
            matrices[req.name] = calculator(
                left, right, window=int(req.count)
            ).astype(np.float32, copy=False)


def parse_and_validate(expr: str):
    ast = parse_expression(expr)
    validate_offsets(ast)
    return ast


def _literal_offset_int(node: Any) -> int | None:
    match node:
        case Number(v):
            return int(v)
        case UnaryOp("-", Number(v)):
            return -int(v)
        case UnaryOp("+", inner):
            return _literal_offset_int(inner)
    return None


def validate_offsets(ast) -> None:
    for node in walk(ast):
        if isinstance(node, Offset):
            n = _literal_offset_int(node.n)
            if n is not None and n < 0:
                raise ValueError("Negative offset implies lookahead bias")


def collect_indicator_requests(strategies: list[Any], library_exprs: list[str] | None = None) -> dict:
    req = _collect_indicator_requests_v1(strategies)
    lib = [x for x in (library_exprs or []) if isinstance(x, str) and x.strip()]
    if not lib:
        return req

    req2 = _collect_indicator_requests_v1([SimpleNamespace(entry_setup=" & ".join(lib))])
    for k, v in req2.items():
        if isinstance(v, set):
            req.setdefault(k, set()).update(v)
        elif isinstance(v, dict):
            cur = req.setdefault(k, {})
            for k2, v2 in v.items():
                if isinstance(v2, set):
                    cur.setdefault(k2, set()).update(v2)
                else:
                    cur[k2] = v2
        elif isinstance(v, bool):
            req[k] = bool(req.get(k, False)) or v
        else:
            req[k] = v
    return req


# The strategy fields whose #cross-sectional calls analyze_portfolio hoists into the Library (the Rust lowering
# gives those the Library's rank mode).
CROSS_SECTIONAL_HOIST_FIELDS = (
    "entry_setup",
    "exit_rule",
    "setup_score",
    "entry_limit",
    "entry_stop",
    "exit_limit",
    "exit_stop",
    "limit_extra",
    "setup_skip",
    "quantity_expr",
    "slippage",
)


def analyze_portfolio(strategies: list[Any], options: dict[str, Any] | None = None) -> AnalysisResult:
    opts = options or {}
    # Strategy and Library text is normalized as PhotonTest source. Imported RealTest text is normalized
    # by the importer itself (normalize_imported_rts_expression).
    strat_norm_source = lib_norm_source = "photontest"
    strat_norm_resolve = lib_norm_resolve = False
    syn_lib: dict[str, str] = {}
    rewritten: list[Any] = []
    prn_reqs: list[PercentRankNRequest] = []
    rankn_reqs: list[RankNRequest] = []
    beta_reqs: list[BetaRequest] = []
    correl_reqs: list[CorrelRequest] = []
    spearman_reqs: list[SpearmanRequest] = []
    stderr_reqs: list[StdErrRequest] = []
    # The PercentRankN/RankN/rolling-pair rewrites and #cross-sectional hoisting keep
    # their original fields; indicator collection covers every strategy expression
    # field. Extending the rewrite breaks runs that work today: strategy-clock
    # preparation evaluates these functions itself and cannot see the matrices
    # generated here, and hoisting moves selector aliases into the library.
    rewrite_fields = CROSS_SECTIONAL_HOIST_FIELDS
    for s in strategies:
        updates: dict[str, Any] = {}
        for f in rewrite_fields:
            if not hasattr(s, f):
                continue
            txt = getattr(s, f)
            if not isinstance(txt, str):
                continue
            txt = normalize_expression(txt, source=strat_norm_source, resolve_functions=strat_norm_resolve)
            try:
                ast0 = parse_and_validate(txt)
            except Exception:
                ast0 = None
            if ast0 is not None:
                ast6, found = rewrite_rolling_helpers(ast0)
                prn_reqs.extend(found.percentrankn_requests)
                rankn_reqs.extend(found.rankn_requests)
                beta_reqs.extend(found.beta_requests)
                correl_reqs.extend(found.correl_requests)
                spearman_reqs.extend(found.spearman_requests)
                stderr_reqs.extend(found.stderr_requests)
                if any(getattr(found, name) for name in _ROLLING_HELPER_FIELDS):
                    txt = ast_to_string(ast6)
            r, syn = hoist_cross_sectionals(txt)
            updates[f] = r
            syn_lib.update(syn)
        if is_dataclass(s):
            rewritten.append(replace(s, **updates))
        else:
            import copy
            s_copy = copy.copy(s)
            for k, v in updates.items():
                setattr(s_copy, k, v)
            rewritten.append(s_copy)

    lib_dict = opts.get("library") or {}
    lib_exprs_raw: list[str] = [v for v in lib_dict.values() if isinstance(v, str)]
    lib_exprs_raw.extend(syn_lib.values())
    lib_exprs_raw.extend([r.inner_expr for r in prn_reqs])
    lib_exprs_raw.extend([r.inner_expr for r in rankn_reqs])
    lib_exprs_raw.extend([r.left_expr for r in beta_reqs])
    lib_exprs_raw.extend([r.right_expr for r in beta_reqs])
    lib_exprs_raw.extend([r.left_expr for r in correl_reqs])
    lib_exprs_raw.extend([r.right_expr for r in correl_reqs])
    lib_exprs_raw.extend([r.left_expr for r in spearman_reqs])
    lib_exprs_raw.extend([r.right_expr for r in spearman_reqs])
    lib_exprs_raw.extend([r.left_expr for r in stderr_reqs])
    lib_exprs_raw.extend([r.right_expr for r in stderr_reqs])
    lib_exprs = [normalize_expression(v, source=lib_norm_source, resolve_functions=lib_norm_resolve) for v in lib_exprs_raw if isinstance(v, str) and v.strip()]
    requests = collect_indicator_requests(strategies=rewritten, library_exprs=lib_exprs)
    use_available_bars = bool(opts.get("rt_use_available_bars", True))
    adx_use_available_bars = opts.get("rt_adx_use_available_bars")
    if adx_use_available_bars is not None:
        adx_use_available_bars = bool(adx_use_available_bars)
    adx_realtest_seed = str(opts.get("rt_adx_seed_mode", "photon")).lower() == "realtest"
    return AnalysisResult(
        indicator_requests=requests,
        use_available_bars=use_available_bars,
        adx_use_available_bars=adx_use_available_bars,
        adx_realtest_seed=adx_realtest_seed,
        synthetic_library=syn_lib,
        strategies_rewritten=rewritten,
        percentrankn_requests=prn_reqs,
        rankn_requests=rankn_reqs,
        beta_requests=beta_reqs,
        correl_requests=correl_reqs,
        spearman_requests=spearman_reqs,
        stderr_requests=stderr_reqs,
    )
