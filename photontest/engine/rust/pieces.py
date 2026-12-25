"""Formulas the Rust core has no function of its own for, written with those it has: ``BBMid(20, 2)`` is ``MA(C, 20)``.

A value stands on the same bars as the Python engine's: where that one waits for ``n`` bars, ``+ 0 * C[n - 1]`` keeps the first
``n - 1`` bars without a value. Every window counts the symbol's own bars (``rt_ma`` and ``rt_sum``, not ``MA`` and ``Sum``, which
count the days that only other symbols trade). There the Python engine counts such a day in some formulas (BBWidth, Stoc, MFI) and
gives no value for the next n bars in others (WillR, HMA, UO).
"""
from __future__ import annotations

from dataclasses import fields, replace
from functools import lru_cache, reduce
from typing import Any

from photontest import expr_ast as A

_SERIES = "piece_series_{}"  # stands for a series of the formula, a price field or an expression
_TR = "(rt_max(H, C[1]) - rt_min(L, C[1]))"
_MONEY = "((H + L + C) / 3 * V)"
_LAST = "NoNaN((H + L + C)[1], H + L + C)"  # the first bar has none before it: no change


def _ratio(over: str, under: str) -> str:
    """0 / 0, on prices that do not move or bars without volume, is no value."""
    return f"IF({under} == 0, NaN, {over} / {under})"


def _wma(series: str, n: int) -> str:
    """The n latest values, the last one n times: few of them, written out."""
    return "((" + " + ".join(f"{n - k} * {series}[{k}]" for k in range(n)) + f") / {n * (n + 1) // 2})"


def _price_wma(series: str, n: int) -> str:
    """WMA of a price: a straight line through n bars ends at 3 WMA - 2 MA."""
    return f"((LinReg({series}, {n}) + 2 * rt_ma({series}, {n})) / 3 + 0 * {series}[{n - 1}])" if n > 1 else series


def _hma(series: str, n: int) -> str:
    return _wma(f"(2 * {_price_wma(series, n // 2)} - {_price_wma(series, n)})", int(n ** 0.5))


def _again(series: str, n: int, times: int) -> str:
    """The EMA of the EMA, over the symbol's own bars: an EMA keeps its value on a day without a bar, which is no bar here."""
    inner = f"EMA({series}, {n})" if times == 1 else _again(series, n, times - 1)
    return f"EMA(IF(IsNaN({series}), NaN, {inner}), {n})"


def _uo(a: int, b: int, c: int) -> str:
    before = "NoNaN(C[1], C)"  # the first bar: its own range
    low = f"Min(L, {before})"
    part = lambda n: _ratio(f"rt_sum(C - {low}, {n})", f"rt_sum(Max(H, {before}) - {low}, {n})")
    return f"100 * (4 * {part(a)} + 2 * {part(b)} + {part(c)}) / 7 + 0 * C[{max(a, b, c) - 1}]"


def _bands_apart(s: str, n: int, m: int, k: float) -> str:
    """How much further the lower bands of two lengths lie apart than the upper ones, as a part of the first average."""
    band = lambda length, side: f"(rt_ma({s}, {length}) {side} {k} * StdDev({s}, {length}))"
    return _ratio(f"(Abs({band(n, '-')} - {band(m, '-')}) - Abs({band(n, '+')} - {band(m, '+')}))", f"rt_ma({s}, {n})")


def _together(y: str, x: str, n: int) -> str:
    """How two series move together over n bars, their covariance."""
    return f"(rt_ma({y} * {x}, {n}) - rt_ma({y}, {n}) * rt_ma({x}, {n}))"


def _nth_smallest(rank: int, *values: str) -> str:
    """The rank-th smallest of a few values: the least of the largest of every choice of ``rank`` of them."""
    from itertools import combinations

    fold = lambda name, parts: reduce(lambda one, two: f"{name}({one}, {two})", parts)
    return fold("rt_min", [fold("rt_max", chosen) for chosen in combinations(values, rank)])


#: name -> (whether it takes series, prices or expressions, before its numbers; the text for its arguments).
_PIECES: dict[str, tuple[bool, Any]] = {
    "bbmid": (False, lambda n, k=2: f"rt_ma(C, {n})"),
    "bbwidth": (False, lambda n, k: f"IF(rt_ma(C, {n}) == 0, 0, {2 * k} * StdDev(C, {n}) / rt_ma(C, {n}))"),
    "bbpct": (False, lambda n, k: f"IF(StdDev(C, {n}) == 0, 0.5, (C - rt_ma(C, {n})) / ({2 * k} * StdDev(C, {n})) + 0.5)"),
    "bbtrend": (False, lambda n, m, k: _bands_apart("C", n, m, k)),
    "variance": (True, lambda s, n: f"StdDev({s}, {n}) * StdDev({s}, {n})"),
    "sumsq": (True, lambda s, n: f"rt_sum({s} * {s}, {n})"),  # a sum in a script starts at the first bar: _FULL adds the wait
    "stoc": (False, lambda n, m: (
        f"rt_ma(IF(Highest(H, {n}) == Lowest(L, {n}), 50, 100 * (C - Lowest(L, {n})) / (Highest(H, {n}) - Lowest(L, {n}))), {m})")),
    "tr": (False, lambda: _TR),
    "truerange": (False, lambda: _TR),
    "wma": (True, _price_wma),
    "hma": (True, _hma),
    "dema": (True, lambda s, n: f"2 * EMA({s}, {n}) - {_again(s, n, 1)}"),
    "tema": (True, lambda s, n: f"3 * EMA({s}, {n}) - 3 * {_again(s, n, 1)} + {_again(s, n, 2)}"),
    "willr": (False, lambda n: "100 * (" + _ratio(f"(C - Lowest(L, {n}))", f"(Highest(H, {n}) - Lowest(L, {n}))") + f" - 1) + 0 * C[{n - 1}]"),
    "vwma": (True, lambda s, n: _ratio(f"rt_sum({s} * V, {n})", f"rt_sum(V, {n})") + f" + 0 * {s}[{n - 1}]"),
    "cmf": (False, lambda n: _ratio(f"rt_sum(IF(H == L, 0, (2 * C - (H + L)) / (H - L)) * V, {n})", f"rt_sum(V, {n})") + f" + 0 * C[{n - 1}]"),
    "cmo": (False, lambda n: _ratio(f"100 * (C - C[{n}])", f"rt_sum(Abs(C - NoNaN(C[1], C)), {n})")),
    "ppo": (False, lambda a, b, c=9: f"100 * (rt_ma(C, {a}) - rt_ma(C, {b})) / rt_ma(C, {b}) + 0 * C[{max(a, b) - 1}]"),
    "uo": (False, _uo),
    "mfi": (False, lambda n: _ratio(
        f"100 * rt_sum(IF(H + L + C > {_LAST}, {_MONEY}, 0), {n})", f"rt_sum(IF(H + L + C == {_LAST}, 0, {_MONEY}), {n})") + f" + 0 * C[{n - 1}]"),
    "bbtopf": (True, lambda s, n, k: f"rt_ma({s}, {n}) + {k} * StdDev({s}, {n})"),
    "bbbotf": (True, lambda s, n, k: f"rt_ma({s}, {n}) - {k} * StdDev({s}, {n})"),
    "bbpctf": (True, lambda s, n, k: _ratio(f"({s} - rt_ma({s}, {n}))", f"({2 * k} * StdDev({s}, {n}))") + " + 0.5"),
    "bbwidthf": (True, lambda s, n, k: _ratio(f"{200 * k} * StdDev({s}, {n})", f"rt_ma({s}, {n})")),
    "beta": (True, lambda y, x, n: (  # against a price that stands still there is none
        f"IF(StdDev({x}, {n}) == 0, NaN, {_together(y, x, n)} / (StdDev({x}, {n}) * StdDev({x}, {n}))) + 0 * {y}[{n - 1}]")),
    "stderr": (True, lambda y, x, n: None if n < 3 else (
        f"IF(StdDev({x}, {n}) == 0, 0, Sqrt(Max(0, StdDev({y}, {n}) * StdDev({y}, {n})"
        f" - {_together(y, x, n)} * {_together(y, x, n)} / (StdDev({x}, {n}) * StdDev({x}, {n}))) * {n} / {n - 2})) + 0 * {y}[{n - 1}]")),
    "minn": (True, lambda *values: _nth_smallest(values[0], *values[1:])),
    "maxn": (True, lambda *values: _nth_smallest(len(values) - values[0], *values[1:])),
    "rt_slope": (True, lambda s, n: f"Slope({s}, {n})"),  # Slope and LinReg of a script
    "rt_linreg": (True, lambda s, n: f"LinReg({s}, {n})"),
    "kcmid": (False, lambda n, k=2: f"EMA(C, {n}) + 0 * C[{n - 1}]"),
}


#: These wait for n bars exactly where the run's windows do (UseAvailableBars: False).
_FULL = frozenset({"sumsq"})
_NODES = (A.Offset, A.BinOp, A.UnaryOp, A.Compare, A.FuncCall, A.CrossAgg)


@lru_cache(maxsize=512)
def _parsed(text: str) -> A.Expr:
    from photontest.expr_parser import parse_expression

    return parse_expression(text)


def _with_series(node: Any, series: dict[str, A.Expr]) -> Any:
    if isinstance(node, A.Variable):
        return series.get(node.name, node)
    if isinstance(node, tuple):
        return tuple(_with_series(item, series) for item in node)
    if not isinstance(node, _NODES):
        return node
    return replace(node, **{item.name: _with_series(getattr(node, item.name), series) for item in fields(node)})


def in_pieces(name: str, args: tuple[A.Expr, ...], *, early: bool = True) -> A.Expr | None:
    """The formula ``name(args)`` in functions of the core, or None: not one of these, or not with fixed numbers. ``early``: a
    window may start before it has all its bars."""
    if name not in _PIECES:
        return None
    of_series, text = _PIECES[name]
    if of_series and not any(not isinstance(arg, A.Number) for arg in args):
        args = (A.Variable("C"), *args)  # WMA(10) is WMA(C, 10)
    series = {_SERIES.format(k): arg for k, arg in enumerate(args) if not isinstance(arg, A.Number)}
    if series and not of_series:
        return None
    values = [_SERIES.format(k) if not isinstance(arg, A.Number) else int(arg.value) if float(arg.value).is_integer() else arg.value
              for k, arg in enumerate(args)]
    try:
        written = text(*values)
        if written is None:
            return None
        if name in _FULL and not early:
            written += f" + 0 * {values[0]}[{values[-1] - 1}]"
    except TypeError:  # other arguments: the Python engine says what is wrong
        return None
    return _with_series(_parsed(written), series)
