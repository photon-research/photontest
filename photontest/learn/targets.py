# SPDX-License-Identifier: MIT
"""Forward targets (FwdRet, FwdVol, #PercentRank FwdRet, yes/no comparisons), labels and the test-end cut.

Labels are on the shared panel date grid; a row's label is complete ``k`` bars after its signal bar (``k = n + 1``
for the open-to-open ``FwdRet(n)``). The forward names exist only here: no formula evaluator knows them.

Targets, for a signal on panel bar ``t``:

- ``FwdRet(n)``: ``O[t+1+n] / O[t+1] - 1``, buy at the next open and hold ``n`` bars; ``k = n + 1``.
- ``FwdRet(n, Close)``: ``C[t+n] / C[t] - 1``; ``k = n``.
- ``FwdVol(n)``, ``n >= 2``: the standard deviation (ddof 1) of the next ``n`` close-to-close log returns; ``k = n``.
  Note that ``StdDev()`` in formulas is ddof 0. A fit works on ``log(max(label, VOL_FLOOR))`` and forecasts never go
  below ``VOL_FLOOR``.
- ``#PercentRank FwdRet(n)``: ``100 * (rank - 1) / (m - 1)`` with ascending ranks, ties averaged, among the ``m``
  members of that bar that have a ``FwdRet(n)`` label; missing when ``m < 5``. Without ties this equals the script's
  ``#PercentRank``, which breaks ties by symbol name instead.
- Yes/no: ``FwdRet(n)`` or ``FwdRet(n, Close)`` compared with a number or a Parameters name, joined by ``and``,
  ``or`` and ``not``; 1 or 0, and missing when any part is missing; ``k`` is the largest of its parts.
- ``Barrier(up, down, bars)``, yes/no: entry at the next open ``O[t+1]``, profit level ``O[t+1] * (1 + up)``, stop
  ``O[t+1] * (1 - down)``. Bars ``t+1`` to ``t+bars`` are scanned in order: 1 when a bar's High reaches the profit
  level before any bar's Low reaches the stop, 0 when the stop comes first or neither is reached. A bar that
  touches both is decided as the engine's default same-bar rule decides a bracket: the stop when the bar opened at or
  beyond it, else the profit level when it opened at or beyond that, else the bar shape (a close above the open: the
  Low came first; below it: the High; equal or missing: the stop). The levels are those of the bracket order a
  strategy without its own PriceRound trades: rounded to the symbol's tick (SymInfo ``tick_size``, else in an RTS
  run RealTest's default 0.01, 0.0001 below a price of 1), and from the second bar on based on the entry booked at
  the tick; a price reaches a level as in the engine (``driver_fill_math.price_reaches``). ``k = bars`` (complete
  at the close of ``t+bars``, even when a level was reached earlier).
  ``up`` (above 0) and ``down`` (above 0, below 1) are fractions (0.05 is 5%) or Parameters names, ``bars`` a whole
  number from 1. Missing when the entry open, or the High or Low of a bar scanned before the outcome is known, is
  missing. A Barrier is the whole target: it is not joined with ``and``, ``or`` or ``not``.
- ``Barrier(up, down, bars, side = short)``: profit level ``O[t+1] * (1 - up)``, stop ``O[t+1] * (1 + down)``; 1 when
  a bar's Low reaches the profit level before any bar's High reaches the stop, otherwise as the long side. ``up``
  (above 0, below 1) and ``down`` (above 0). ``side = long`` may be written; the canonical text leaves it out.
- A Barrier ``up`` or ``down`` that is not a number or a Parameters name is a formula, read on the signal bar ``t``
  per symbol like a feature (``levels`` of ``labels``). A row whose level is missing, not finite, at most 0, or at or
  above 1 where the side needs it below 1 has no label (``counts["bad_level"]``). The canonical text keeps a formula
  level as written, with whitespace collapsed (``Target.levels``).

- ``TradeWon(name)`` and ``TradeRet(name)``, trade targets: the trades of a primary strategy ``name`` (a Template or
  Strategy of the script), backtested alone before the fits (``learn.prepass.primary_trades``). ``TradeWon`` is 1
  when a trade's net P&L (partial exits summed) is above 0, else 0; ``TradeRet`` its net P&L over its entry notional.
  Each sits on the bar where the trade was decided and completes at its last exit fill (``trade_labels``,
  ``Labels.done``); ``k = 1``. They are whole targets.

A symbol needs a price at every bar it reads. Labels exist only for members of the signal bar, and only on rows that
complete within the panel (``t + k <= D - 1``); later rows are pending. A known delisting (instrument metadata
``delist_date`` on the day of the symbol's last bar, which is not the panel's last row: the engine's rule) values the
rows that would read bars after that bar at its close: ``C[L] / O[t+1] - 1`` (``C[L] / C[t] - 1`` for the close form);
a Barrier scan ends at that bar (neither level reached by then gives 0).
Those rows still complete at ``t + k``, and only a row whose ``t + k`` is after the delisting day gets the value:
until that day is over, a later print that day could still follow (intraday bars), so a row completing on the day
itself has no label. FwdVol gets no delisting value. An ending without such a date, and a halt that resumes, give no
label.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Mapping

import numpy as np

VOL_FLOOR = 1e-4   # FwdVol forecasts never go below this (0.01% per bar); fits use log(max(label, VOL_FLOOR))
RANK_MIN_SYMBOLS = 5

_ALLOWED = ("Allowed targets: FwdRet(n), FwdRet(n, Close), FwdVol(n) with n of at least 2, #PercentRank FwdRet(n), "
            "a yes/no formula that compares FwdRet(n) or FwdRet(n, Close) with a number or a Parameters name, "
            "joined by and, or, not, Barrier(up, down, bars) with side = short for the short side (n and bars are "
            "whole numbers of bars, or Parameters names; up and down may also be formulas read on the signal bar), "
            "or TradeWon(name) and TradeRet(name) with the name of a Template or Strategy")
_OPS = {">": ">", "<": "<", ">=": ">=", "<=": "<=", "==": "=", "!=": "<>"}
_COMPARE = {">": np.greater, "<": np.less, ">=": np.greater_equal, "<=": np.less_equal, "==": np.equal,
            "!=": np.not_equal}


@dataclass(frozen=True)
class Target:
    kind: str          # "fwdret_open", "fwdret_close", "fwdvol", "rank", "binary", "barrier", "trade_won", "trade_ret"
    n: int             # horizon argument (for binary: of the widest part)
    k: int             # bars after the signal bar when the label is complete
    binary: bool
    canonical: str     # the normalized target text printed in the pinned line
    text: str          # the text as authored
    side: str = "long"                               # a Barrier's side: long or short
    levels: tuple[str | None, str | None] | None = None   # a Barrier's formula levels (up, down); None: both numbers
    primary: str | None = None   # a trade target's primary strategy (TradeWon, TradeRet), as written
    variable: bool = False       # labels complete at different rows (trade targets: Labels.done)


@dataclass(frozen=True)
class Labels:
    y: np.ndarray                      # (D, N) float64, NaN where no label
    k: int
    counts: dict[str, int] = field(default_factory=dict)   # e.g. pending, delisting_valued, bad_level
    outcome: np.ndarray | None = None   # (D, N) the realized return of each labelled cell, for the report (see labels)
    done: np.ndarray | None = None      # (D, N) int64 completion row of each label, -1 where none (trade targets only)


class _Refused(ValueError):
    pass


@dataclass(frozen=True)
class _Scope:
    values: Mapping[str, Any]   # Parameters, casefolded names
    source: str                 # the authored text, for names in messages

    def spelled(self, name: str) -> str:
        """``name`` as the author wrote it (the parser lowercases most names)."""
        match = re.search(rf"(?<![\w.]){re.escape(name)}(?![\w.])", self.source, re.I)
        return match.group(0) if match else name


# --- parsing ---------------------------------------------------------------------------------------------------------
# A parsed target is a small tuple tree: ("ret", n, close), ("vol", n), ("rank", ret), ("cmp", op, left, right) with
# one side a ("ret", ...) and the other a float, ("and", a, b), ("or", a, b), ("not", a), ("barrier", up, down,
# bars, side), where up and down are a float or ("formula", text), and ("trade", "won" or "ret", primary name).


def _constant(node: Any, scope: _Scope, what: str) -> float:
    from photontest.expr_ast import Number, UnaryOp, Variable

    if isinstance(node, Number):
        return float(node.value)
    if isinstance(node, UnaryOp) and node.op == "-":
        return -_constant(node.operand, scope, what)
    if isinstance(node, Variable):
        if node.name.casefold() not in scope.values:
            raise _Refused(f"{scope.spelled(node.name)} is not a Parameters name")
        value = scope.values[node.name.casefold()]
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) \
                or not math.isfinite(float(value)):
            raise _Refused(f"Parameter {scope.spelled(node.name)} is not a number")
        return float(value)
    raise _Refused(f"{what} must be a number or a Parameters name")


def _bars(node: Any, scope: _Scope, name: str, least: int) -> int:
    value = _constant(node, scope, f"{name}'s n")
    if not value.is_integer():
        raise _Refused(f"{name}'s n must be a whole number of bars, not {_number(value)}")
    if value < least:
        raise _Refused(f"{name}'s n must be at least {least}, not {_number(value)}")
    return int(value)


def _ret(node: Any, scope: _Scope) -> tuple | None:
    """("ret", n, close) for a FwdRet call, None for anything else."""
    from photontest.expr_ast import FuncCall, Variable

    if not (isinstance(node, FuncCall) and node.name.casefold() == "fwdret"):
        return None
    if len(node.args) not in (1, 2):
        raise _Refused("FwdRet takes n, or n and Close")
    n = _bars(node.args[0], scope, "FwdRet", 1)
    if len(node.args) == 1:
        return ("ret", n, False)
    if not (isinstance(node.args[1], Variable) and node.args[1].name.casefold() in ("c", "close")):
        raise _Refused("FwdRet's second argument can only be Close")
    return ("ret", n, True)


def _is_barrier(node: Any) -> bool:
    from photontest.expr_ast import FuncCall

    return isinstance(node, FuncCall) and node.name.casefold() == "barrier"


def _side(node: Any) -> str:
    """long or short from a ``side = long`` or ``side = short`` argument (the parser reads it as a comparison)."""
    from photontest.expr_ast import Compare, Variable

    if (isinstance(node, Compare) and node.op == "==" and isinstance(node.left, Variable)
            and node.left.name.casefold() == "side" and isinstance(node.right, Variable)
            and node.right.name.casefold() in ("long", "short")):
        return node.right.name.casefold()
    raise _Refused("Barrier's side must be long or short, written side = short")


def _argument_texts(source: str) -> list[str] | None:
    """The arguments of a whole-target ``Barrier(...)`` call as written (whitespace collapsed), or None."""
    from photontest.learn.spec import _collapsed, _scan, _stripped

    head = re.match(r"\s*Barrier\s*\(", source, re.I)
    if head is None:
        return None
    parts, close, problem = _scan(source, head.end(), ")")
    if problem or source[close + 1:].strip():
        return None
    return [_collapsed(source[slice(*_stripped(source, part))]) for part in parts]


def _barrier(node: Any, scope: _Scope) -> tuple:
    args = list(node.args)
    side = _side(args.pop()) if len(args) == 4 else "long"
    if len(args) != 3:
        raise _Refused("Barrier takes up, down and bars, and side = short for the short side, for example "
                       "Barrier(0.05, 0.03, 10)")
    texts: list[str] | None = None
    levels: list[Any] = []
    for index, name in enumerate(("up", "down")):
        try:
            levels.append(_constant(args[index], scope, f"Barrier's {name}"))
        except _Refused:
            # Not a number or a Parameters name: a formula read on the signal bar, kept as written.
            texts = _argument_texts(scope.source) if texts is None else texts
            if texts is None or len(texts) != len(node.args):
                raise _Refused(f"Barrier's {name} is a formula, so write the Barrier(...) call as the whole target")
            levels.append(("formula", texts[index]))
    up, down = levels
    below = {"long": "down", "short": "up"}[side]
    for name, value in (("up", up), ("down", down)):
        if isinstance(value, tuple):
            continue
        example = "0.05 is 5%" if name == "up" else "0.03 is 3%"
        if name == below and not 0 < value < 1:
            raise _Refused(f"Barrier's {name} must be above 0 and below 1 ({example}), not {_number(value)}")
        if name != below and not value > 0:
            raise _Refused(f"Barrier's {name} must be above 0 ({example}), not {_number(value)}")
    bars = _constant(args[2], scope, "Barrier's bars")
    if not bars.is_integer() or bars < 1:
        raise _Refused(f"Barrier's bars must be a whole number of bars from 1, not {_number(bars)}")
    return ("barrier", up, down, int(bars), side)


_TRADE = {"tradewon": "won", "traderet": "ret"}


def _trade(node: Any, scope: _Scope) -> tuple | None:
    """("trade", "won" or "ret", primary) for a TradeWon or TradeRet call, None for anything else."""
    from photontest.expr_ast import FuncCall, Variable

    if not (isinstance(node, FuncCall) and node.name.casefold() in _TRADE):
        return None
    shown = "TradeWon" if _TRADE[node.name.casefold()] == "won" else "TradeRet"
    if len(node.args) != 1 or not isinstance(node.args[0], Variable):
        raise _Refused(f"{shown} takes the name of a Template or Strategy of the script, for example {shown}(Base)")
    return ("trade", _TRADE[node.name.casefold()], scope.spelled(node.args[0].name))


def _yes_no(node: Any, scope: _Scope) -> tuple:
    from photontest.expr_ast import BinOp, Compare, UnaryOp

    if _is_barrier(node) or (isinstance(node, Compare) and (_is_barrier(node.left) or _is_barrier(node.right))):
        raise _Refused("Barrier(...) is a whole target; it cannot be compared or joined with and, or, not")
    if _trade(node, scope) or (isinstance(node, Compare) and (_trade(node.left, scope) or _trade(node.right, scope))):
        raise _Refused("TradeWon(...) and TradeRet(...) are whole targets; they cannot be compared or joined with "
                       "and, or, not")
    if isinstance(node, Compare):
        left, right = _ret(node.left, scope), _ret(node.right, scope)
        if (left is None) == (right is None):
            raise _Refused("a yes/no target compares FwdRet(n) or FwdRet(n, Close) with a number or a Parameters "
                           "name")
        if left is not None:
            return ("cmp", node.op, left, _constant(node.right, scope, "the compared value"))
        return ("cmp", node.op, _constant(node.left, scope, "the compared value"), right)
    if isinstance(node, BinOp) and node.op in ("&", "|"):
        return ("and" if node.op == "&" else "or", _yes_no(node.left, scope), _yes_no(node.right, scope))
    if isinstance(node, UnaryOp) and node.op == "~":
        return ("not", _yes_no(node.operand, scope))
    raise _Refused("a yes/no target joins comparisons of FwdRet(...) with and, or, not")


def _read(tree: Any, scope: _Scope) -> tuple:
    from photontest.expr_ast import BinOp, Compare, CrossAgg, FuncCall, UnaryOp

    ret = _ret(tree, scope)
    if ret is not None:
        return ret
    if _is_barrier(tree):
        return _barrier(tree, scope)
    trade = _trade(tree, scope)
    if trade is not None:
        return trade
    if isinstance(tree, FuncCall) and tree.name.casefold() == "fwdvol":
        if len(tree.args) != 1:
            raise _Refused("FwdVol takes one argument, n")
        return ("vol", _bars(tree.args[0], scope, "FwdVol", 2))
    if isinstance(tree, CrossAgg) and tree.func.casefold() in ("rtpctrank", "percentrank"):
        ret = _ret(tree.args[0], scope) if len(tree.args) == 1 else None
        if ret is None or ret[2]:
            raise _Refused("#PercentRank reads FwdRet(n) only")
        return ("rank", ret)
    if isinstance(tree, (Compare, UnaryOp)) or (isinstance(tree, BinOp) and tree.op in ("&", "|")):
        return _yes_no(tree, scope)
    raise _Refused("not an allowed target")


def _number(value: float) -> str:
    return str(int(value)) if value.is_integer() and abs(value) < 1e15 else repr(value)


def _text(item: Any, parent: str = "") -> str:
    match item:
        case ("ret", n, close):
            return f"FwdRet({n}, Close)" if close else f"FwdRet({n})"
        case ("vol", n):
            return f"FwdVol({n})"
        case ("trade", which, name):
            return f"{'TradeWon' if which == 'won' else 'TradeRet'}({name})"
        case ("rank", ret):
            return f"#PercentRank {_text(ret)}"
        case ("barrier", up, down, bars, side):
            levels = [level[1] if isinstance(level, tuple) else _number(level) for level in (up, down)]
            return f"Barrier({levels[0]}, {levels[1]}, {bars}{', side = short' if side == 'short' else ''})"
        case ("cmp", op, left, right):
            side = [_text(part) if isinstance(part, tuple) else _number(part) for part in (left, right)]
            return f"{side[0]} {_OPS[op]} {side[1]}"
        case ("not", inner):
            return f"not ({_text(inner)})"
        case (op, left, right):
            # Keep a nested and/or in parentheses unless it is a left run of the same word.
            left_text = _text(left, op)
            right_text = _text(right)
            if right[0] in ("and", "or"):
                right_text = f"({right_text})"
            text = f"{left_text} {op} {right_text}"
            return f"({text})" if parent and parent != op else text
    raise TypeError(f"unknown target part {item!r}")


def _rets(item: Any) -> list[tuple]:
    if not isinstance(item, tuple):
        return []
    if item[0] == "ret":
        return [item]
    return [ret for part in item[1:] for ret in _rets(part)]


def _k(part: tuple) -> int:
    """Completion offset of a ("ret", n, close) or ("vol", n) part."""
    return part[1] if part[0] == "vol" or part[2] else part[1] + 1


def _completion(item: tuple) -> int:
    if item[0] == "barrier":
        return item[3]
    if item[0] == "trade":
        return 1   # the earliest exit: a trade decided on bar t fills at t + 1; Labels.done has each one's own row
    return _k(item) if item[0] == "vol" else max(_k(ret) for ret in _rets(item))


def _parse(text: str, context: Mapping[str, Any] | None = None) -> tuple:
    """The tuple tree of a target text (normalized with the script rules, which also read the Python API spelling)."""
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression
    from photontest.rts_import import normalize_imported_rts_expression

    try:
        tree = parse_expression(normalize_imported_rts_expression(text, resolve_functions=True))
    except (ValueError, ExpressionSyntaxError) as exc:
        reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        raise _Refused(f"cannot be read ({reason})") from exc
    return _read(tree, _Scope({str(key).casefold(): value for key, value in (context or {}).items()}, text))


def parse_target(text: str, static_context: Mapping[str, Any] | None = None) -> Target:
    """Closed parse of a Learn target; anything else raises ValueError listing the allowed forms."""
    source = str(text or "").strip()
    try:
        if not source:
            raise _Refused("empty")
        item = _parse(source, static_context)
    except _Refused as exc:
        raise ValueError(f"Learn target {source!r}: {exc}. {_ALLOWED}") from None
    if item[0] == "ret":
        kind = "fwdret_close" if item[2] else "fwdret_open"
    else:
        kind = {"vol": "fwdvol", "rank": "rank", "barrier": "barrier"}.get(item[0], "binary")
    extra: dict[str, Any] = {}
    if kind == "barrier":
        n = item[3]
        formulas = tuple(level[1] if isinstance(level, tuple) else None for level in item[1:3])
        extra = {"side": item[4], "levels": formulas if any(formulas) else None}
    elif item[0] == "trade":
        kind, n = f"trade_{item[1]}", 1
        extra = {"primary": item[2], "variable": True}
    else:
        n = (item if item[0] == "vol" else max(_rets(item), key=lambda ret: (_k(ret), ret[1])))[1]
    return Target(kind=kind, n=n, k=_completion(item), binary=kind in ("binary", "barrier", "trade_won"),
                  canonical=_text(item),
                  text=source, **extra)


# --- the test-end cut ------------------------------------------------------------------------------------------------


def test_end_stop(dates: Any, options: Mapping[str, Any] | None) -> int:
    """Rows ``>= stop`` are after the test end (the photontest.columns rule)."""
    from photontest.bar_context import build_period_selected_mask

    options = options or {}
    selected = np.flatnonzero(build_period_selected_mask(
        dates, analysis_end=options.get("analysis_end"), end_date=options.get("end_date")))
    return int(selected[-1]) + 1 if selected.size else 0


# --- labels ----------------------------------------------------------------------------------------------------------


def _ok(values: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.isfinite(values) & (values > 0)


def _tick(meta: Mapping[str, Any], symbol: str, default_tick: bool) -> float:
    """The tick a Barrier rounds its levels and fills to (``_price_round``), as the engine rounds the trades of a
    strategy without its own PriceRound: the symbol's SymInfo ``tick_size`` from instrument metadata (0: no
    rounding), else NaN (RealTest's default tick) with ``default_tick``, else 0."""
    info = meta.get(str(symbol)) or {}
    value = info.get("tick_size", info.get("TickSize"))
    if value in (None, ""):
        return float("nan") if default_tick else 0.0
    return float(value)


def _endings(O: np.ndarray, C: np.ndarray, dates: Any, symbols: list[str],
             meta: Mapping[str, Any]) -> tuple[list[tuple[int, int, int]], list[tuple[int, int]]]:
    """(known, unknown) endings for symbols whose bars stop before the last row: known as (symbol index, last bar
    row, first row after the delisting day, or the row count), unknown as (symbol index, last bar row)."""
    import pandas as pd

    present = np.isfinite(O) | np.isfinite(C)
    d = present.shape[0]
    known: list[tuple[int, int, int]] = []
    unknown: list[tuple[int, int]] = []
    if d == 0:
        return known, unknown
    days = pd.DatetimeIndex(dates).normalize()
    last = d - 1 - np.argmax(present[::-1], axis=0)
    for j in np.flatnonzero(present.any(axis=0) & (last < d - 1)):
        row = int(last[j])
        # The engine's known-delisting rule (engine/driver.py symbol_data_endings, engine/rust/spec.py
        # _symbol_endings): a delist date on the day of the symbol's last bar.
        info = meta.get(str(symbols[j])) or {}
        delist = info.get("delist_date", info.get("DelistDate"))
        if delist not in (None, "") and pd.Timestamp(delist).date() == pd.Timestamp(dates[row]).date():
            known.append((int(j), row, int(days.searchsorted(days[row], side="right"))))
        else:
            unknown.append((int(j), row))
    return known, unknown


def _fwdret(O: np.ndarray, C: np.ndarray, n: int, close: bool, known: list[tuple[int, int, int]],
            k: int) -> tuple[np.ndarray, np.ndarray]:
    """(labels, delisting-valued mask) of FwdRet(n) or FwdRet(n, Close) in a target whose rows complete ``k`` bars
    after them; rows completing after the panel are NaN."""
    d = C.shape[0]
    base, shift = (C, 0) if close else (O, 1)   # buy at row t + shift, sell at row t + shift + n
    y = np.full(C.shape, np.nan)
    rows = d - shift - n
    if rows > 0:
        entry, exit_ = base[shift:shift + rows], base[shift + n:shift + n + rows]
        with np.errstate(divide="ignore", invalid="ignore"):
            y[:rows] = np.where(_ok(entry) & _ok(exit_), exit_ / entry - 1.0, np.nan)
    valued = np.zeros(C.shape, dtype=bool)
    for j, last, after in known:
        # Rows that would sell after the last bar settle at its close (no bar follows it, so they have no label yet),
        # if the row completes after the delisting day (``t + k >= after``): before that, a print later that day
        # could still come, and the label must not change once complete.
        lo = max(0, last - n + 1 - shift, after - k)
        entry = base[lo + shift:last + shift, j]
        fill = _ok(entry) & bool(_ok(C[last, j]))
        with np.errstate(divide="ignore", invalid="ignore"):
            y[lo:last, j] = np.where(fill, C[last, j] / entry - 1.0, np.nan)
        valued[lo:last, j] = fill
    pending = max(0, d - n - shift)
    y[pending:] = np.nan
    valued[pending:] = False
    return y, valued


def _fwdvol(C: np.ndarray, n: int) -> np.ndarray:
    import bottleneck as bn

    d = C.shape[0]
    y = np.full(C.shape, np.nan)
    if d > n:
        r = np.full(C.shape, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            r[1:] = np.where(_ok(C[1:]) & _ok(C[:-1]), np.log(C[1:] / C[:-1]), np.nan)
        y[:d - n] = bn.move_std(r, window=n, axis=0, ddof=1, min_count=n)[n:]
    return y


def _price_round(x: Any, tick: Any) -> np.ndarray:
    """Trade prices ``x`` rounded as the engine rounds an order level or a fill (rust_core engine.rs ``price_round``,
    ``round_step``): to the nearest multiple of the step, an exact decimal half away from zero, and a price that
    would round to 0 kept. ``tick`` (broadcast to ``x``) is the symbol's tick: NaN for RealTest's default tick (0.01 at
    or above a price of 1, 0.0001 below), 0 for no rounding."""
    from photontest.engine.driver_fill_math import round_price_nearest_step

    x = np.asarray(x, dtype=np.float64)
    tick = np.broadcast_to(np.asarray(tick, dtype=np.float64), x.shape)
    with np.errstate(invalid="ignore"):
        step = np.where(np.isnan(tick), np.where(np.abs(x) >= 1.0, 0.01, 0.0001), tick)
        ok = np.isfinite(x) & np.isfinite(step) & (step > 0) & (x != 0)
        q = np.where(ok, x / np.where(ok, step, 1.0), 0.0)
        out = np.where(ok, np.round(q) * step, x)
        size = np.abs(q)
        # The binary result, except near a half step, where the decimal values decide (as the engine does).
        near = ok & ~((size >= 1e-6) & (size < 1e12) & (np.abs(size % 1.0 - 0.5) > 1e-12 + 1e-14 * size))
    for index in zip(*np.nonzero(near)):
        out[index] = round_price_nearest_step(float(x[index]), float(step[index]))
    return np.where(ok & (out == 0.0), x, out)


def _barrier_labels(O: np.ndarray, H: np.ndarray, L: np.ndarray, C: np.ndarray, up: Any, down: Any, bars: int,
                    known: list[tuple[int, int, int]], tick: np.ndarray,
                    side: str = "long") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(labels, delisting-valued mask, bad-level mask, payoff) of Barrier(up, down, bars, side); rows completing after
    the panel are NaN. ``up`` and ``down`` are numbers or (D, N) arrays read on each signal row; ``tick`` (N,) is each
    symbol's tick (``_price_round``).

    The row is the bracket a strategy without its own PriceRound trades (``FillPrice * (1 + up)`` and
    ``FillPrice * (1 - down)`` for the long side), as the engine runs it (rust_core engine.rs ``intrabar_exits``;
    the Python engine agrees): the entry fills at ``O[t+1]`` and is booked at that price rounded to the tick. Each
    level is ``FillPrice`` times its factor rounded to the tick, where ``FillPrice`` is the unrounded open on the
    entry bar and the booked entry later. A High at or above the upper level reaches it and a Low at or below the
    lower one reaches it, by the engine's own rule (``driver_fill_math.price_reaches``). The short side mirrors this:
    its profit level is below the entry and a Low reaches it, its stop above and a High reaches it. A bar that
    touches both levels is decided by the engine's default same-bar rule (``ambiguity``; the module docstring), so
    label, payoff and a backtest of the bracket agree.

    A level array's row with a level that is not finite, at most 0, or not below 1 where the side needs it below 1
    (long ``down``, short ``up``) gives no label and is True in the bad-level mask.

    For a known delisting the scan ends at the symbol's last bar. A row that reached a level by then keeps its
    label. A row whose bars would pass the last bar without a level is 0 when it completes after the delisting day;
    one completing on that day has no label (a print later that day could still decide it).

    The payoff is the bracket's return before costs (positive when the short gains) on the booked entry: the exit at
    the level reached, or at the deciding bar's open when that bar opened beyond the level (the engine's stop and limit
    gap rule), rounded to the tick; with neither, the close of ``t + bars`` (or of a delisting's last bar), rounded to
    the tick too. It is meaningful only where the label is finite.
    """
    from photontest.engine.driver_fill_math import price_reaches

    d, width = O.shape
    y = np.full(O.shape, np.nan)
    valued = np.zeros(O.shape, dtype=bool)
    bad = np.zeros(O.shape, dtype=bool)
    payoff = np.full(O.shape, np.nan)
    rows = d - bars   # rows 0 .. rows - 1 complete within the panel
    if rows <= 0:
        return y, valued, bad, payoff
    end = np.full(width, d, dtype=np.int64)   # the last bar a scan may read; a known delisting ends it there
    for j, last, _ in known:
        end[j] = last
    entry = O[1:rows + 1]
    fill = _price_round(entry, tick)   # the booked entry price
    below = down if side == "long" else up   # the level that must stay below 1
    for level in (up, down):
        if np.ndim(level):
            with np.errstate(invalid="ignore"):
                bad[:rows] |= ~_ok(level[:rows]) | ((level[:rows] >= 1.0) if level is below else False)
    up, down = (level[:rows] if np.ndim(level) else level for level in (up, down))

    def levels(base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # (upper, lower): the level a High reaches and the one a Low reaches; profit and stop long, the reverse short.
        with np.errstate(invalid="ignore", over="ignore"):
            if side == "long":
                return _price_round(base * (1.0 + up), tick), _price_round(base * (1.0 - down), tick)
            return _price_round(base * (1.0 + down), tick), _price_round(base * (1.0 - up), tick)

    on_entry, held = levels(entry), levels(fill)
    outcome = np.zeros((rows, width))
    levelled = np.zeros((rows, width), dtype=bool)   # decided by a level, so no later bar can change it
    decided = ~_ok(entry) | bad[:rows]   # no entry or a bad level: missing
    missing = decided.copy()
    t = np.arange(rows)[:, None]
    sign = 1.0 if side == "long" else -1.0   # a short gains when the price falls
    # Neither level: the close of t + bars, or of a delisted symbol's last bar, rounded to the tick as the engine
    # books that exit, against the entry.
    last = np.minimum(t + bars, end[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        paid = sign * (_price_round(C[last, np.arange(width)[None, :]], tick) / fill - 1.0)
    for step in range(1, bars + 1):
        high, low = on_entry if step == 1 else held
        r = t + step
        live = ~decided & (r <= end[None, :])
        h, l_ = H[step:rows + step], L[step:rows + step]
        bar = _ok(h) & _ok(l_)
        missing |= live & ~bar
        o, c = O[step:rows + step], C[step:rows + step]
        with np.errstate(invalid="ignore"):
            if side == "long":
                stop, reached = live & bar & price_reaches(l_, low, False), live & bar & price_reaches(h, high, True)
                open_stop, open_target = price_reaches(o, low, False), price_reaches(o, high, True)
            else:
                stop, reached = live & bar & price_reaches(h, high, True), live & bar & price_reaches(l_, low, False)
                open_stop, open_target = price_reaches(o, high, True), price_reaches(o, low, False)
            # The bar shape: a close above the open puts the Low first (the engine's guess when both are touched).
            stop_first = ~(np.isfinite(o) & np.isfinite(c)) | (c == o) | ((c > o) == (side == "long"))
        # The level the bracket exits at on that bar (label and payoff), as the engine's default same-bar rule
        # (rust_core engine.rs ``ambiguity``): with both levels touched, an open beyond the stop is the stop, else an
        # open beyond the profit level is the profit level, else the bar shape decides. A gap fills at the open.
        target = reached & (~stop | (~open_stop & (open_target | ~stop_first)))
        outcome[target] = 1.0
        # The exit price: the level, or the open when the bar opened beyond it (fmax and fmin skip a missing open).
        profit_at, stop_at = (np.fmax(o, high), np.fmin(o, low)) if side == "long" else (np.fmin(o, low),
                                                                                          np.fmax(o, high))
        exit_at = _price_round(np.where(target, profit_at, stop_at), tick)
        with np.errstate(divide="ignore", invalid="ignore"):
            paid = np.where(target | stop, sign * (exit_at / fill - 1.0), paid)
        levelled |= stop | reached
        decided |= (live & ~bar) | stop | reached
    y[:rows] = np.where(missing, np.nan, outcome)
    for j, last, after in known:
        # Rows whose bars pass the last one: valued after the delisting day only (as FwdRet), else no label yet.
        lo, top = max(0, last - bars + 1), min(last, rows)
        if top <= lo:
            continue
        keep = (np.arange(lo, top) + bars >= after) | levelled[lo:top, j]
        y[lo:top, j] = np.where(keep, y[lo:top, j], np.nan)
        valued[lo:top, j] = keep & np.isfinite(y[lo:top, j])
    payoff[:rows] = paid
    return y, valued, bad, payoff


def _rank(base: np.ndarray, member: np.ndarray) -> tuple[np.ndarray, int]:
    from photontest.engine.library import _average_ranks

    y = np.full(base.shape, np.nan)
    valid = member & np.isfinite(base)
    below = 0
    for t in np.flatnonzero(valid.any(axis=1)):
        cols = np.flatnonzero(valid[t])
        if cols.size < RANK_MIN_SYMBOLS:
            below += 1
            continue
        y[t, cols] = 100.0 * (_average_ranks(base[t, cols]) - 1.0) / (cols.size - 1)
    return y, below


def _yes_no_values(item: tuple, parts: Mapping[tuple, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(truth, valid) of a yes/no tree; truth means nothing where valid is False."""
    match item:
        case ("cmp", op, left, right):
            values = parts[left] if isinstance(left, tuple) else parts[right]
            truth = _COMPARE[op](values, right) if isinstance(left, tuple) else _COMPARE[op](left, values)
            return truth, np.isfinite(values)
        case ("not", inner):
            truth, valid = _yes_no_values(inner, parts)
            return ~truth, valid
        case (op, left, right):
            (a, va), (b, vb) = _yes_no_values(left, parts), _yes_no_values(right, parts)
            return (a & b) if op == "and" else (a | b), va & vb
    raise TypeError(f"unknown target part {item!r}")


def labels(target: Target, O: np.ndarray, C: np.ndarray, member: np.ndarray, dates: Any, symbols: list[str],
           meta: Mapping[str, Any] | None = None, *, H: np.ndarray | None = None,
           L: np.ndarray | None = None, levels: Mapping[str, Any] | None = None, default_tick: bool = True) -> Labels:
    """Labels for every (row, symbol) on arrays already cut at the test end.

    ``member`` is a boolean (D, N) matrix; ``meta`` is ``instrument_metadata_by_symbol``. ``H`` and ``L`` (the same
    shape) are needed by a Barrier target only, which compares them with its levels as the engine does
    (``_barrier_labels``). ``default_tick``: a Barrier rounds its levels and fills to
    RealTest's default tick where a symbol has no SymInfo tick, as an RTS run of a strategy without its own
    PriceRound does (engine option ``rt_default_tick``); False leaves them unrounded, as the engine then does.
    ``levels`` ({"up": (D, N), "down": (D, N)}) holds the values of a Barrier's formula levels on each signal row,
    and only those. ``counts`` (member cells):
    ``labels``; ``missing`` on complete rows (a missing price, an unknown ending, a halt, a rank row under 5 symbols,
    a delisted symbol's row that completes on its delisting day);
    ``pending`` (rows completing after the last row); ``delisting_valued``; ``unknown_ending`` (missing because the
    symbol's data ended without a dated delisting); ``rows_below_5`` (complete rows with 1 to 4 ranked members);
    ``bad_level`` (complete rows without a label because a formula level was bad; only with formula levels).

    ``outcome`` (the report's take or skip table) is the realized return of each labelled cell, NaN elsewhere: the
    label of a ``FwdRet`` target, the underlying ``FwdRet`` of a rank target, the widest ``FwdRet`` part of a yes/no
    target, and the bracket payoff of a Barrier (``_barrier_labels``). None for ``FwdVol``.
    """
    O, C = np.asarray(O, dtype=np.float64), np.asarray(C, dtype=np.float64)
    member = np.asarray(member)
    if O.ndim != 2 or O.shape != C.shape or member.shape != C.shape:
        raise ValueError(f"O, C and member must share one (dates, symbols) shape, not {O.shape}, {C.shape} and "
                         f"{member.shape}")
    if member.dtype != np.bool_:
        raise ValueError("member must be a boolean matrix")
    d, width = C.shape
    if len(dates) != d:
        raise ValueError(f"{len(dates)} dates for {d} rows")
    if len(symbols) != width:
        raise ValueError(f"{len(symbols)} symbols for {width} columns")
    item = _parse(target.canonical)
    if item[0] == "trade":
        raise ValueError(f"{target.canonical} gets its labels from its primary's trades (trade_labels)")
    k = _completion(item)
    known, unknown = _endings(O, C, dates, symbols, meta or {})
    valued = np.zeros(C.shape, dtype=bool)
    bad = None
    below = 0
    outcome = None
    match item:
        case ("ret", n, close):
            y, valued = _fwdret(O, C, n, close, known, k)
            outcome = y
        case ("vol", n):
            y = _fwdvol(C, n)
        case ("rank", (_, n, close)):
            base, valued = _fwdret(O, C, n, close, known, k)
            y, below = _rank(base, member)
            outcome = base
        case ("barrier", up, down, bars, side):
            if H is None or L is None:
                raise ValueError("a Barrier target needs the High and Low prices")
            H, L = np.asarray(H, dtype=np.float64), np.asarray(L, dtype=np.float64)
            if H.shape != C.shape or L.shape != C.shape:
                raise ValueError(f"H and L must have the shape {C.shape}, not {H.shape} and {L.shape}")
            given = dict(levels or {})
            values = []
            for name, level in (("up", up), ("down", down)):
                if not isinstance(level, tuple):
                    values.append(level)
                    continue
                if name not in given:
                    raise ValueError(f"a Barrier target needs the values of its formula levels ({name} = {level[1]})")
                values.append(np.asarray(given[name], dtype=np.float64))
                if values[-1].shape != C.shape:
                    raise ValueError(f"Barrier level {name} must have the shape {C.shape}, not {values[-1].shape}")
            tick = np.array([_tick(meta or {}, symbol, default_tick) for symbol in symbols], dtype=np.float64)
            y, valued, bad, outcome = _barrier_labels(O, H, L, C, values[0], values[1], bars, known, tick, side)
            if not any(isinstance(level, tuple) for level in (up, down)):
                bad = None   # number levels are checked when parsed
        case _:
            parts = {ret: _fwdret(O, C, ret[1], ret[2], known, k) for ret in set(_rets(item))}
            truth, valid = _yes_no_values(item, {ret: values for ret, (values, _) in parts.items()})
            y = np.where(valid, truth.astype(np.float64), np.nan)
            valued = np.logical_or.reduce([mask for _, mask in parts.values()])
            outcome = parts[max(parts, key=lambda ret: (_k(ret), ret[1]))][0]
    y = np.where(member, y, np.nan)
    complete = (np.arange(d) + k <= d - 1)[:, None]
    labelled = np.isfinite(y)
    ended = np.zeros(C.shape, dtype=bool)
    for j, last in unknown:
        ended[max(0, last - k + 1):last, j] = True
    counts = {
        "labels": int(labelled.sum()),
        "missing": int((member & complete & ~labelled).sum()),
        "pending": int((member & ~complete).sum()),
        "delisting_valued": int((valued & labelled).sum()),
        "unknown_ending": int((ended & member & complete & ~labelled).sum()),
        "rows_below_5": int(below),
    }
    if bad is not None:
        counts["bad_level"] = int((bad & member & complete).sum())
    if outcome is not None:
        outcome = np.where(labelled, outcome, np.nan)
    return Labels(y=y, k=k, counts=counts, outcome=outcome)


# --- trade labels ----------------------------------------------------------------------------------------------------

#: Exit kinds of a symbol's data ending (engine/driver.py): before the panel's last bar they follow the delisting rule.
_ENDING_EXITS = ("end_of_data", "data_ended")


def trade_labels(target: Target, first: Mapping[str, Any], O: np.ndarray, C: np.ndarray, member: np.ndarray,
                 dates: Any, symbols: list[str], meta: Mapping[str, Any] | None = None) -> Labels:
    """Labels of a trade target (``TradeWon``, ``TradeRet``) from its primary's first pass (``first``,
    ``learn.prepass.primary_trades``: episodes on this grid), on arrays already cut at the test end.

    Each entry gets one label on its decision row, the Learn grid row before its entry fill (the primary enters at
    the next open, so the decision is the close of the row before), when that row is a member: ``TradeWon`` 1 when
    the net P&L (partial exits summed) is above 0, else 0; ``TradeRet`` the net P&L over the entry notional. ``done``
    is the row of its last exit fill, when the label is known. ``outcome`` is the net return of each labelled cell.
    Not labelled: an entry whose last exit is ``eod`` (the forced close at the test end) or that still holds a part,
    which stay ``pending``; an exit because the symbol's data ended (``end_of_data``, ``data_ended``) at the last row,
    also pending; one before it labels only with a dated delisting on the symbol's last bar (the rule of every other
    target), and completes after the delisting day, else it is ``unknown_ending``. ``counts``: ``labels``,
    ``trades`` (entries of the first pass), ``pending``, ``unknown_ending``, ``delisting_valued``, ``not_member``
    (decision row outside the universe) and ``missing`` (no finite P&L or notional).
    """
    O, C = np.asarray(O, dtype=np.float64), np.asarray(C, dtype=np.float64)
    member = np.asarray(member, dtype=bool)
    d, width = C.shape
    if member.shape != C.shape or len(dates) != d or len(symbols) != width:
        raise ValueError(f"O, C, member, dates and symbols must share one (dates, symbols) shape, not {C.shape}")
    known = {j: (last, after) for j, last, after in _endings(O, C, dates, symbols, meta or {})[0]}
    y = np.full(C.shape, np.nan)
    outcome = np.full(C.shape, np.nan)
    done = np.full(C.shape, -1, dtype=np.int64)
    counts = dict.fromkeys(("labels", "trades", "pending", "unknown_ending", "delisting_valued", "not_member",
                            "missing"), 0)
    for episode in first["episodes"]:
        counts["trades"] += 1
        j, row, exit_row = int(episode["col"]), int(episode["entry_row"]) - 1, int(episode["exit_row"])
        kind = str(episode.get("exit_kind") or "")
        if row < 0 or row >= d or not member[row, j]:
            counts["not_member"] += 1
            continue
        if episode.get("open") or kind == "eod" or exit_row >= d or (kind in _ENDING_EXITS and exit_row >= d - 1):
            counts["pending"] += 1
            continue
        end, valued = exit_row, False
        if kind in _ENDING_EXITS:
            if j not in known or known[j][0] != exit_row:
                counts["unknown_ending"] += 1
                continue
            end, valued = max(exit_row, known[j][1]), True   # known once the delisting day is over
            if end >= d:
                counts["pending"] += 1
                continue
        with np.errstate(divide="ignore", invalid="ignore"):
            ret = float(episode["pnl"]) / float(episode["notional"])
        if not math.isfinite(ret):
            counts["missing"] += 1
            continue
        if done[row, j] >= 0:
            raise ValueError(f"two trades of the primary '{first['primary']}' were decided on one bar "
                             f"({symbols[j]}, {dates[row]}); a primary that scales in cannot be labelled")
        y[row, j] = float(float(episode["pnl"]) > 0) if target.kind == "trade_won" else ret
        outcome[row, j], done[row, j] = ret, end
        counts["labels"] += 1
        counts["delisting_valued"] += int(valued)
    return Labels(y=y, k=target.k, counts=counts, outcome=outcome, done=done)
