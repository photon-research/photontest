"""Resolve ``StratNum`` and ``@Name`` before either core compiles a strategy.

``StratNum`` is the 1-based position of a strategy in the run's strategy list and ``@Name`` is the number of
the strategy called ``Name``. Both are static, so they become literals: ``@Name`` everywhere (except as the
scope argument of ``Extern(@Name, ...)``), ``StratNum`` in a strategy's own fields. Inside a
``PositionSum``/``OrderSum``/``SetupSum`` item, ``StratNum`` is the item's strategy number; it stays a name
there and each core reads it per item.

RealTest numbers ``StatsGroup`` sections like strategies, so literal numbers can differ from RealTest's;
``@Name`` comparisons give the same result in both.
"""
from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from photontest.dsl_field_contract import STRATEGY_EXPRESSION_FIELDS, set_strategy_formula, target_event_formulas
from photontest.expr_ast import (
    BinOp, Compare, CrossAgg, Expr, FuncCall, Number, Offset, UnaryOp, Variable, ast_to_string, walk,
)

AGGREGATES = frozenset({"positionsum", "ordersum", "setupsum"})
FIELDS: tuple[str, ...] = (*STRATEGY_EXPRESSION_FIELDS, "daily_setup")


def _mentions(text: Any) -> bool:
    low = str(text).lower()
    return "stratnum" in low or "@" in low


def _rewrite(node: Expr, numbers: Mapping[str, int], own: int | None, *, in_item: bool = False) -> Expr:
    match node:
        case Variable(name):
            low = name.lower()
            if low.startswith("@") and low[1:] in numbers:
                return Number(float(numbers[low[1:]]))
            if low == "stratnum" and not in_item:
                if own is None:
                    raise ValueError("StratNum in a Library item is supported only inside PositionSum/OrderSum/SetupSum")
                return Number(float(own))
            return node
        case FuncCall(name, args):
            low = name.lower()
            item = in_item or low in AGGREGATES
            out = []
            for k, arg in enumerate(args):
                # Extern(@Name, ...) names a scope, not a number.
                if k == 0 and low == "extern" and isinstance(arg, Variable) and arg.name.startswith("@"):
                    out.append(arg)
                else:
                    out.append(_rewrite(arg, numbers, own, in_item=item))
            return FuncCall(name, tuple(out))
        case BinOp(op, left, right):
            return BinOp(op, _rewrite(left, numbers, own, in_item=in_item), _rewrite(right, numbers, own, in_item=in_item))
        case Compare(op, left, right):
            return Compare(op, _rewrite(left, numbers, own, in_item=in_item),
                           _rewrite(right, numbers, own, in_item=in_item))
        case UnaryOp(op, operand):
            return UnaryOp(op, _rewrite(operand, numbers, own, in_item=in_item))
        case Offset(inner, n):
            return Offset(_rewrite(inner, numbers, own, in_item=in_item), _rewrite(n, numbers, own, in_item=in_item))
        case CrossAgg(func, args):
            return CrossAgg(func, tuple(_rewrite(arg, numbers, own, in_item=in_item) for arg in args))
    return node


def _resolve_text(text: Any, numbers: Mapping[str, int], own: int | None) -> Any:
    if not isinstance(text, str) or not _mentions(text):
        return text
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression

    try:
        ast = parse_expression(text)
    except ExpressionSyntaxError:
        return text  # the compiler reports it
    out = _rewrite(ast, numbers, own)
    return text if out == ast else ast_to_string(out)


def resolve_strategy_numbers(strategies: list[Any], options: dict[str, Any]) -> list[Any]:
    """Return strategies (and set ``options['library']``) with StratNum and @Name resolved."""
    numbers = {str(getattr(st, "name", "")).lower(): i + 1 for i, st in enumerate(strategies)}
    library = options.get("library")
    if isinstance(library, Mapping) and any(_mentions(v) for v in library.values() if isinstance(v, str)):
        options["library"] = {k: _resolve_text(v, numbers, None) for k, v in library.items()}
    groups = options.get("stats_groups")
    if isinstance(groups, Mapping):
        options["stats_groups"] = {
            name: ({k: (_resolve_text(v, numbers, None) if k in {"max_new_positions", "max_entries"} else v)
                    for k, v in cfg.items()} if isinstance(cfg, Mapping) else cfg)
            for name, cfg in groups.items()}
    out = []
    for i, strategy in enumerate(strategies):
        updates = {}
        for name, value in [*((name, getattr(strategy, name, None)) for name in FIELDS),
                            *target_event_formulas(strategy)]:
            resolved = _resolve_text(value, numbers, i + 1)
            if resolved is not value:
                updates[name] = resolved
        if updates:
            strategy = copy.copy(strategy)
            for name, value in updates.items():
                set_strategy_formula(strategy, name, value)
        out.append(strategy)
    return out


def reads_book(text: Any, field: str) -> bool:
    """A formula decided at a bar's close that reads the book: a ``Combined(...)`` PositionSum/OrderSum, or (in an
    ExitRule) any value PositionSum/OrderSum. Both cores evaluate it on the positions held and the orders resting
    at the formula bar's close (never a later fill); other aggregate forms keep their existing paths."""
    if text is None or (isinstance(text, str) and not text.strip()):
        return False
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression

    try:
        ast = parse_expression(text) if isinstance(text, str) else text
    except ExpressionSyntaxError:
        return False

    def aggregate(node: Expr) -> bool:
        return isinstance(node, FuncCall) and node.name.lower() in {"positionsum", "ordersum"}

    def count_form(node: FuncCall) -> bool:
        args = node.args
        return not args or (len(args) == 1 and isinstance(args[0], Number) and float(args[0].value) == 1.0)

    for node in walk(ast):
        if isinstance(node, FuncCall) and node.name.lower() == "combined" and any(aggregate(n) for n in walk(node)):
            return True
        if field == "exit_rule" and aggregate(node) and not count_form(node):
            return True
    return False


BOOK_OFFSET_MAX_BARS = 60  # both cores keep the book of the last 64 closes
# Equity statistics readable k periods back (S.DDPct[k]): k counts bars back from the bar being traded, as
# RealTest counts periods, so [1] is the last completed bar (the value a decision field already reads for TWEQ and
# DDPct) and [k] the value as of the close k bars before the trading bar. A PhotonTest extension.
# Statistic series kept only for reads periods back (543 row 21): S.Equity[k] is the scope's equity settled at the
# close k bars back (its start plus the settled profit: the Results equity of that row), S.Alloc[k] the allocation that
# row's statistics divided by (S.NetPct = profit / S.Alloc). Their bare values are the allocator's Equity.
STATISTIC_SERIES = frozenset({"rtequity", "rtalloc"})
# Both cores refuse S.Equity[k] with an owner CashList: the settled profit leaves the deposits out (543 row 22) while
# RealTest's S.Equity includes them; no native probe settles the series yet.
OWNER_CASHLIST_EQUITY_SERIES = ("S.Equity[k] with an owner CashList is not supported: the statistics' profit leaves "
                                "the deposits out, RealTest's S.Equity includes them")
LAGGED_STATISTICS = frozenset({"rttweq", "rtnetpct", "rtddpct", "rtdddlr", "rtddbars", "rtmaxddpct", "rtmaxdddlr",
                               "rtmaxddbars"}) | STATISTIC_SERIES
# How far back a statistic may be read (543 row 18 a): the statistics ring keeps the largest k the run reads, so the
# cap only bounds memory (k rows x 12 values x scopes).
LAGGED_STATISTIC_MAX_BARS = 5000


# Volatility of equity (a PhotonTest extension): StdDev(S.NetPct, n) is the population standard deviation of the
# scope's S.NetPct over the last n completed bars (S.NetPct[1] ... S.NetPct[n]), NaN until n bars have completed.
NETPCT_STDDEV_MIN_BARS, NETPCT_STDDEV_MAX_BARS = 2, 2000


def _fill_time_statistics() -> frozenset[str]:
    from photontest.dsl_field_contract import REALTEST_RUNTIME_NAMES
    return (frozenset(name.lower() for name in REALTEST_RUNTIME_NAMES) - {"rtnumber", "rtstartequity", "rtcompounded"}
            | STATISTIC_SERIES)


# Runtime statistics (S.*) whose value moves bar by bar: read later than the decision close, they see its future
# (542). S.Number, S.StartEquity and S.Compounded do not move with results.
FILL_TIME_STATISTICS = _fill_time_statistics()


def netpct_stddev_bars(node: Any) -> int | None:
    """``n`` of a ``StdDev(S.NetPct, n)`` node (``S.NetPct`` normalized to ``RTNetPct`` or not), None for any other
    node; refuses an ``n`` that is not a whole-number constant from 2 to 2000."""
    if not (isinstance(node, FuncCall) and node.name.lower() == "stddev" and len(node.args) == 2
            and isinstance(node.args[0], Variable) and node.args[0].name.lower() in {"rtnetpct", "s.netpct"}):
        return None
    count = node.args[1]
    if isinstance(count, UnaryOp) and count.op == "+":
        count = count.operand
    if not (isinstance(count, Number) and float(count.value).is_integer()
            and NETPCT_STDDEV_MIN_BARS <= float(count.value) <= NETPCT_STDDEV_MAX_BARS):
        raise ValueError(f"{ast_to_string(node)}: StdDev(S.NetPct, n) needs n a whole-number constant from "
                         f"{NETPCT_STDDEV_MIN_BARS} to {NETPCT_STDDEV_MAX_BARS}")
    return int(count.value)


def reads_book_total(node: Expr) -> bool:
    return any(isinstance(n, FuncCall) and n.name.lower() in {"positionsum", "ordersum"} for n in walk(node))


def book_offset_bars(ast: Any, static_names: Any) -> int:
    """The largest ``k`` of the book totals read ``k`` bars back in ``ast`` (``Combined(PositionSum(...))[k]``), 0 if
    none, refusing what cannot be read at an earlier close.

    A PhotonTest extension (RealTest documents ``PositionSum(...)[offset]`` as meaningless): the value is the one the
    formula would give on the book (positions and resting orders) at the close of the bar ``k`` bars before its own
    formula bar, with market data read at that bar. Outside the aggregate items only market data (``static_names``,
    lower case) may be read: other runtime values have no history to read."""
    if not isinstance(ast, Expr):
        return 0
    deepest = 0
    for node in walk(ast):
        if not isinstance(node, Offset) or not reads_book_total(node.expr):
            continue
        count = node.n
        if isinstance(count, UnaryOp) and count.op == "+":
            count = count.operand
        if not (isinstance(count, Number) and float(count.value) >= 0 and float(count.value).is_integer()):
            raise ValueError(f"{ast_to_string(node)}: a book total read bars back needs a whole number of bars")
        bars = int(count.value)
        if bars > BOOK_OFFSET_MAX_BARS:
            raise ValueError(f"{ast_to_string(node)}: a book total can be read at most {BOOK_OFFSET_MAX_BARS} "
                             "bars back")
        _check_book_offset_operand(node, node.expr, static_names)
        deepest = max(deepest, bars)
    return deepest


_BOOK_ITEM_VARIABLES = frozenset({"side", "shares", "position_shares", "fillfraction", "fill_fraction",
                                   "bars_held", "barsheld", "fill_price", "fillprice", "stratnum"})
_EVENT_FUNCTIONS = frozenset({"this", "setupsum", "s"})  # and TradeStat*: they read the event, not an earlier close


def _check_book_offset_operand(offset: Offset, node: Expr, static_names: Any, item: bool = False) -> None:
    def refuse(what: str) -> None:
        raise ValueError(f"{ast_to_string(offset)}: only book totals (PositionSum/OrderSum) and market data can be "
                         f"read bars back; {what} is neither")

    if isinstance(node, FuncCall) and node.name.lower() in {"positionsum", "ordersum"}:
        if item:
            refuse(ast_to_string(node))
        for child in node.args:  # the items read the earlier close's positions and orders
            _check_book_offset_operand(offset, child, static_names, item=True)
        return
    if isinstance(node, Offset) and reads_book_total(node.expr):
        raise ValueError(f"{ast_to_string(offset)}: a book total read bars back cannot hold another one")
    if isinstance(node, FuncCall) and node.name.lower() == "extern" and node.args and \
            isinstance(node.args[0], Variable) and str(node.args[0].name).startswith("@"):
        if item:
            refuse(ast_to_string(node))
        children = node.args[1:]  # a scope (Combined, a strategy, a group) over book totals
    elif isinstance(node, FuncCall) and node.name.lower() == "extern" and node.args and \
            isinstance(node.args[0], Variable) and str(node.args[0].name).startswith("$"):
        children = node.args[1:]  # another symbol's market data
    elif isinstance(node, Variable):
        name = node.name.lower()
        if not (name in static_names or name in {"true", "false", "nan", "inf"}
                or item and (name in _BOOK_ITEM_VARIABLES or name.startswith("@"))):
            refuse(node.name)
        return
    elif isinstance(node, FuncCall) and (node.name.lower() in _EVENT_FUNCTIONS
                                         or node.name.lower().startswith("tradestat")):
        refuse(ast_to_string(node))
        return
    elif isinstance(node, (BinOp, Compare)):
        children = [node.left, node.right]
    elif isinstance(node, UnaryOp):
        children = [node.operand]
    elif isinstance(node, Offset):
        children = [node.expr, node.n]
    elif isinstance(node, FuncCall):
        children = list(node.args)
    elif isinstance(node, CrossAgg):
        raise ValueError(f"{ast_to_string(offset)}: a cross-symbol aggregate cannot be read bars back with a book total")
    else:
        return
    for child in children:
        _check_book_offset_operand(offset, child, static_names, item)


_PRICE_NAMES = frozenset({"o", "h", "l", "c", "v", "open", "high", "low", "close", "volume"})


def check_book_level_formula(ast: Expr, what: str, runtime_names: Any) -> None:
    """A per-bar formula for a whole group (a formula StatsGroup cap): it is evaluated once, so it may read
    parameters, Data/Library items and market data, and account-level runtime values only inside a scope
    (Combined(...)/Extern(@...)); a strategy's own statistics or book would depend on which member is asked."""
    def visit(node: Expr, scoped: bool) -> None:
        if isinstance(node, FuncCall) and node.name.lower() == "extern" and node.args and \
                isinstance(node.args[0], Variable) and str(node.args[0].name).startswith("@"):
            for child in node.args[1:]:
                visit(child, True)
            return
        if isinstance(node, FuncCall) and node.name.lower() in {"positionsum", "ordersum", "setupsum"} and not scoped:
            raise ValueError(f"{what}: a book total in a group cap formula must be Combined(...)")
        if isinstance(node, Variable) and node.name.lower() in runtime_names and not scoped:
            raise ValueError(f"{what}: {node.name} in a group cap formula must be read through Combined(...)")
        if isinstance(node, Variable) and node.name.lower() in _PRICE_NAMES and not scoped:
            raise ValueError(f"{what}: {node.name} differs by symbol; a group cap formula reads market data through "
                             "a Data/Library item that is the same on every symbol (e.g. #avg(...) or Extern($SYM, ...))")
        for child in ((node.left, node.right) if isinstance(node, (BinOp, Compare)) else
                      (node.operand,) if isinstance(node, UnaryOp) else (node.expr, node.n) if isinstance(node, Offset)
                      else node.args if isinstance(node, (FuncCall, CrossAgg)) else ()):
            visit(child, scoped or isinstance(node, FuncCall) and node.name.lower() in {"positionsum", "ordersum"})

    visit(ast, False)


# Cross-sectional aggregates that are one value per row (the Rust core's _SYMBOL_INVARIANT); #rank and the like differ
# by symbol.
_ROW_AGGREGATES = frozenset({"sum", "avg", "sum32", "avg32", "count", "std", "median", "highest", "lowest"})


def symbol_dependent_reads(ast: Expr, matrices: Mapping[str, Any]) -> list[str]:
    """The per-symbol values a once-per-bar formula reads outside a book total or an ``Extern(@...)`` scope: price
    names and data or Library columns that differ between symbols on some row. Python evaluates such a formula at
    symbol 0, so its value would depend on which symbol the panel puts first (E0 review finding 5)."""
    import numpy as np

    by_lower = {str(key).lower(): value for key, value in (matrices or {}).items()}
    varies: dict[str, bool] = {}

    def differs(name: str) -> bool:
        if name not in varies:
            values = getattr(by_lower.get(name), "values", by_lower.get(name))
            if not isinstance(values, np.ndarray) or values.ndim != 2 or values.shape[1] <= 1:
                varies[name] = False
            else:
                first = values[:, :1]
                same = values == first
                if np.issubdtype(values.dtype, np.floating):
                    same |= np.isnan(values) & np.isnan(first)
                varies[name] = not bool(np.all(same))
        return varies[name]

    found: list[str] = []

    def visit(node: Expr) -> None:
        if isinstance(node, FuncCall):
            low = node.name.lower()
            if low in AGGREGATES:
                # The summed item reads each item's own symbol; This(...) in it and a filter argument (Symbol) read
                # the caller's, which is column zero here (E0 review round 2, finding 5).
                for item in walk(node.args[0]) if node.args else ():
                    if isinstance(item, FuncCall) and item.name.lower() == "this":
                        for child in item.args:
                            visit(child)
                for child in node.args[1:]:
                    visit(child)
                return
            if low == "extern" and node.args and isinstance(node.args[0], Variable) \
                    and str(node.args[0].name).startswith("@"):
                # A strategy or group scope still reads market data and its position (Shares, FillPrice, ...) at
                # the caller's symbol.
                from photontest.dsl_field_contract import canonical_runtime_identifier
                from photontest.engine.compiler import _OWN_POSITION_IDENTIFIERS
                def positions(item: Expr) -> None:
                    # a book total's item reads each item's own position (Combined(...) is Extern(@combined, ...))
                    if isinstance(item, FuncCall) and item.name.lower() in AGGREGATES:
                        return
                    if isinstance(item, Variable) and canonical_runtime_identifier(item.name) in \
                            _OWN_POSITION_IDENTIFIERS and item.name not in found:
                        found.append(item.name)
                    for child in ((item.left, item.right) if isinstance(item, (BinOp, Compare)) else
                                  (item.operand,) if isinstance(item, UnaryOp) else (item.expr, item.n)
                                  if isinstance(item, Offset) else item.args if isinstance(item, (FuncCall, CrossAgg))
                                  else ()):
                        positions(child)

                for item in node.args[1:]:
                    positions(item)
                    visit(item)
                return
        if isinstance(node, CrossAgg) and node.func.lower().lstrip("#") in _ROW_AGGREGATES:
            return
        if isinstance(node, Variable):
            low = node.name.lower()
            if (low in _PRICE_NAMES or low == "symbol" or differs(low)) and node.name not in found:
                found.append(node.name)
            return
        for child in ((node.left, node.right) if isinstance(node, (BinOp, Compare)) else
                      (node.operand,) if isinstance(node, UnaryOp) else (node.expr, node.n) if isinstance(node, Offset)
                      else node.args if isinstance(node, (FuncCall, CrossAgg)) else ()):
            visit(child)

    visit(ast)
    return found


MAX_NEW_EXTERN_MESSAGE = ("a MaxNewPos formula (or a book-reading Library item it uses) reads a symbol's values "
                          "only through their own Library item: add e.g. btc_dd: Extern($BTCUSDT, C / Highest(H, 24) - 1) "
                          "to Library and use btc_dd")


def has_inline_symbol_extern(expression: Any) -> bool:
    """Whether a formula holds Extern($SYM, ...) or Extern(~BarSize, ...) itself (not Extern(@Group, ...))."""
    from photontest.expr_ast import FuncCall, Variable, walk
    from photontest.expr_parser import parse_expression

    ast = parse_expression(expression) if isinstance(expression, str) else expression
    return any(isinstance(node, FuncCall) and str(node.name).lower() == "extern" and len(node.args) == 2
               and not (isinstance(node.args[0], Variable) and str(node.args[0].name).startswith("@"))
               for node in walk(ast))


MAX_ENTRIES_FORMS = ("supports scalar formulas and S.Positions only, or book totals Combined(PositionSum(item)) / "
                     "Combined(OrderSum(item)) whose item reads Side, FillFraction and StratNum")
_MAX_ENTRIES_ITEM_NAMES = frozenset({"side", "fillfraction", "fill_fraction", "stratnum", "true", "false"})
_MAX_ENTRIES_NAMES = frozenset({"s.positions", "poscount", "true", "false"})


def max_entries_reads_book(rule: Expr, what: str) -> bool:
    """Whether a StatsGroup MaxEntries formula (parameters bound, runtime Library items inlined) reads the book (row
    7), raising ValueError for a read neither core evaluates there. A scalar rule reads numbers and S.Positions
    (PosCount: the members' positions). A book rule adds ``Combined(PositionSum(item))`` / ``Combined(OrderSum(item))``
    whose item reads only the position's or order's own Side, FillFraction and StratNum: the allowance has no symbol
    and no bar of its own, so market data, another scope and the statistics are refused."""
    found = False

    def refuse(node: Expr) -> None:
        raise ValueError(f"{what} {MAX_ENTRIES_FORMS} ({ast_to_string(node)})")

    def visit(node: Expr, item: bool) -> None:
        nonlocal found
        if isinstance(node, Number):
            return
        if isinstance(node, Variable):
            low = node.name.lower()
            if low not in (_MAX_ENTRIES_ITEM_NAMES if item else _MAX_ENTRIES_NAMES) \
                    and not (item and low.startswith("@")):
                refuse(node)
            return
        if isinstance(node, (BinOp, Compare)):
            visit(node.left, item)
            visit(node.right, item)
            return
        if isinstance(node, UnaryOp):
            visit(node.operand, item)
            return
        if isinstance(node, FuncCall):
            low = node.name.lower()
            scope = (node.args[1:] if low == "extern" and len(node.args) == 2 and isinstance(node.args[0], Variable)
                     and node.args[0].name.lower() == "@combined" else node.args if low == "combined" else None)
            if scope is not None and not item and len(scope) == 1 and isinstance(scope[0], FuncCall) \
                    and scope[0].name.lower() in {"positionsum", "ordersum"} and len(scope[0].args) == 1:
                found = True
                visit(scope[0].args[0], True)
                return
            if low in AGGREGATES or low in {"extern", "combined", "this"} or low.startswith("tradestat"):
                refuse(node)
            for child in node.args:
                visit(child, item)
            return
        refuse(node)  # an offset or a cross-symbol aggregate

    visit(rule, False)
    return found
