"""AST-family runtime expressions as bytecode (plan 4.5).

``compile_expression`` turns a compiled strategy's AST-family expression (the
``eval_scalar`` family: SetupSkip, EntrySkip and exit-level fallbacks) into a
postfix program; ``run`` evaluates it with ``eval_scalar`` semantics: the shared
RealTest primitives of ``expr_eval`` for comparisons, division (x/0 is 0) and ``if``
(a missing condition is missing), ``min``/``max``/``nz`` skip NaN while imported
RTS ``rt_min``/``rt_max`` propagate it, left-to-right missing boolean propagation in ``&``/``|``/``~``, ``sqrt``/``log`` of an
invalid argument is NaN, ``if`` evaluates all three arguments. Only operations that
cannot raise in the loop are compiled; anything else raises ``Unsupported`` at build
time and the run stays on the loop.

Values the program reads:
- outer runtime variables (``W.ss_outer``), set by the caller per context;
- matrices from the setup's ``mats`` at the formula bar ``bar``: dense boolean
  ``(D, N)`` panels (``OP_LOOKUP``), dense float panels and ``ClockRows``
  (``OP_MATVAL``, through a row map), and the same at ``bar - n``
  (``OP_OFFSET``, n = BarsHeld or a non-negative integer);
- ``PositionSum`` / ``OrderSum`` over the strategy or, inside
  ``Extern(@combined, ...)``, over all strategies (a real strategy's
  combined scope is the account: tracker rows are skipped, E.4); ``OrderSum``
  counts the orders accepted earlier in the current allocator call (``W.sched``),
  or the working orders where the caller sets ``V_ORDER_SRC``;
- ``SetupSum`` (SetupSkip and MaxSetups only) over the members' entry setups of the bar,
  or the candidates RealTest's live allocation has reached (``V_SETUP_SRC``);
- ``Extern(@scope, Shares)``: the live position size of the scope's members
  (``@combined`` skips tracker rows for a real strategy, as above, here and in
  every scoped member value of ``Extern(@combined, E)``).
"""
from __future__ import annotations

import inspect
import math
from typing import Any

import numpy as np
from numba import njit
from photontest.expr_eval import (
    compare_values, divide_values, if_value, logical_and, logical_not, logical_or, remainder_values, window_count_is_runtime,
)
from photontest.engine.target_execution import symbol_point_value, point_value_term

from photontest.engine.core.layout import (
    AI_NTRADES, I_LAST_TR, TR_BARS, TR_ENTRY, TR_ENTRY_COMM, TR_ENTRY_PX, TR_EXIT, TR_EXIT_COMM, TR_EXIT_PX,
    TR_FRACTION, TR_HAS_FRACTION, TR_J, TR_MAE, TR_MFE, TR_NET_PCT, TR_PNL, TR_QTY_IN, TR_QTY_OUT, TR_SI, TR_SIDE,
    TR_ROLL, AI_STATUS, AI_STATUS_BAR, AI_STATUS_DETAIL, ST_OK, ST_VALUE_ERROR, A_CASH, A_EQ_BASE, A_SS_EQ_BASE, SF_SS_EQ_BASE, A_LONG_OPEN, A_SHORT_OPEN, A_SS_EQ_MTM, F_E_FRAC_ALLOC, F_E_QPX,
    F_FILL, F_FILL_EXEC, F_P_SHARES, F_SHARES, I_ACTIVE, I_BARS_HELD, I_PEND, I_TSIDE, SF_CASH, SF_EQ_BASE,
    SF_CUM_COMM, SF_PREV_LOSS_PCT, SF_PREV_LOSS_PCT_ALLOC, SF_PREV_WIN_PCT, SF_PREV_WIN_PCT_ALLOC,
    SF_REALIZED, SF_TRK_CARRY, SI_PREV_ENTRIES, SI_PREV_EXITS, SI_PREV_LOSSES, SI_PREV_WINS,
    SI_CUR_ENTRIES, SF_RT_STATS, A_RT_STATS, I_ENTRY_BAR, I_EXIT_NUM, I_ECAT, TR_SHARES, TR_BASIS, TR_PV,
)
from photontest.engine.core.numerics import npsum
from photontest.engine.types import ClockRows
from photontest.expr_ast import BinOp, Compare, Expr, FuncCall, Number, Offset, UnaryOp, Variable, walk
from photontest.own_bars import own_lag_row, own_place, own_place_row
from photontest.realtest_indicators import REALTEST_WINDOW_FUNCTIONS

OP_CONST, OP_VAR, OP_LOOKUP, OP_MATVAL, OP_OFFSET = 1, 2, 3, 4, 5
OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_MOD = 10, 11, 12, 13, 14
OP_RT_MOD = 17
OP_GT, OP_LT, OP_GE, OP_LE, OP_EQ, OP_NE = 20, 21, 22, 23, 24, 25
OP_AND, OP_OR, OP_NOT, OP_NEG = 30, 31, 32, 33
OP_SQRT, OP_LOG, OP_ABS, OP_ROUND0, OP_MIN, OP_MAX, OP_IF = 40, 41, 42, 43, 44, 45, 46
# IsNan(x) (1.0 for a missing x) and rt_round(x[, step[, direction]]) (realtest_math.round_to_step,
# arg = the argument count): expr_eval's _SCALAR_FUNCTIONS, called by their lower-case names
OP_ISNAN, OP_RT_ROUND = 47, 48
OP_POSSUM, OP_ORDERSUM, OP_EXTERN_SH, OP_SCOPE_VAR, OP_END = 50, 51, 52, 53, 99
# SetupSum over the members' entry setups (compiled only where the caller allows it)
OP_SETUPSUM = 54
# A closed trade's field (value_for_alias of FORMULA_TRADE_ALIASES): OP_TRADE_VAR reads the
# slot's last trade (arg = TF_*); OP_TRADESTAT aggregates an item program over the strategy's
# trades (arg = TS_* | count given << 3), its item variables V_TRADE + TF_*
OP_TRADE_VAR, OP_TRADESTAT = 61, 62
OP_RT_STAT, OP_ENTRY_DATE, OP_CALENDAR_DAYS = 63, 64, 65
OP_FUTURES_MARGIN_HISTORY = 70
OP_EXIT_NUM = 66
OP_PREVIOUS_EXIT = 71
OP_CATEGORY = 72
OP_HELD_ROLL_STAT = 73
OP_AND_SKIP, OP_OR_SKIP = 74, 75
OP_RT_MIN, OP_RT_MAX = 76, 77
# An equity statistic k bars back, Offset(S.DDPct, k) (arg = (scope slot + 1) << 24 | k << 4 | its slot),
# and StdDev(S.NetPct, n) (arg = (scope slot + 1) << 24 | n): the loop's statistics ring
OP_RT_STAT_LAG, OP_NETPCT_STD = 78, 79
OP_ASSERT, OP_JUMP_FALSE, OP_JUMP = 67, 68, 69
from photontest.dsl_field_contract import REALTEST_RUNTIME_NAMES, REALTEST_RUNTIME_STATISTICS, REALTEST_PREVIOUS_STATISTICS
_RT_STATS = {name.lower(): k for k, name in enumerate(REALTEST_RUNTIME_NAMES)}
_RT_CURRENT_COUNT = len(REALTEST_RUNTIME_STATISTICS)
_RT_PREVIOUS_CODES = tuple(_RT_STATS['rt'+name.lower()] for name in REALTEST_PREVIOUS_STATISTICS)
_RT_FUTURES_MARGIN = _RT_STATS['rtfuturesmargin']
_RT_ROLL_COSTS = _RT_STATS['rtrollcosts']
_RT_COMPOUNDED = _RT_STATS['rtcompounded']
(TF_PROFIT, TF_NET_PCT, TF_BARS, TF_BARS_HELD, TF_PRICE_IN, TF_PRICE_OUT, TF_QTY_IN, TF_QTY_OUT, TF_SIDE,
 TF_COMM_IN, TF_COMM_OUT, TF_DATE_IN, TF_DATE_OUT, TF_FRACTION, TF_MAE, TF_MFE, TF_REASON, TF_VALUE_IN, TF_VALUE_OUT, TF_ROLL_COSTS) = range(20)
_TF_CANONICAL = ("T.Profit", "T.NetPct", "T.Bars", "T.BarsHeld", "T.PriceIn", "T.PriceOut", "T.QtyIn",
                 "T.QtyOut", "T.Side", "T.CommIn", "T.CommOut", "T.DateIn", "T.DateOut", "T.Fraction",
                 "T.MAE", "T.MFE", "T.Reason", "T.ValueIn", "T.ValueOut", "T.RollCosts")
TS_SUM, TS_AVG, TS_MIN, TS_MAX, TS_STDDEV = range(5)
_TRADESTAT = {"tradestatsum": TS_SUM, "tradestatavg": TS_AVG, "tradestatmin": TS_MIN,
              "tradestatmax": TS_MAX, "tradestatstddev": TS_STDDEV}
V_TRADE = 28  # item row slots 8.. (W.ss_item)
_TF_CANONICAL_LOWER = {name.lower(): k for k, name in enumerate(_TF_CANONICAL)}
_TRADE_MODES = (0, 1, 2, 5, 6, 7)  # MODE_SETUP_SKIP, MODE_ENTRY_SKIP, MODE_EXIT_LEVEL: _eval_expr_fallback_ast
_TRADE_NAMES: dict[str, int] | None = None  # lower-cased alias -> TF_* (every alias: the trade item context)


def _trade_names() -> dict[str, int]:
    global _TRADE_NAMES
    if _TRADE_NAMES is None:
        from photontest.realtest_trade_aliases import FORMULA_TRADE_ALIASES

        canonical = {name.lower(): k for k, name in enumerate(_TF_CANONICAL)}
        names = {}
        for alias in FORMULA_TRADE_ALIASES:
            code = canonical[alias.canonical_name.lower()]
            for name in alias.aliases:
                names[str(name).lower()] = code
        assert len({a.canonical_name for a in FORMULA_TRADE_ALIASES}) == len(_TF_CANONICAL)
        _TRADE_NAMES = names
    return _TRADE_NAMES


# A window function over one matrix at the evaluating symbol, the period (offset for Ref) on the
# stack: arg = slot << 7 | short window has no value << 6 | boolean panel << 5 | population StdDev << 4 | SER_*
# (eval_scalar's scalar-context branches)
OP_SERIES = 60
(SER_HIGHEST, SER_LOWEST, SER_HIGH_BARS, SER_LOW_BARS, SER_SINCE_TRUE, SER_COUNT_TRUE, SER_TRUE_IN_ROW,
 SER_AVG, SER_STDDEV, SER_REF) = range(10)
# name -> (SER_*, the one-argument form's series or None when the call needs (series, n))
_SERIES = {
    "highest": (SER_HIGHEST, "H"), "hhv": (SER_HIGHEST, "H"), "lowest": (SER_LOWEST, "L"),
    "llv": (SER_LOWEST, "L"), "highestbars": (SER_HIGH_BARS, "H"), "sincehigh": (SER_HIGH_BARS, "H"),
    "lowestbars": (SER_LOW_BARS, "L"), "sincelow": (SER_LOW_BARS, "L"), "sincetrue": (SER_SINCE_TRUE, None),
    "barssince": (SER_SINCE_TRUE, None), "counttrue": (SER_COUNT_TRUE, None),
    "trueinrow": (SER_TRUE_IN_ROW, None), "avg": (SER_AVG, "C"), "sma": (SER_AVG, "C"), "ma": (SER_AVG, "C"),
    "stddev": (SER_STDDEV, "C"), "ref": (SER_REF, None),
}

_NATIVE_WINDOW_CODES = frozenset({SER_HIGHEST, SER_LOWEST, SER_HIGH_BARS, SER_LOW_BARS, SER_AVG, SER_STDDEV})

# Values of an Extern scope's members (OP_SCOPE_VAR arg = slot * 32 + code)
(SV_EQUITY, SV_CASH, SV_POS, SV_PEND, SV_LONG, SV_SHORT, SV_NET, SV_GROSS, SV_M2M, SV_ENTRIES,
 SV_EXITS, SV_WINS, SV_LOSSES, SV_WIN_PCT, SV_LOSS_PCT, SV_WIN_PCT_ALLOC, SV_LOSS_PCT_ALLOC,
 SV_BPY, SV_BPQ, SV_BPM, SV_BPW) = range(21)
# RES-7: a one-strategy scope's bars per period (the compiler rejects them on other scopes)
_SCOPE_BARS = {f"{prefix}{period}": code
               for period, code in (("year", SV_BPY), ("quarter", SV_BPQ), ("month", SV_BPM), ("week", SV_BPW))
               for prefix in ("strategybarsper", "strategy_bars_per_", "strat_bars_per_")}
_SCOPE_VARS = {
    "equity": SV_EQUITY, "s.equity": SV_EQUITY, "s.alloc": SV_EQUITY, "cash": SV_CASH, "s.cash": SV_CASH,
    "poscount": SV_POS, "pos_count": SV_POS, "s.positions": SV_POS,
    "pendingcount": SV_PEND, "pending_count": SV_PEND, "s.pending": SV_PEND,
    "longexp": SV_LONG, "long_exp": SV_LONG, "s.longexp": SV_LONG,
    "shortexp": SV_SHORT, "short_exp": SV_SHORT, "s.shortexp": SV_SHORT,
    "netexp": SV_NET, "net_exp": SV_NET, "s.netexp": SV_NET,
    "grossexp": SV_GROSS, "gross_exp": SV_GROSS, "s.grossexp": SV_GROSS,
    "strategym2m": SV_M2M, "strategy_m2m": SV_M2M, "s.m2m": SV_M2M,
    "strategyentries": SV_ENTRIES, "s.entries": SV_ENTRIES, "strategyexits": SV_EXITS, "s.exits": SV_EXITS,
    "strategywins": SV_WINS, "s.wins": SV_WINS, "strategylosses": SV_LOSSES, "s.losses": SV_LOSSES,
    "strategywinpct": SV_WIN_PCT, "s.winpct": SV_WIN_PCT, "strategylosspct": SV_LOSS_PCT,
    "s.losspct": SV_LOSS_PCT, "strategywinpctalloc": SV_WIN_PCT_ALLOC, "s.winpctalloc": SV_WIN_PCT_ALLOC,
    "strategylosspctalloc": SV_LOSS_PCT_ALLOC, "s.losspctalloc": SV_LOSS_PCT_ALLOC,
}

# Aggregate flags
AG_COMBINED, AG_SYMBOL, AG_SIDE_FF, AG_SCOPE = 1, 2, 4, 8  # AG_SCOPE: members of Extern slot arg >> 4

# Outer context variables (W.ss_outer)
V_NETEXP, V_LONGEXP, V_SHORTEXP, V_GROSSEXP, V_POSCOUNT, V_PENDCOUNT = range(6)
V_EQUITY, V_CASH, V_ORDERNETEXP, V_BARS_HELD, V_FILL_PRICE, V_POS_SHARES = range(6, 12)
# Which orders OrderSum counts (W.ss_outer[V_ORDER_SRC], 0 unless a caller sets it): the
# orders accepted earlier in the current allocator call (W.sched), the working orders
# (RES-5's setup, MaxSetups and SetupSkip passes, SEL-2), or the working orders without
# the evaluated (strategy, symbol) order (RES-5's Quantity, which sizes that order)
V_ORDER_SRC = 12
OS_SCHED, OS_WORKING, OS_WORKING_OTHER = 0.0, 1.0, 2.0
# Which setups SetupSum counts (W.ss_outer[V_SETUP_SRC]): the bar's entry signals, or in
# RealTest's live allocation the candidates the current call has reached (W.setup_mat,
# the loop's materialized setup mask)
V_SETUP_SRC = 13
SU_SIGNALS, SU_MATERIALIZED = 0.0, 1.0
# The candidate's order in RealTest's live allocation (W.ss_outer[V_CAND_SH], its shares; NaN
# without one): OrderSum counts it when its strategy is in the scope (native o10_count
# 1c26b1bd, o10_combined 004fb21f)
V_CAND_SH = 14
# 1 in RealTest's live allocation: a scheduled order (and the candidate) is priced at its order
# anchor (W.cpx, the price its reservation uses), decided before the fill bar's open
V_SCHED_ANCHOR = 15
# Aggregate item variables (W.ss_item[arg - 20])
V_SIDE, V_SHARES, V_FILLFRACTION, V_ITEM_BARS_HELD, V_ITEM_FILL_PRICE, V_ITEM_STRATNUM = range(20, 26)

MODE_SETUP_SKIP, MODE_ENTRY_SKIP, MODE_EXIT_LEVEL, MODE_GROUP_RULE, MODE_ENTRY_SETUP = 0, 1, 2, 3, 4
MODE_HELD_ROLL = 7  # held fields, with statistics from the completed formula row
# the modes whose loop route is _eval_expr_fallback_ast (per-symbol columns at the formula bar)
_SERIES_MODES = (MODE_SETUP_SKIP, MODE_ENTRY_SKIP, MODE_EXIT_LEVEL, 5, 6, MODE_HELD_ROLL)

_CONTEXT = {"netexp": V_NETEXP, "longexp": V_LONGEXP, "shortexp": V_SHORTEXP,
            "grossexp": V_GROSSEXP, "poscount": V_POSCOUNT, "pendingcount": V_PENDCOUNT,
            "equity": V_EQUITY, "cash": V_CASH}
_MODE_VARS = {
    MODE_SETUP_SKIP: {**_CONTEXT, "ordernetexp": V_ORDERNETEXP},
    MODE_ENTRY_SKIP: {**_CONTEXT, "bars_held": V_BARS_HELD, "barsheld": V_BARS_HELD,
                      "fill_price": V_FILL_PRICE, "fillprice": V_FILL_PRICE},
    MODE_GROUP_RULE: {"s.positions": V_POSCOUNT, "poscount": V_POSCOUNT},
    # runtime entry setups: no runtime variable at top level (the field contract)
    MODE_ENTRY_SETUP: {},
    MODE_EXIT_LEVEL: {**_CONTEXT, "bars_held": V_BARS_HELD, "barsheld": V_BARS_HELD,
                      "fill_price": V_FILL_PRICE, "fillprice": V_FILL_PRICE,
                      "shares": V_POS_SHARES, "position_shares": V_POS_SHARES},
}
_MODE_VARS[5] = _MODE_VARS[MODE_EXIT_LEVEL]
_MODE_VARS[6] = _MODE_VARS[MODE_EXIT_LEVEL]
_MODE_VARS[MODE_HELD_ROLL] = _MODE_VARS[MODE_EXIT_LEVEL]

_ITEM_VARS = {"side": V_SIDE, "shares": V_SHARES, "position_shares": V_SHARES,
              "fillfraction": V_FILLFRACTION, "fill_fraction": V_FILLFRACTION,
              "bars_held": V_ITEM_BARS_HELD, "barsheld": V_ITEM_BARS_HELD,
              "fill_price": V_ITEM_FILL_PRICE, "fillprice": V_ITEM_FILL_PRICE,
              "stratnum": V_ITEM_STRATNUM}
_BINOPS = {"+": OP_ADD, "-": OP_SUB, "*": OP_MUL, "/": OP_DIV, "%": OP_MOD, "MOD": OP_RT_MOD,
           "&": OP_AND, "|": OP_OR}
_CMPOPS = {">": OP_GT, "<": OP_LT, ">=": OP_GE, "<=": OP_LE, "==": OP_EQ, "!=": OP_NE}
_UNARY = {"sqrt": OP_SQRT, "log": OP_LOG, "abs": OP_ABS}
_SPECIAL = {"nan": math.nan, "inf": math.inf, "true": 1.0, "false": 0.0}
MAX_STACK = 240


class Unsupported(ValueError):
    """The expression is outside the core's bytecode; keep the run on the loop."""


_ALIASES: frozenset[str] | None = None


def runtime_alias_names() -> frozenset[str]:
    """Lower-cased names the loop's scalar context defines itself (they win over matrices)."""
    global _ALIASES
    if _ALIASES is None:
        from photontest.engine import driver_runtime as rt

        base_params = inspect.signature(rt.build_runtime_expression_base_data).parameters
        base = rt.build_runtime_expression_base_data(**{
            name: 0.0 for name, p in base_params.items()
            if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty
        })
        symbol = rt.build_runtime_symbol_context_data(
            base_data={}, symbol_scalars={}, bars_held=0.0, fill_price=0.0, position_shares=0.0,
            side=0.0, symbol_index=0, is_exit=0.0,
        )
        trade = rt.build_runtime_trade_context_data(base_data={}, trade_record={})
        _ALIASES = frozenset(str(key).lower() for data in (base, symbol, trade) for key in data)
    return _ALIASES


class ExprTable:
    """Matrices and Extern scopes shared by every compiled expression of a program."""

    def __init__(self, mats: dict[str, Any], d: int, n: int, strategies_by_name: dict[str, int],
                 groups_by_name: dict[str, int], group_members: np.ndarray, s: int) -> None:
        self.mats = mats or {}
        self.d, self.n, self.s = d, n, s
        self.by_lower: dict[str, list[str]] = {}
        for key in self.mats:
            self.by_lower.setdefault(str(key).lower(), []).append(str(key))
        self.strategies = {str(k).lower(): int(v) for k, v in (strategies_by_name or {}).items()}
        self.groups = {str(k).lower(): int(v) for k, v in (groups_by_name or {}).items()}
        self.group_members = group_members
        self.bools: list[np.ndarray] = []
        self.vals: list[np.ndarray] = []
        self.maps: list[np.ndarray] = []
        self.index: dict[tuple[str, str], int] = {}
        self.scope_ptr: list[int] = [0]
        self.scope_mem: list[int] = []
        self.scope_comb: list[bool] = []
        self.scope_index: dict[str, int] = {}
        self.scope_names: list[str] = []
        # the run keeps the statistics ring (driver.py rt_stat_lag_on): S.DDPct[k] and StdDev(S.NetPct, n)
        self.stat_lag = False
        self._arange = np.zeros(0, np.int64)
        # the runtime context's use_available_bars (rt_library_use_available_bars, else
        # use_available_bars), read by an imported MA (rt_ma)
        self.use_available_bars = False

    def matrix(self, name: str) -> tuple[str, int]:
        """('bool' | 'val', index) for a matrix variable, or Unsupported."""
        keys = self.by_lower.get(name.lower(), [])
        # spellings that differ only in case and hold the same array are one matrix (the
        # library binds CanTrade and cantrade to one object); different arrays are ambiguous
        if not keys or any(self.mats[k] is not self.mats[keys[0]] for k in keys[1:]):
            raise Unsupported(f"variable {name!r}")
        key = keys[0]
        value = self.mats[key]
        if isinstance(value, ClockRows):
            rows = np.asarray(value.bar_to_row, dtype=np.int64)
            values = np.asarray(value.values)
            if (rows.shape != (self.d,) or values.ndim != 2 or values.shape[1] != self.n
                    or (rows.size and (rows.min() < 0 or rows.max() >= values.shape[0]))):
                raise Unsupported(f"clock matrix {name!r} shape")
            return self._val(key, np.ascontiguousarray(values, dtype=np.float64), rows)
        if not isinstance(value, np.ndarray) or value.shape != (self.d, self.n):
            raise Unsupported(f"matrix {name!r} shape")
        if value.dtype == np.bool_:
            slot = self.index.get(("bool", key))
            if slot is None:
                slot = self.index[("bool", key)] = len(self.bools)
                self.bools.append(np.ascontiguousarray(value))
            return "bool", slot
        if value.dtype.kind not in "fiu":
            raise Unsupported(f"matrix {name!r} dtype")
        return self._val(key, np.ascontiguousarray(value, dtype=np.float64), self._arange)

    def rt_ma(self, name: str, period: float) -> int:
        """Value slot of the imported MA(name, period) as eval_scalar's runtime context computes
        it (apply_post_process over each symbol's series, its physical bars from C, the
        context's use_available_bars), at every bar; a non-finite value reads NaN."""
        from photontest.engine.indicator_registry import apply_post_process

        keys = [self.by_lower.get(x.lower(), []) for x in (name, "C")]
        values = [self.mats[k[0]] if k and all(self.mats[x] is self.mats[k[0]] for x in k) else None
                  for k in keys]
        if any(not isinstance(v, np.ndarray) or v.shape != (self.d, self.n) or v.dtype.kind not in "biuf"
               for v in values):
            raise Unsupported(f"rt_ma operand {name!r}")
        key = f"rt_ma\x00{keys[0][0]}\x00{period!r}\x00{self.use_available_bars}"
        slot = self.index.get(("val", key))
        if slot is not None:
            return slot
        try:
            out = apply_post_process("rt_ma", np.asarray(values[0], dtype=np.float64), period,
                                     np.asarray(values[1], dtype=np.float64), dtype=np.float64,
                                     use_available_bars=self.use_available_bars)
        except ValueError as exc:  # the loop raises ExpressionError on the same input
            raise Unsupported(f"rt_ma: {exc}") from exc
        out = np.where(np.isfinite(out), out, np.nan)
        return self._val(key, np.ascontiguousarray(out, dtype=np.float64), self._arange)[1]

    def _val(self, key: str, values: np.ndarray, rows: np.ndarray) -> tuple[str, int]:
        slot = self.index.get(("val", key))
        if slot is None:
            slot = self.index[("val", key)] = len(self.vals)
            self.vals.append(values)
            self.maps.append(rows)
        return "val", slot

    def rank_offset_operand(self, node: FuncCall) -> int:
        """Prepare PercentRankN's static input with the loop's float64 scalar arithmetic.

        BarContext.get_offset evaluates this call at the historical formula bar;
        its postprocessor computes the same full series independently of that bar.
        Keep runtime/scoped operands out of this matrix preparation.
        """
        from photontest.engine.indicator_registry import apply_post_process, postprocess_signature
        from photontest.expr_eval import BarContext, _eval_expr_over_scalar_bars

        sig = postprocess_signature(node.name.lower(), node.args)
        if sig is None or any(param is None or isinstance(param, (Variable, FuncCall)) for param in sig[1][:2]):
            raise Unsupported("rank offset parameters")
        inner, params = sig
        names = {"C"}  # Rank windows follow physical Close bars, independently of operand NaNs.
        aliases = runtime_alias_names()
        for part in walk(inner):
            if not isinstance(part, (Number, Variable, BinOp, Compare, UnaryOp)):
                raise Unsupported("rank offset input")
            if isinstance(part, Variable):
                if part.name.lower() in aliases or part.name.lower() in _RT_STATS:
                    raise Unsupported("rank offset runtime input")
                names.add(part.name)
        arrays = {}
        for name in names:
            kind, slot = self.matrix(name)
            values = self.bools[slot] if kind == "bool" else self.vals[slot]
            rows = self._arange if kind == "bool" else self.maps[slot]
            arrays[name] = np.asarray(values[rows] if rows.size else values, dtype=np.float64)
        key = f"rank_offset\x00{node!r}"
        cached = self.index.get(("val", key))
        if cached is not None:
            return cached
        out = np.empty((self.d, self.n), dtype=np.float64)
        for j in range(self.n):
            context = BarContext(data={}, data_arrays={name: values[:, j] for name, values in arrays.items()}, bar=0)
            inner_values = _eval_expr_over_scalar_bars(inner, context)
            try:
                values = apply_post_process(node.name.lower(), inner_values, *params[:2],
                                            arrays["C"][:, j:j + 1], dtype=np.float64,
                                            use_available_bars=True)
            except ValueError as exc:
                raise Unsupported(f"rank offset: {exc}") from exc
            out[:, j] = np.where(np.isfinite(values[:, 0]), values[:, 0], np.nan)
        return self._val(key, out, self._arange)[1]

    def window(self, node: FuncCall) -> int:
        """Value slot of a RealTest window (rt_inline_* / rt_stored_* EMA, ATR, RSI, ADX) over matrix
        data, as eval_scalar computes it at every formula bar: the inner series and every series
        parameter over the symbol's whole column (_eval_expr_over_scalar_bars), then
        apply_post_process; a non-finite value reads NaN."""
        from photontest.engine.indicator_registry import apply_post_process, postprocess_signature
        from photontest.expr_eval import BarContext, _eval_expr_over_scalar_bars

        name = node.name.lower()
        sig = postprocess_signature(name, node.args)
        if sig is None or any(param is None for param in sig[1]):
            raise Unsupported(f"function {node.name!r} form")
        inner, params = sig
        aliases = runtime_alias_names()
        names = {"C"}  # the loop's column views always hold the bars (the series length)
        for series in (inner, *(param for param in params if isinstance(param, Expr))):
            for part in walk(series):
                if not isinstance(part, (Number, Variable, BinOp, Compare, UnaryOp)):
                    raise Unsupported(f"function {node.name!r} input")
                if isinstance(part, Variable):
                    if part.name.lower() in aliases or part.name.lower() in _RT_STATS \
                            or part.name.lower() in _SPECIAL:
                        raise Unsupported(f"function {node.name!r} runtime input")
                    names.add(part.name)
        key = f"window\x00{node!r}"
        cached = self.index.get(("val", key))
        if cached is not None:
            return cached
        arrays = {}
        for series_name in names:
            kind, slot = self.matrix(series_name)
            values = self.bools[slot] if kind == "bool" else self.vals[slot]
            rows = self._arange if kind == "bool" else self.maps[slot]
            arrays[series_name] = np.asarray(values[rows] if rows.size else values, dtype=np.float64)
        out = np.empty((self.d, self.n), dtype=np.float64)
        for j in range(self.n):
            context = BarContext(data={}, data_arrays={k: v[:, j] for k, v in arrays.items()}, bar=0)

            def column(series):  # a bare matrix name reads its column as the per-bar loop would
                return (arrays[series.name][:, j:j + 1].copy() if isinstance(series, Variable)
                        else _eval_expr_over_scalar_bars(series, context))

            resolved = tuple(column(param) if isinstance(param, Expr) else param for param in params)
            try:
                values = apply_post_process(name, column(inner), *resolved, dtype=np.float64,
                                            use_available_bars=True)
            except ValueError as exc:  # the loop raises ExpressionError on the same input
                raise Unsupported(f"function {node.name!r}: {exc}") from exc
            out[:, j] = np.where(np.isfinite(values[:, 0]), values[:, 0], np.nan)
        return self._val(key, out, self._arange)[1]

    def scope(self, ref: str) -> int:
        clean = ref.lstrip("@").lower()
        slot = self.scope_index.get(clean)
        if slot is not None:
            return slot
        if clean == "combined":
            members = list(range(self.s))
        elif clean in self.strategies:
            members = [self.strategies[clean]]
        elif clean in self.groups:
            members = [int(m) for m in np.flatnonzero(self.group_members[self.groups[clean]])]
        else:
            raise Unsupported(f"Extern scope {ref!r}")
        slot = self.scope_index[clean] = len(self.scope_ptr) - 1
        self.scope_comb.append(clean == "combined")
        self.scope_names.append(clean)
        self.scope_mem.extend(members)
        self.scope_ptr.append(len(self.scope_mem))
        return slot


_LAGGED_SLOTS: dict[str, int] | None = None


def _lagged_slots() -> dict[str, int]:
    """strategy_numbers.LAGGED_STATISTICS -> the statistic's slot (driver_runtime.RT_STAT_SLOTS)."""
    global _LAGGED_SLOTS
    if _LAGGED_SLOTS is None:
        from photontest.engine.driver_runtime import RT_STAT_SLOTS
        from photontest.engine.strategy_numbers import LAGGED_STATISTICS

        slots = {name.lower(): slot for name, slot in RT_STAT_SLOTS.items()}
        # the statistic series (S.Equity[k], S.Alloc[k]) are not in the bar core's ring: refused (offset below)
        _LAGGED_SLOTS = {name: slots[name] for name in LAGGED_STATISTICS if name in slots}
    return _LAGGED_SLOTS


def _const_value(node) -> float | None:
    """The value of a subtree without variables or aggregates (eval_scalar rules), else None."""
    if isinstance(node, Number):
        return float(node.value)
    if isinstance(node, Variable):
        return _SPECIAL.get(node.name.lower())
    if isinstance(node, BinOp) and node.op in _BINOPS:
        a, b = _const_value(node.left), _const_value(node.right)
        return None if a is None or b is None else _py_binary(_BINOPS[node.op], a, b)
    if isinstance(node, Compare):
        a, b = _const_value(node.left), _const_value(node.right)
        return None if a is None or b is None else _py_binary(_CMPOPS[node.op], a, b)
    if isinstance(node, UnaryOp):
        a = _const_value(node.operand)
        if a is None:
            return None
        if node.op == "-":
            return -a
        if node.op == "~":
            return logical_not(a)
    return None


def _py_binary(op: int, a: float, b: float) -> float:
    if op == OP_ADD:
        return a + b
    if op == OP_SUB:
        return a - b
    if op == OP_MUL:
        return a * b
    if op == OP_DIV:
        return divide_values(a, b)
    if op == OP_MOD:
        return math.nan if b == 0.0 else a % b
    if op == OP_RT_MOD:
        return remainder_values(a, b)
    if op == OP_AND:
        return logical_and(a, b)
    if op == OP_OR:
        return logical_or(a, b)
    return float(compare_values(op - OP_GT, a, b))


class _Builder:
    def __init__(self, table: ExprTable, mode: int, setupsum: bool = False, trades: bool = False) -> None:
        self.code: list[int] = []
        self.consts: list[float] = []
        self.table = table
        self.mode = mode
        self.vars = _MODE_VARS[mode]
        self.aliases = runtime_alias_names()
        self.depth = 0
        self.max_depth = 0
        self.uses_context = False
        self.scope: tuple[int, int] | None = None  # (slot, aggregate flags) inside Extern(@x, E)
        self.trade_item = False  # inside a TradeStat value (the closed trade's context)
        self.setupsum = setupsum  # SetupSum is allowed (the caller sets its source)
        self.trades = trades or mode in _TRADE_MODES  # the closed-trade context (T.*, TradeStat*)

    def emit(self, op: int, arg: int = 0, pushed: int = 0) -> None:
        self.code.extend((op, arg))
        self.depth += pushed
        self.max_depth = max(self.max_depth, self.depth)

    def const(self, value: float) -> None:
        self.consts.append(float(value))
        self.emit(OP_CONST, len(self.consts) - 1, 1)

    def build(self, node, *, item: bool, combined: bool = False) -> None:
        value = _const_value(node)
        if value is not None:
            self.const(value)
            return
        if isinstance(node, Variable):
            self.variable(node.name, item=item)
        elif isinstance(node, BinOp):
            if node.op not in _BINOPS:
                raise Unsupported(f"operator {node.op!r}")
            self.build(node.left, item=item, combined=combined)
            # Aggregate item expressions cannot contain Assert; only the outer
            # program needs branching to suppress an unselected RHS effect.
            jump = None
            if not item and node.op in {"&", "|"}:
                jump = len(self.code)
                self.emit(OP_AND_SKIP if node.op == "&" else OP_OR_SKIP)
            self.build(node.right, item=item, combined=combined)
            self.emit(_BINOPS[node.op], 0, -1)
            if jump is not None:
                self.code[jump + 1] = len(self.code)
        elif isinstance(node, Compare):
            self.build(node.left, item=item, combined=combined)
            self.build(node.right, item=item, combined=combined)
            self.emit(_CMPOPS[node.op], 0, -1)
        elif isinstance(node, UnaryOp):
            self.build(node.operand, item=item, combined=combined)
            if node.op == "-":
                self.emit(OP_NEG)
            elif node.op == "~":
                self.emit(OP_NOT)
            else:
                raise Unsupported(f"unary {node.op!r}")
        elif isinstance(node, Offset):
            self.offset(node, item=item)
        elif isinstance(node, FuncCall):
            self.func(node, item=item, combined=combined)
        else:
            raise Unsupported(type(node).__name__)

    def variable(self, name: str, *, item: bool) -> None:
        lowered = name.lower()
        if not item and self.scope is None and self.mode in (5, 6) and lowered == "category":
            self.emit(OP_CATEGORY, 0, 1)
            return
        if lowered in {'prevexitstop', 'prevexitlimit'}:
            if item or self.scope is not None:
                raise Unsupported('scoped previous exit levels are not native-settled')
            self.emit(OP_PREVIOUS_EXIT, int(lowered == 'prevexitstop'), 1)
            return
        if not item and self.scope is None and self.mode in (MODE_EXIT_LEVEL, 5, 6, MODE_HELD_ROLL) and lowered in {'exitnum', 'exit_num'}:
            self.emit(OP_EXIT_NUM, 1 if self.mode == 6 else 0, 1)
            return
        if not item and lowered in _RT_STATS:
            if self.mode == MODE_GROUP_RULE:
                raise Unsupported("RealTest statistics require a strategy-field runtime context")
            slot = self.scope[0]+1 if self.scope is not None else 0
            self.emit(OP_HELD_ROLL_STAT if self.mode == MODE_HELD_ROLL else OP_RT_STAT,
                      (slot << 7) | (64 if self.mode in (MODE_EXIT_LEVEL, 6) else 0) | _RT_STATS[lowered], 1)
            return
        if not item and self.scope is None and lowered in {'entrydate', 'rtbardate'}:
            if self.mode == MODE_GROUP_RULE:
                raise Unsupported("RealTest calendar reads require a strategy-field runtime context")
            self.emit(OP_ENTRY_DATE, 1 if lowered == 'rtbardate' else 0, 1)
            return
        if self.trade_item:
            # the trade context (every alias of the record); other names are not modelled
            code = _trade_names().get(lowered)
            if code is None:
                raise Unsupported(f"TradeStat variable {name!r}")
            self.emit(OP_VAR, V_TRADE + code, 1)
            return
        if not item and self.scope is None and self.trades \
                and lowered in {c.lower() for c in _TF_CANONICAL}:
            # the slot's last closed trade (canonical names only in the outer context)
            if self.mode in (5, 6):
                self.const(0.0)
            else:
                self.emit(OP_TRADE_VAR, _TF_CANONICAL_LOWER[lowered], 1)
            return
        if item:
            if lowered in _ITEM_VARS:
                self.emit(OP_VAR, _ITEM_VARS[lowered], 1)
                return
            # a data column at the position's (order's) symbol and the formula bar; the item
            # context's other runtime names (the outer ones, This()) are not modelled
            if lowered in self.aliases or lowered in self.vars or lowered in _SCOPE_VARS:
                raise Unsupported(f"aggregate variable {name!r}")
            kind, slot = self.table.matrix(name)
            self.emit(OP_LOOKUP if kind == "bool" else OP_MATVAL, slot, 1)
            return
        if self.scope is not None:
            # inside Extern(@x, E): the members' shares at the symbol and their account
            # values; other runtime names are the evaluating strategy's (not modelled)
            slot = self.scope[0]
            if lowered in ("shares", "position_shares"):
                self.emit(OP_EXTERN_SH, slot, 1)
                return
            if lowered in _SCOPE_VARS and not self.table.by_lower.get(lowered):
                self.emit(OP_SCOPE_VAR, slot * 32 + _SCOPE_VARS[lowered], 1)
                return
            if (lowered in _SCOPE_BARS and not self.table.by_lower.get(lowered)
                    and not self.table.scope_comb[slot]
                    and self.table.scope_ptr[slot + 1] - self.table.scope_ptr[slot] == 1):
                self.emit(OP_SCOPE_VAR, slot * 32 + _SCOPE_BARS[lowered], 1)
                return
            if lowered in self.aliases or lowered in _ITEM_VARS or lowered in _SCOPE_VARS:
                raise Unsupported(f"scoped variable {name!r}")
            kind, mslot = self.table.matrix(name)
            self.emit(OP_LOOKUP if kind == "bool" else OP_MATVAL, mslot, 1)
            return
        is_alias = lowered in self.aliases or lowered in _ITEM_VARS or lowered in self.vars
        if is_alias:
            if lowered not in self.vars or self.table.by_lower.get(lowered):
                raise Unsupported(f"variable {name!r}")
            slot = self.vars[lowered]
            if slot in (V_NETEXP, V_LONGEXP, V_SHORTEXP, V_GROSSEXP, V_EQUITY):
                self.uses_context = True
            self.emit(OP_VAR, slot, 1)
            return
        kind, slot = self.table.matrix(name)
        self.emit(OP_LOOKUP if kind == "bool" else OP_MATVAL, slot, 1)

    def offset(self, node: Offset, *, item: bool) -> None:
        if item:
            raise Unsupported("offset operand")
        if isinstance(node.expr, Variable) and node.expr.name.lower() == 'rtfuturesmargin':
            count = node.n
            if isinstance(count, Number) and not (float(count.value) >= 0.0 and float(count.value).is_integer()):
                raise Unsupported("offset count")
            self.build(count, item=False)
            slot = self.scope[0]+1 if self.scope is not None else 0
            self.emit(OP_FUTURES_MARGIN_HISTORY, (slot << 7) | _RT_FUTURES_MARGIN, 0)
            return
        from photontest.engine.strategy_numbers import STATISTIC_SERIES
        if isinstance(node.expr, Variable) and node.expr.name.lower() in STATISTIC_SERIES:
            raise Unsupported("statistic series offset")  # the loop's ring keeps them (driver.py rt_stat_width)
        if isinstance(node.expr, Variable) and node.expr.name.lower() in _lagged_slots():
            # BarContext.get_offset: the scope's statistic as settled k bars before the bar traded
            count = _const_value(node.n)
            if not (self.table.stat_lag and count is not None and count == int(count) and 1 <= count <= 100000
                    and self.mode not in (MODE_GROUP_RULE, MODE_HELD_ROLL)):
                raise Unsupported("statistic offset form")
            slot = self.scope[0] + 1 if self.scope is not None else 0
            self.emit(OP_RT_STAT_LAG, (slot << 24) | (int(count) << 4) | _lagged_slots()[node.expr.name.lower()], 1)
            return
        if isinstance(node.expr, Variable) and node.expr.name.lower() not in self.aliases:
            kind, slot = self.table.matrix(node.expr.name)
        elif (self.mode == MODE_ENTRY_SETUP and self.scope is None and isinstance(node.expr, FuncCall)
              and node.expr.name.lower() == "rt_percentrankn"):
            kind, slot = "val", self.table.rank_offset_operand(node.expr)
        else:
            raise Unsupported("offset operand")
        if kind != "val":
            raise Unsupported("offset of a boolean panel")
        count = node.n
        if isinstance(count, Number):
            if not (float(count.value) >= 0.0 and float(count.value).is_integer()):
                raise Unsupported("offset count")
            self.const(float(count.value))
            self.emit(OP_OFFSET, slot, 0)
            return
        # any count: eval_scalar's int(count) at run time (a non-finite count reads NaN; the loop
        # raises on a negative one and the kernel stops, see run)
        self.build(count, item=False)
        self.emit(OP_OFFSET, slot | (1 << 40), 0)

    def func(self, node: FuncCall, *, item: bool, combined: bool) -> None:
        name = node.name.lower()
        args = node.args
        if name == 'rt_days' and len(args) == 2 and not item:
            self.build(args[0], item=False)
            self.build(args[1], item=False)
            self.emit(OP_CALENDAR_DAYS, 0, -1)
            return
        if name == "rt_assert":
            if item:
                raise Unsupported("Assert in aggregate item")
            self.build(args[0], item=item, combined=combined)
            self.emit(OP_ASSERT)
            return
        if name == "rt_assert_if":
            if item:
                raise Unsupported("Assert branch in aggregate item")
            self.build(args[0], item=item, combined=combined)
            false_jump = len(self.code)
            self.emit(OP_JUMP_FALSE, 0, -1)
            base = self.depth
            self.build(args[1], item=item, combined=combined)
            end_jump = len(self.code)
            self.emit(OP_JUMP)
            self.code[false_jump + 1] = len(self.code)
            self.depth = base
            self.build(args[2], item=item, combined=combined)
            self.code[end_jump + 1] = len(self.code)
            return
        if name in {"nz", "nonan"} and len(args) in (1, 2) and not item:
            # x unless x is missing: compare_values makes x != x missing exactly when x is
            # missing, and OP_JUMP_FALSE reads a missing condition as true (_truthy).
            self.build(args[0], item=item, combined=combined)
            self.build(args[0], item=item, combined=combined)
            self.emit(OP_NE, 0, -1)
            value_jump = len(self.code)
            self.emit(OP_JUMP_FALSE, 0, -1)
            base = self.depth
            if len(args) == 2:
                self.build(args[1], item=item, combined=combined)
            else:
                self.const(0.0)
            end_jump = len(self.code)
            self.emit(OP_JUMP)
            self.code[value_jump + 1] = len(self.code)
            self.depth = base
            self.build(args[0], item=item, combined=combined)
            self.code[end_jump + 1] = len(self.code)
            return
        if name == "stddev" and len(args) == 2 and isinstance(args[0], Variable) \
                and args[0].name.lower() == "rtnetpct":
            from photontest.engine.strategy_numbers import netpct_stddev_bars

            if item or self.trade_item or not self.table.stat_lag \
                    or self.mode in (MODE_GROUP_RULE, MODE_HELD_ROLL):
                raise Unsupported("StdDev(S.NetPct, n) form")
            try:
                bars = netpct_stddev_bars(node)
            except ValueError as exc:  # the loop's compiler refuses it first
                raise Unsupported(str(exc)) from exc
            slot = self.scope[0] + 1 if self.scope is not None else 0
            self.emit(OP_NETPCT_STD, (slot << 24) | bars, 1)
            return
        if name in _SERIES:
            self.series(node, name, item=item, combined=combined)
            return
        if name in REALTEST_WINDOW_FUNCTIONS:
            if item or self.scope is not None or self.mode == MODE_GROUP_RULE:
                raise Unsupported(f"function {node.name!r}")
            self.emit(OP_MATVAL, self.table.window(node), 1)
            return
        if name == "rt_ma":
            # eval_scalar's post-process form over the symbol's whole series, read at the bar
            period = _const_value(args[1]) if len(args) == 2 else None
            if item or self.scope is not None or period is None or not isinstance(args[0], Variable):
                raise Unsupported(f"function {node.name!r}")
            self.emit(OP_MATVAL, self.table.rt_ma(args[0].name, period), 1)
            return
        if name in _TRADESTAT:
            self.tradestat(node, name, item=item)
            return
        if name in ("positionsum", "ordersum") or (name == "setupsum" and self.setupsum):
            if item:
                raise Unsupported("nested aggregate")
            self.aggregate(node, combined=combined, scope=self.scope[1] if self.scope is not None else 0)
            return
        if name == "extern":
            if item or combined or self.scope is not None or len(args) != 2 \
                    or not isinstance(args[0], Variable) or not args[0].name.startswith("@"):
                raise Unsupported("Extern form")
            ref = args[0].name
            inner = args[1]
            if isinstance(inner, Variable) and inner.name.lower() in ("shares", "position_shares"):
                self.emit(OP_EXTERN_SH, self.table.scope(ref), 1)
                return
            if _is_shares_zero(inner):
                # the flat gate Extern(@x, Shares == 0): the members' shares at the symbol
                self.emit(OP_EXTERN_SH, self.table.scope(ref), 1)
                self.const(0.0)
                self.emit(OP_EQ, 0, -1)
                return
            combined_ref = ref.lstrip("@").lower() == "combined"
            # a multi-strategy StatsGroup's equity statistics are its own (P.EXT_GROUP, the loop's
            # rt_group_statistics); its other statistics add up its members'
            rt_variables = [n for n in walk(inner) if isinstance(n, Variable)]
            rt_only = bool(rt_variables) and all(n.name.lower() in _RT_STATS for n in rt_variables)
            if self.mode in (MODE_ENTRY_SETUP, MODE_ENTRY_SKIP, MODE_SETUP_SKIP, MODE_HELD_ROLL) or rt_only:
                # the loop's _eval_scope_extern: E over the members' aggregates and values
                slot = self.table.scope(ref)
                self.scope = (slot, AG_COMBINED if combined_ref else AG_SCOPE | (slot << 4))
                try:
                    self.build(inner, item=False)
                finally:
                    self.scope = None
            elif combined_ref:
                self.combined_scope(inner, AG_COMBINED)
            else:
                raise Unsupported("Extern scope expression")
            return
        if name in _UNARY and len(args) == 1:
            self.build(args[0], item=item, combined=combined)
            self.emit(_UNARY[name])
        elif name == "round" and len(args) == 1:
            self.build(args[0], item=item, combined=combined)
            self.emit(OP_ROUND0)
        elif node.name == "isnan" and len(args) == 1:
            # BarContext.call_func looks the name up as written: other spellings raise in the loop
            self.build(args[0], item=item, combined=combined)
            self.emit(OP_ISNAN)
        elif node.name == "rt_round" and 1 <= len(args) <= 3:
            for arg in args:
                self.build(arg, item=item, combined=combined)
            self.emit(OP_RT_ROUND, len(args), 1 - len(args))
        elif name in ("min", "max", "rt_min", "rt_max") and args:
            for arg in args:
                self.build(arg, item=item, combined=combined)
            opcode = {"min": OP_MIN, "max": OP_MAX, "rt_min": OP_RT_MIN, "rt_max": OP_RT_MAX}[name]
            self.emit(opcode, len(args), 1 - len(args))
        elif name in ("if", "iif") and len(args) == 3:
            condition = _const_value(args[0])
            if condition is not None:
                # A constant condition picks its branch at build time (exact: the
                # dropped branch cannot raise and has no side effects).
                if condition != condition:  # if_value: a missing condition is missing
                    self.const(math.nan)
                    return
                self.build(args[1] if condition != 0.0 else args[2], item=item, combined=combined)
                return
            for arg in args:
                self.build(arg, item=item, combined=combined)
            self.emit(OP_IF, 0, -2)
        elif name == "not" and len(args) == 1:
            self.build(args[0], item=item, combined=combined)
            self.emit(OP_NOT)
        else:
            raise Unsupported(f"function {node.name!r}")

    def series(self, node: FuncCall, name: str, *, item: bool, combined: bool) -> None:
        """A window function of eval_scalar's scalar context (a period that may read runtime
        values, e.g. Highest(H, BarsHeld + 1)): the series is a matrix column at the symbol."""
        from photontest.engine.indicator_registry import postprocess_signature

        args = tuple(node.args)
        if item or self.scope is not None or self.mode not in _SERIES_MODES:
            raise Unsupported(f"function {node.name!r}")
        low = "sincetrue" if name == "barssince" else name
        if postprocess_signature(low, args) is not None:
            raise Unsupported(f"function {node.name!r} post-process form")  # evaluated over all bars
        code, default = _SERIES[name]
        if len(args) == 1 and default is not None:
            series, period = default, args[0]
        elif len(args) == 2 and isinstance(args[0], Variable):
            series, period = args[0].name, args[1]
        else:
            raise Unsupported(f"function {node.name!r} form")  # the loop raises or takes the condition form
        kind, slot = self.table.matrix(series)
        self.build(period, item=item, combined=combined)
        # the native rule of a runtime count (expr_eval._runtime_window_is_short); the flag is the loop's BarContext's
        runtime = window_count_is_runtime(period) and code in _NATIVE_WINDOW_CODES
        strict = runtime and not self.table.use_available_bars
        self.emit(OP_SERIES, (slot << 7) | (int(strict) << 6) | ((1 if kind == "bool" else 0) << 5)
                  | (int(runtime) << 4) | code, 0)

    def tradestat(self, node: FuncCall, name: str, *, item: bool) -> None:
        """TradeStat*(value[, count]) over the strategy's closed trades (_eval_tradestat); the
        symbol filter form is not modelled."""
        args = tuple(node.args)
        if item or self.trade_item or self.scope is not None or not self.trades \
                or not 1 <= len(args) <= 2:
            raise Unsupported(f"function {node.name!r}")
        has_count = len(args) == 2
        if has_count:
            self.build(args[1], item=False)
        self.emit(OP_TRADESTAT, _TRADESTAT[name] | (8 if has_count else 0), -1 if has_count else 0)
        base = self.depth
        self.trade_item = True
        try:
            self.build(args[0], item=True)
        finally:
            self.trade_item = False
        self.emit(OP_END, 0, 0)
        self.depth = base + 1
        self.max_depth = max(self.max_depth, self.depth)

    def combined_scope(self, node, scope: int) -> None:
        """Extern(@scope, E): E is arithmetic over aggregates, all scoped to the Extern's
        members (``scope``: AG_COMBINED, or AG_SCOPE with the slot; @combined is every
        real strategy for a real one, see ``run``)."""
        value = _const_value(node)
        if value is not None:
            self.const(value)
        elif isinstance(node, FuncCall) and (node.name.lower() in ("positionsum", "ordersum")
                                             or (node.name.lower() == "setupsum" and self.setupsum)):
            self.aggregate(node, scope=scope)
        elif isinstance(node, BinOp) and node.op in ("+", "-", "*", "/"):
            self.combined_scope(node.left, scope)
            self.combined_scope(node.right, scope)
            self.emit(_BINOPS[node.op], 0, -1)
        elif isinstance(node, Compare):
            self.combined_scope(node.left, scope)
            self.combined_scope(node.right, scope)
            self.emit(_CMPOPS[node.op], 0, -1)
        elif isinstance(node, UnaryOp) and node.op == "-":
            self.combined_scope(node.operand, scope)
            self.emit(OP_NEG)
        else:
            raise Unsupported("Extern scope expression")

    def aggregate(self, node: FuncCall, *, combined: bool = False, scope: int = 0) -> None:
        name = node.name.lower()
        args = list(node.args)
        flags = scope | (AG_COMBINED if combined else 0)
        if args and isinstance(args[-1], Variable) and args[-1].name.lower() == "symbol" \
                and len(args) == 2:
            flags |= AG_SYMBOL
            args = args[:1]
        if name == "positionsum" and len(args) != 1:
            raise Unsupported("PositionSum arity")
        if name == "ordersum" and len(args) > 1:
            raise Unsupported("OrderSum arity")
        if name == "setupsum" and len(args) != 1:
            raise Unsupported("SetupSum arity")
        item = args[0] if args else Number(1.0)
        if name == "ordersum" and isinstance(item, BinOp) and item.op == "*":
            names = {getattr(item.left, "name", "").lower(), getattr(item.right, "name", "").lower()}
            if (isinstance(item.left, Variable) and isinstance(item.right, Variable)
                    and "side" in names and names & {"fillfraction", "fill_fraction"}):
                flags |= AG_SIDE_FF
        self.emit({"positionsum": OP_POSSUM, "ordersum": OP_ORDERSUM, "setupsum": OP_SETUPSUM}[name], flags, 0)
        base = self.depth
        self.build(item, item=True)
        self.emit(OP_END, 0, 0)
        self.depth = base + 1
        self.max_depth = max(self.max_depth, self.depth)


def _is_shares_zero(node) -> bool:
    """``Shares == 0`` (either order), the inner form of the flat Extern gate."""
    if not isinstance(node, Compare) or node.op != "==":
        return False
    pair = (node.left, node.right)
    return any(isinstance(a, Variable) and a.name.lower() in ("shares", "position_shares")
               and isinstance(b, Number) and float(b.value) == 0.0 for a, b in (pair, pair[::-1]))


def compile_expression(ast, table: ExprTable, mode: int, *, setupsum: bool = False,
                       trades: bool = False) -> tuple[np.ndarray, np.ndarray, bool]:
    """(code, consts, uses_context) for one AST-family expression, or Unsupported."""
    builder = _Builder(table, mode, setupsum, trades)
    builder.build(ast, item=False)
    builder.emit(OP_END)
    if builder.max_depth > MAX_STACK:
        raise Unsupported("expression too deep")
    return (np.asarray(builder.code, dtype=np.int64),
            np.asarray(builder.consts or [0.0], dtype=np.float64), builder.uses_context)


@njit(cache=True)
def _truthy(x):
    # Assert and nz conditions (OP_ASSERT, OP_JUMP_FALSE); If uses if_value, logical ops logical_*.
    return x != 0.0 or x != x


@njit(cache=True)
def _binary(op, a, b):
    if op == OP_ADD:
        return a + b
    if op == OP_SUB:
        return a - b
    if op == OP_MUL:
        return a * b
    if op == OP_DIV:
        return divide_values(a, b)
    if op == OP_MOD:
        return np.nan if b == 0.0 else a % b
    if op == OP_RT_MOD:
        return remainder_values(a, b)
    if op == OP_AND:
        return logical_and(a, b)
    if op == OP_OR:
        return logical_or(a, b)
    return compare_values(op - OP_GT, a, b)


@njit(cache=True)
def _rt_round_value(value, step, direction):
    """realtest_math.round_to_step of scalars: nearest (half away from zero), up (direction > 0) or
    down (direction < 0) on the absolute value; a zero step keeps the value; a non-finite value or
    a negative or non-finite step is NaN."""
    if not (np.isfinite(value) and np.isfinite(step) and step >= 0.0):
        return np.nan
    if step == 0.0:
        return value
    magnitude = abs(value) / step
    if direction > 0.0:
        units = np.ceil(magnitude)
    elif direction < 0.0:
        units = np.floor(magnitude)
    else:
        units = np.floor(magnitude + 0.5)
    return np.copysign(units * step, value)


@njit(cache=True)
def _step(op, arg, stack, sp, consts, outer, item):
    """One scalar instruction (no panel reads, no aggregates); returns the new stack pointer."""
    if op == OP_CONST:
        stack[sp] = consts[arg]
        return sp + 1
    if op == OP_VAR:
        stack[sp] = item[arg - V_SIDE] if arg >= V_SIDE else outer[arg]
        return sp + 1
    if op == OP_NOT:
        stack[sp - 1] = logical_not(stack[sp - 1])
        return sp
    if op == OP_NEG:
        stack[sp - 1] = -stack[sp - 1]
        return sp
    if op >= OP_ADD and op <= OP_OR:
        b = stack[sp - 1]
        a = stack[sp - 2]
        stack[sp - 2] = _binary(op, a, b)
        return sp - 1
    if op == OP_SQRT:
        x = stack[sp - 1]
        stack[sp - 1] = np.sqrt(x) if x >= 0.0 else np.nan
        return sp
    if op == OP_LOG:
        x = stack[sp - 1]
        stack[sp - 1] = np.log(x) if x > 0.0 else np.nan
        return sp
    if op == OP_ABS:
        stack[sp - 1] = abs(stack[sp - 1])
        return sp
    if op == OP_ROUND0:
        stack[sp - 1] = np.rint(stack[sp - 1])
        return sp
    if op == OP_ISNAN:
        x = stack[sp - 1]
        stack[sp - 1] = 1.0 if x != x else 0.0
        return sp
    if op == OP_RT_ROUND:
        first = sp - arg
        stack[first] = _rt_round_value(stack[first], stack[first + 1] if arg > 1 else 1.0,
                                       stack[first + 2] if arg > 2 else 0.0)
        return first + 1
    if op == OP_MIN or op == OP_MAX or op == OP_RT_MIN or op == OP_RT_MAX:
        best = np.nan
        first = sp - arg
        for k in range(first, sp):
            x = stack[k]
            if x != x:
                if op == OP_RT_MIN or op == OP_RT_MAX:
                    best = np.nan
                    break
                continue
            if best != best:
                best = x
            elif (x < best) if op == OP_MIN or op == OP_RT_MIN else (x > best):
                best = x
        stack[first] = best
        return first + 1
    # OP_IF
    c = stack[sp - 3]
    a = stack[sp - 2]
    b = stack[sp - 1]
    stack[sp - 3] = if_value(c, a, b)
    return sp - 2


@njit(cache=True)
def _series(P, St, W, arg, pv, j, bar, t):
    """OP_SERIES: eval_scalar's window over rows max(0, bar + 1 - n) .. bar of one matrix column
    (a boolean panel reads 1.0 / 0.0). A period that is not a positive integer (Ref: not a
    non-negative one) raises in the loop: the kernel stops (the loop reruns and raises)."""
    code = arg & 15
    population = (arg >> 4) & 1
    boolean = (arg >> 5) & 1
    strict = (arg >> 6) & 1
    slot = arg >> 7
    lowest_ok = 0.0 if code == SER_REF else 1.0
    if not (np.isfinite(pv) and pv == np.trunc(pv) and pv >= lowest_ok):
        if St.AI[AI_STATUS] == ST_OK:
            St.AI[AI_STATUS] = ST_VALUE_ERROR
            St.AI[AI_STATUS_BAR] = t
            St.AI[AI_STATUS_DETAIL] = 0
        return np.nan
    end = bar + 1
    rows = P.X_MAPS[slot] if not boolean else P.X_MAPS[0]
    place = own_place(P.ROW_MAPS, len(P.MATRIX_STACK), j, bar)
    if code == SER_REF:
        if pv > bar or place == -1:
            return np.nan
        k = own_lag_row(P.ROW_MAPS, len(P.MATRIX_STACK), j, bar, int(pv))
        if k < 0:
            return np.nan
        if boolean:
            return 1.0 if P.X_BOOL[slot][k, j] else 0.0
        v = P.X_VALS[slot][k if rows.size == 0 else rows[k], j]
        return v if np.isfinite(v) else np.nan
    if place == -1:  # a gappy symbol's row without a bar has no window
        return np.nan
    if strict:
        # no value when the window reaches before the series' first finite row (own bars for a gappy symbol)
        if pv > (end if place == -2 else place + 1):
            return np.nan
        has_history = boolean != 0
        k = (end if place == -2 else place + 1) - int(pv)
        while not has_history and k >= 0:
            r = k if place == -2 else own_place_row(P.ROW_MAPS, len(P.MATRIX_STACK), j, k)
            has_history = bool(np.isfinite(P.X_VALS[slot][r if rows.size == 0 else rows[r], j]))
            k -= 1
        if not has_history:
            return np.nan
    buf = W.win
    if place == -2:
        start = 0 if pv >= end else end - int(pv)
        for k in range(start, end):
            if boolean:
                buf[k - start] = 1.0 if P.X_BOOL[slot][k, j] else 0.0
            else:
                buf[k - start] = P.X_VALS[slot][k if rows.size == 0 else rows[k], j]
        n = end - start
    else:
        # the symbol's last pv own bars; an empty value on a real bar empties a value window
        start = 0 if pv >= place + 1 else place + 1 - int(pv)
        n = place + 1 - start
        for q in range(n):
            k = own_place_row(P.ROW_MAPS, len(P.MATRIX_STACK), j, start + q)
            if boolean:
                buf[q] = 1.0 if P.X_BOOL[slot][k, j] else 0.0
            else:
                buf[q] = P.X_VALS[slot][k if rows.size == 0 else rows[k], j]
        if code != SER_SINCE_TRUE and code != SER_COUNT_TRUE and code != SER_TRUE_IN_ROW:
            for q in range(n):
                if not np.isfinite(buf[q]):
                    return np.nan
    if code == SER_HIGHEST or code == SER_LOWEST or code == SER_HIGH_BARS or code == SER_LOW_BARS:
        best = np.nan
        high = code == SER_HIGHEST or code == SER_HIGH_BARS
        for i in range(n):
            x = buf[i]
            if not np.isfinite(x):
                continue
            if best != best or (x > best if high else x < best):
                best = x
        if code == SER_HIGHEST or code == SER_LOWEST or best != best:
            return best
        for i in range(n - 1, -1, -1):
            if np.isfinite(buf[i]) and buf[i] == best:
                return float(n - 1 - i)
        return np.nan
    if code == SER_SINCE_TRUE:
        for i in range(n - 1, -1, -1):
            x = buf[i]
            if np.isfinite(x) and x != 0.0:
                return float(n - 1 - i)
        return -1.0
    if code == SER_COUNT_TRUE:
        if end < pv:
            return np.nan
        c = 0
        for i in range(n):
            if np.isfinite(buf[i]) and buf[i] != 0.0:
                c += 1
        return float(c)
    if code == SER_TRUE_IN_ROW:
        c = 0
        for i in range(n - 1, -1, -1):
            if np.isfinite(buf[i]) and buf[i] != 0.0:
                c += 1
                if c >= pv:
                    break
            else:
                break
        return float(c)
    # SER_AVG / SER_STDDEV: np.mean / np.std of the finite values (pairwise sums); a runtime count's StdDev is the
    # population formula, a literal count's the sample one
    c = 0
    for i in range(n):
        if np.isfinite(buf[i]):
            buf[c] = buf[i]
            c += 1
    if c == 0 or (code == SER_STDDEV and not population and c < 2):
        return np.nan
    mean = npsum(buf, c) / c
    if code == SER_AVG:
        return mean
    for i in range(c):
        d = buf[i] - mean
        buf[i] = d * d
    return np.sqrt(npsum(buf, c) / (c if population else c - 1))


@njit(cache=True)
def _trade_field(P, St, row, f):
    """value_for_alias of one trade row (-1: the empty record): NaN reads the alias default."""
    nan_default = f == TF_PRICE_IN or f == TF_PRICE_OUT or f == TF_DATE_IN or f == TF_DATE_OUT \
        or f == TF_MAE or f == TF_MFE
    default = np.nan if nan_default else 0.0
    if row < 0:
        return default
    TR = St.TR
    if f == TF_PROFIT:
        v = TR[row, TR_PNL]
    elif f == TF_NET_PCT:
        v = TR[row, TR_NET_PCT]
    elif f == TF_BARS or f == TF_BARS_HELD:
        v = TR[row, TR_BARS]
    elif f == TF_PRICE_IN:
        v = TR[row, TR_ENTRY_PX]
    elif f == TF_PRICE_OUT:
        v = TR[row, TR_EXIT_PX]
    elif f == TF_QTY_IN:
        v = TR[row, TR_QTY_IN]
    elif f == TF_QTY_OUT:
        v = TR[row, TR_QTY_OUT]
    elif f == TF_SIDE:
        v = TR[row, TR_SIDE]
    elif f == TF_COMM_IN:
        v = TR[row, TR_ENTRY_COMM]
    elif f == TF_COMM_OUT:
        v = TR[row, TR_EXIT_COMM]
    elif f == TF_DATE_IN or f == TF_DATE_OUT:
        # row 44: the entry / exit row's yyyymmdd date (RealTest guide 11744, 11748; the loop's value_for_alias
        # row_dates); the trade keeps its rows
        r = int(TR[row, TR_ENTRY if f == TF_DATE_IN else TR_EXIT])
        v = float(P.RT_CALENDAR[r]) if 0 <= r < P.RT_CALENDAR.size else default
    elif f == TF_FRACTION:
        v = TR[row, TR_FRACTION] if TR[row, TR_HAS_FRACTION] != 0.0 else default
    elif f == TF_ROLL_COSTS:
        owner = int(TR[row, TR_SI])
        v = -TR[row, TR_ROLL] if P.ROLL_FORMULA.size and P.ROLL_FORMULA[owner] else 0.0
    elif f >= TF_REASON:
        v = St.TV_TR[row, f - TF_REASON] if St.TV_TR.size else 0.0
    elif not P.EXC:
        v = default  # no mae / mfe keys without track_excursions
    else:
        v = TR[row, TR_MAE] if f == TF_MAE else TR[row, TR_MFE]
    return default if v != v else v


@njit(cache=True)
def _tradestat(P, St, W, code, consts, body, arg, cnt, stack, sp, outer, item, bar, si):
    """_eval_tradestat: the item program over the strategy's trades (the last ``cnt`` when
    the count is finite and truncates to > 0), aggregate_runtime_trade_stat of the finite values
    (none: 0.0; Sum / Avg / StdDev(ddof=0) with NumPy's pairwise sums)."""
    TR = St.TR
    ntr = St.AI[AI_NTRADES]
    m = 0
    for r in range(ntr):
        if int(TR[r, TR_SI]) == si:
            m += 1
    skip = 0
    if (arg & 8) != 0 and np.isfinite(cnt):
        c = int(cnt) if abs(cnt) < 9.0e18 else (m if cnt > 0 else 0)
        if 0 < c < m:
            skip = m - c
    buf = np.empty(max(m, 1))
    k = 0
    seen = 0
    for r in range(ntr):
        if int(TR[r, TR_SI]) != si:
            continue
        seen += 1
        if seen <= skip:
            continue
        for f in range(20):
            item[8 + f] = _trade_field(P, St, r, f)
        v = _item(P, code, consts, body, stack, sp, outer, item, bar, int(TR[r, TR_J]))
        if np.isfinite(v):
            buf[k] = v
            k += 1
    if k == 0:
        return 0.0
    kind = arg & 7
    if kind == TS_MIN or kind == TS_MAX:
        best = buf[0]
        for i in range(1, k):
            if (buf[i] < best) if kind == TS_MIN else (buf[i] > best):
                best = buf[i]
        return best
    total = npsum(buf, k)
    if kind == TS_SUM:
        return total
    mean = total / k
    if kind == TS_AVG:
        return mean
    for i in range(k):
        d = buf[i] - mean
        buf[i] = d * d
    return np.sqrt(npsum(buf, k) / k)


@njit(cache=True)
def _item(P, code, consts, pc, stack, sp, outer, item, bar, jj):
    """Evaluate an aggregate's item program from ``pc`` up to its OP_END; data columns are
    read at the item's symbol ``jj`` and the formula bar."""
    while True:
        op = code[pc]
        arg = code[pc + 1]
        if op == OP_END:
            return stack[sp - 1]
        if op == OP_LOOKUP:
            stack[sp] = 1.0 if P.X_BOOL[arg][bar, jj] else 0.0
            sp += 1
        elif op == OP_MATVAL:
            rows = P.X_MAPS[arg]
            stack[sp] = P.X_VALS[arg][bar if rows.size == 0 else rows[bar], jj]
            sp += 1
        else:
            sp = _step(op, arg, stack, sp, consts, outer, item)
        pc += 2


@njit(cache=True)
def split_r(P, t, fb, j):
    """8b C (the loop's _split_factor): a live price times this is in formula bar ``fb``'s share units (a share
    count divides by it); 1 without a split between fb and ``t``."""
    if P.SPLIT_CUM.shape[0] == 0 or fb < 0 or fb >= t:
        return 1.0
    return P.SPLIT_CUM[t, j] / P.SPLIT_CUM[fb, j]


@njit(cache=True)
def _stored_fill_fraction(P, St, m, jj):
    """_stored_ordered_fraction of the held shares, 0.0 when it is not defined."""
    F = St.F
    alloc = F[F_E_FRAC_ALLOC, m, jj]
    q = abs(F[F_SHARES, m, jj])
    ref = F[F_E_QPX, m, jj]
    if not (np.isfinite(ref) and ref > 0.0):
        ex = F[F_FILL_EXEC, m, jj]
        ref = ex if (P.FILL_PRE_FEE and np.isfinite(ex)) else F[F_FILL, m, jj]
    if not (np.isfinite(alloc) and alloc > 0.0 and np.isfinite(q) and np.isfinite(ref) and ref > 0.0):
        return 0.0
    return ((q * ref) * symbol_point_value((P.PV, P.PV_BY_SYMBOL), jj)) / alloc


@njit(cache=True)
def _order_price(P, t, m, jj, unit=1.0):
    """The raw limit, else the raw stop, else the open (no rounding); NaN unless positive.
    A leg of exactly 0 is absent (defect C, the loop's _entry_order_price). 8b C: the legs are in their decision
    bar's units, the open in this bar's: ``unit`` (split_r) puts both in the formula bar's."""
    px = np.nan
    if P.HAS_LIMIT_ROWS[m]:
        r = P.LIMIT_B2R[m, t]
        if r >= 0:
            px = P.LIMIT_ROWS[m][r, jj]
            if px == 0.0:
                px = np.nan
    if not np.isfinite(px) and P.HAS_STOP_ROWS[m]:
        r = P.STOP_B2R[m, t]
        if r >= 0:
            px = P.STOP_ROWS[m][r, jj]
            if px == 0.0:
                px = np.nan
    if np.isfinite(px) and P.SPLIT_CUM.shape[0]:
        px = px / split_r(P, t, entry_formula_bar(P, m, t, t, jj), jj)  # the loop's _entry_order_price
    if not np.isfinite(px):
        px = P.O[t, jj]
    px = px * unit
    return px if (np.isfinite(px) and px > 0.0) else np.nan


@njit(cache=True)
def run(P, St, W, code, consts, si, j, bar, t):
    """Evaluate a compiled program for strategy ``si`` at symbol ``j``; panels read row ``bar``."""
    stack = W.ss_stack
    outer = W.ss_outer
    item = W.ss_item
    I = St.I
    F = St.F
    pc = 0
    sp = 0
    while True:
        op = code[pc]
        arg = code[pc + 1]
        pc += 2
        if op == OP_END:
            return stack[sp - 1]
        if op == OP_AND_SKIP or op == OP_OR_SKIP:
            value = stack[sp - 1]
            if (np.isnan(value) or (op == OP_AND_SKIP and value == 0.0)
                    or (op == OP_OR_SKIP and value != 0.0)):
                stack[sp - 1] = value if np.isnan(value) else (1.0 if op == OP_OR_SKIP else 0.0)
                pc = arg
            continue
        if op == OP_JUMP_FALSE:
            sp -= 1
            if not _truthy(stack[sp]):
                pc = arg
            continue
        if op == OP_JUMP:
            pc = arg
            continue
        if op == OP_ASSERT:
            value = stack[sp - 1]
            if not _truthy(value) or value != value:
                if St.AI[AI_STATUS] == ST_OK:
                    St.AI[AI_STATUS] = ST_VALUE_ERROR
                    St.AI[AI_STATUS_BAR] = t
                    St.AI[AI_STATUS_DETAIL] = 0
                return np.nan
            continue
        if op == OP_LOOKUP:
            stack[sp] = 1.0 if P.X_BOOL[arg][bar, j] else 0.0
            sp += 1
            continue
        if op == OP_MATVAL or op == OP_OFFSET:
            target = bar
            if op == OP_OFFSET:
                sp -= 1
                count = stack[sp]
                if arg >> 40:
                    arg = arg & ((1 << 40) - 1)
                    if not np.isfinite(count):  # a missing count reads NaN
                        stack[sp] = np.nan
                        sp += 1
                        continue
                    if not count > -1.0:
                        if St.AI[AI_STATUS] == ST_OK:  # a negative offset raises in the loop
                            St.AI[AI_STATUS] = ST_VALUE_ERROR
                            St.AI[AI_STATUS_BAR] = t
                            St.AI[AI_STATUS_DETAIL] = 0
                        count = 0.0
                    elif count > 9.0e18:
                        count = 9.0e18
                target = own_lag_row(P.ROW_MAPS, len(P.MATRIX_STACK), j, bar, int(count))
            rows = P.X_MAPS[arg]
            if target < 0:
                stack[sp] = np.nan
            else:
                r = target if rows.size == 0 else rows[target]
                stack[sp] = P.X_VALS[arg][r, j]
            sp += 1
            continue
        if op == OP_SCOPE_VAR:
            stack[sp] = _scope_value(P, St, W, t, arg >> 5, arg & 31, si, j, bar, outer)
            sp += 1
            continue
        if op == OP_EXIT_NUM:
            stack[sp] = float(I[I_EXIT_NUM, si, j]) + float(arg)
            sp += 1
            continue
        if op == OP_PREVIOUS_EXIT:
            pv_ = St.PXS[si, j] if arg else St.PXL[si, j]
            row_ = St.PXS_ROW[si, j] if arg else St.PXL_ROW[si, j]
            if P.SPLIT_CUM.shape[0] and 0 <= row_ and 0 <= bar and row_ != bar:
                # 8b C: kept in the units of the row that set it; read in the formula bar's
                pv_ = pv_ * (P.SPLIT_CUM[row_, j] / P.SPLIT_CUM[bar, j])
            stack[sp] = pv_
            sp += 1
            continue
        if op == OP_CATEGORY:
            stack[sp] = float(I[I_ECAT, si, j])
            sp += 1
            continue
        if op == OP_FUTURES_MARGIN_HISTORY:
            count = stack[sp-1]
            if not np.isfinite(count):
                stack[sp-1] = np.nan
            elif count < 0.0:
                St.AI[AI_STATUS] = ST_VALUE_ERROR
                St.AI[AI_STATUS_BAR] = t
                stack[sp-1] = np.nan
            else:
                target = bar - int(min(count, 9.0e18))
                stack[sp-1] = _rt_stat_value(P, St, W, arg, si, target, t)
            continue
        if op == OP_RT_STAT or op == OP_HELD_ROLL_STAT:
            stack[sp] = _rt_stat_value(P, St, W, arg, si, bar, t, op == OP_HELD_ROLL_STAT)
            sp += 1
            continue
        if op == OP_RT_STAT_LAG:
            # _eval_stat_offset: k bars before the bar traded; the starting values just before the
            # run's start, NaN earlier
            row = t - ((arg >> 4) & 0xFFFFF)
            stack[sp] = (np.nan if row < P.START - 1
                         else _rt_stat_row(P, St, W, (arg >> 24) - 1, arg & 15, si, row, t))
            sp += 1
            continue
        if op == OP_NETPCT_STD:
            stack[sp] = _netpct_stddev(P, St, W, (arg >> 24) - 1, arg & 0xFFFFFF, si, t)
            sp += 1
            continue
        if op == OP_ENTRY_DATE:
            entry = bar if arg == 1 else I[I_ENTRY_BAR, si, j]
            stack[sp] = float(P.RT_CALENDAR[entry]) if entry >= 0 and P.RT_CALENDAR.size else np.nan
            sp += 1
            continue
        if op == OP_CALENDAR_DAYS:
            stack[sp-2] = _date_ordinal(stack[sp-1]) - _date_ordinal(stack[sp-2])
            sp -= 1
            continue
        if op == OP_SERIES:
            stack[sp - 1] = _series(P, St, W, arg, stack[sp - 1], j, bar, t)
            continue
        if op == OP_TRADE_VAR:
            stack[sp] = St.TV_REASON[si, j] if arg == TF_REASON and St.TV_REASON.size else _trade_field(P, St, St.I[I_LAST_TR, si, j], arg)
            sp += 1
            continue
        if op == OP_TRADESTAT:
            body = pc
            while code[pc] != OP_END:
                pc += 2
            pc += 2
            cnt = np.nan
            if (arg & 8) != 0:
                sp -= 1
                cnt = stack[sp]
            stack[sp] = _tradestat(P, St, W, code, consts, body, arg, cnt, stack, sp, outer, item, bar, si)
            sp += 1
            continue
        if op == OP_EXTERN_SH:
            lo = P.EXT_PTR[arg]
            hi = P.EXT_PTR[arg + 1]
            if P.EXT_COMB[arg] and P.HAS_TRK and not P.TRK[si]:
                # E.4: a real strategy's @combined scope is the account (real rows),
                # summed like the loop's compacted member list
                c = 0
                for k in range(lo, hi):
                    m = P.EXT_MEM[k]
                    if P.TRK[m]:
                        continue
                    W.symbuf[c] = F[F_SHARES, m, j] if I[I_ACTIVE, m, j] != 0 else 0.0
                    c += 1
                stack[sp] = W.symbuf[0] if c == 1 else npsum(W.symbuf, c)
            elif hi - lo == 1:
                m = P.EXT_MEM[lo]
                stack[sp] = F[F_SHARES, m, j] if I[I_ACTIVE, m, j] != 0 else 0.0
            else:
                for k in range(lo, hi):
                    m = P.EXT_MEM[k]
                    W.symbuf[k - lo] = F[F_SHARES, m, j] if I[I_ACTIVE, m, j] != 0 else 0.0
                stack[sp] = npsum(W.symbuf, hi - lo)
            if P.SPLIT_CUM.shape[0]:
                stack[sp] = stack[sp] / split_r(P, t, bar, j)  # 8b C
            sp += 1
            continue
        if op != OP_POSSUM and op != OP_ORDERSUM and op != OP_SETUPSUM:
            sp = _step(op, arg, stack, sp, consts, outer, item)
            continue
        body = pc
        while code[pc] != OP_END:
            pc += 2
        pc += 2
        scoped = (arg & AG_SCOPE) != 0
        combined = (arg & AG_COMBINED) != 0
        if scoped:
            lo = P.EXT_PTR[arg >> 4]
            hi = P.EXT_PTR[(arg >> 4) + 1]
        else:
            lo = 0 if combined else si
            hi = P.S if combined else si + 1
        # E.4: a real strategy's combined scope skips tracker rows; a tracker's keeps them
        real_only = combined and P.HAS_TRK and not P.TRK[si]
        src = outer[V_ORDER_SRC]
        mat = outer[V_SETUP_SRC] == SU_MATERIALIZED
        total = 0.0
        for k in range(lo, hi):
            m = P.EXT_MEM[k] if scoped else k
            if real_only and P.TRK[m]:
                continue
            j0 = j if (arg & AG_SYMBOL) else 0
            j1 = j + 1 if (arg & AG_SYMBOL) else P.N
            tg = P.TGT[m]
            for jj in range(j0, j1):
                if op == OP_POSSUM:
                    if I[I_ACTIVE, m, jj] == 0:
                        continue
                    # a position's effective side: a target slot's own side
                    item[0] = float(I[I_TSIDE, m, jj]) if tg else float(P.SIDE[m])
                    r_ = split_r(P, t, bar, jj)  # 8b C: in the formula bar's units
                    item[1] = abs(F[F_SHARES, m, jj]) / r_
                    item[2] = _stored_fill_fraction(P, St, m, jj)
                    item[3] = float(I[I_BARS_HELD, m, jj])
                    ex = F[F_FILL_EXEC, m, jj]
                    item[4] = (ex if (P.FILL_PRE_FEE and np.isfinite(ex)) else F[F_FILL, m, jj]) * r_
                    item[5] = float(m + 1)
                    total += _item(P, code, consts, body, stack, sp, outer, item, bar, jj)
                    continue
                if op == OP_SETUPSUM:
                    # _eval_setupsum: the member's setup at the symbol (the bar's signal row: a
                    # runtime setup's value of this bar, else the compiled bit)
                    if mat:
                        on = W.setup_mat[m, jj]
                    elif P.RTE[m]:
                        on = W.rt_sig[m, jj]
                    else:
                        on = (P.SIG[m, t, jj >> 3] & (1 << (7 - (jj & 7)))) != 0
                    if not on:
                        continue
                    item[0] = float(P.SIDE[m])
                    item[1] = 0.0
                    item[2] = 0.0
                    item[3] = 0.0
                    item[4] = np.nan
                    item[5] = float(m + 1)
                    total += _item(P, code, consts, body, stack, sp, outer, item, bar, jj)
                    continue
                if src == OS_SCHED:
                    if W.sched[m, jj]:
                        sh = abs(W.sched_sh[m, jj])
                    elif m == si and jj == j and np.isfinite(outer[V_CAND_SH]):
                        sh = abs(outer[V_CAND_SH])
                    else:
                        continue
                else:
                    if I[I_PEND, m, jj] == 0 or (src == OS_WORKING_OTHER and m == si and jj == j):
                        continue
                    sh = abs(F[F_P_SHARES, m, jj])
                # 8b C: an order's shares and price in the formula bar's units (the legs are set there)
                r_ = split_r(P, t, bar, jj)
                if not (np.isfinite(sh) and sh > 0.0):
                    sh = 1.0
                else:
                    sh = sh / r_
                px = np.nan
                if src == OS_SCHED and outer[V_SCHED_ANCHOR] != 0.0:
                    px = W.cpx[m, jj]
                    if not (np.isfinite(px) and px > 0.0):
                        px = float(P.PXO[t, jj])
                        px = px if (np.isfinite(px) and px > 0.0) else np.nan
                    px = px * r_
                else:
                    px = _order_price(P, t, m, jj, r_)
                den = outer[V_EQUITY]
                ok = np.isfinite(px) and np.isfinite(den) and abs(den) > 0.0
                ff = ((sh * px) * symbol_point_value((P.PV, P.PV_BY_SYMBOL), jj)) / den if ok else 0.0
                if arg & AG_SIDE_FF:
                    if ok:
                        total += float(P.SIDE[m]) * ff
                    continue
                item[0] = float(P.SIDE[m])
                item[1] = sh
                item[2] = ff
                item[3] = 0.0
                item[4] = np.nan
                item[5] = float(m + 1)
                total += _item(P, code, consts, body, stack, sp, outer, item, bar, jj)
        stack[sp] = total
        sp += 1


@njit(cache=True)
def _date_ordinal(value):
    if not np.isfinite(value):
        return np.nan
    value = int(value)
    year, month, day = value // 10000, value // 100 % 100, value % 100
    year -= 1 if month <= 2 else 0
    era = year // 400
    y = year - era * 400
    m = month + (-3 if month > 2 else 9)
    return float(era * 146097 + y * 365 + y // 4 - y // 100 + (153*m+2)//5 + day)


@njit(cache=True)
def _rt_stat_value(P, St, W, arg, si, bar, t, completed=False):
    code, live, scope = arg & 63, (arg & 64) != 0, (arg >> 7) - 1
    previous = code >= _RT_CURRENT_COUNT
    if previous:
        code = _RT_PREVIOUS_CODES[code-_RT_CURRENT_COUNT]
        live = False
    if code == 0:
        return float(P.RT_NUMBER[bar])
    combined = scope >= 0 and P.EXT_COMB[scope]
    lo, hi = (P.EXT_PTR[scope], P.EXT_PTR[scope+1]) if scope >= 0 else (0, 1)
    if code == _RT_COMPOUNDED:
        for k in range(lo, hi):
            member = P.EXT_MEM[k] if scope >= 0 else si
            if combined and P.TRK[member]:
                continue
            if P.RT_COMPOUNDED[member]:
                return 1.0
        return 0.0
    if code == 12 and not previous:
        return 0.0  # NetPct is published only when the statistic period completes.
    slot = -1
    if code == 12: slot = 1
    elif code == 13: slot = 0
    elif code == 14: slot = 5
    elif code == 15: slot = 6
    elif code == 16: slot = 7
    elif code == 17: slot = 8
    elif code == 18: slot = 9
    elif code == 19: slot = 10
    if combined and code == 1:
        return P.INIT_CAPITAL
    if combined and slot >= 0:
        return St.A[A_RT_STATS+slot]
    if scope >= 0 and P.EXT_GROUP[scope] >= 0 and slot >= 0:
        return St.GRS[slot, P.EXT_GROUP[scope]]  # a multi-strategy StatsGroup's own equity statistics
    count = 0
    for k in range(lo, hi):
        m = P.EXT_MEM[k] if scope >= 0 else si
        if combined and P.HAS_TRK and P.TRK[m] and (not P.TRK[si] or code == _RT_FUTURES_MARGIN or code == _RT_ROLL_COSTS):
            continue
        value = 0.0
        if code == 1:
            value = P.INIT[m] + P.ALLOC_OFF[m]
        elif slot >= 0:
            value = St.SF[SF_RT_STATS+slot, m]
        elif code == 20:
            value = float(St.SI[SI_CUR_ENTRIES if live else SI_PREV_ENTRIES, m])
        elif code == 22:
            value = St.RINV[0, m] + St.RINV[1, m]
        elif code == 23:
            value = St.RINV[0, m]
        elif code == 24:
            value = St.RINV[1, m]
        elif code == 25:
            value = St.RINV[2, m]
        elif code == _RT_FUTURES_MARGIN:
            if live:
                for jj in range(P.N):
                    if St.FCM.size and St.I[I_ACTIVE, m, jj] != 0:
                        value += abs(St.F[F_SHARES, m, jj]) * St.FCM[0, m, jj]
            else:
                value = St.FCH[bar, m] if bar >= 0 else np.nan
        elif code == 4:
            for jj in range(P.N):
                px = float(P.MARK_CLOSE[bar, jj])
                if not np.isfinite(px):
                    px = St.F[F_FILL_EXEC, m, jj]
                W.xbuf[count*P.N+jj] = abs(St.F[F_SHARES, m, jj]) * px * symbol_point_value((P.PV, P.PV_BY_SYMBOL), jj) if St.I[I_ACTIVE, m, jj] != 0 else 0.0
            value = eq_base(P, St, m)
        else:
            period = bar if completed else (t if live or (P.RT_INTRADAY and not previous) else t-1)
            for r in range(St.AI[AI_NTRADES]-1, -1, -1):
                exit_bar = int(St.TR[r, TR_EXIT])
                if completed and exit_bar > bar:
                    continue
                same_day = P.RT_INTRADAY and not previous and P.RT_NUMBER[exit_bar] == P.RT_NUMBER[period]
                if exit_bar < period and not same_day:
                    break
                if (exit_bar != period and not same_day) or int(St.TR[r, TR_SI]) != m:
                    continue
                if code == _RT_ROLL_COSTS:
                    if P.ROLL_FORMULA.size and P.ROLL_FORMULA[m]:
                        value -= St.TR[r, TR_ROLL]
                    continue
                pnl = St.TR[r, TR_PNL]
                if code == 5:
                    value += 1.0
                    continue
                positive = code == 2 or code == 6 or code == 8 or code == 10
                if (pnl > 0.0) if positive else (pnl < 0.0):
                    if code == 6 or code == 7:
                        value += 1.0
                    elif code == 2 or code == 3:
                        value += abs(pnl)
                    else:
                        den = abs(St.TR[r, TR_ENTRY_PX] * St.TR[r, TR_SHARES]) * St.TR[r, TR_PV] if code == 8 or code == 9 else St.TR[r, TR_BASIS]
                        if den > 0.0:
                            value += abs(pnl) / den
        W.symbuf[count] = value
        count += 1
    value = npsum(W.symbuf, count)
    if code == 4:
        den = St.A[A_EQ_BASE] if combined else value
        value = npsum(W.xbuf, count*P.N)
        return value / den if den != 0.0 else np.nan
    return value


@njit(cache=True)
def _rt_stat_row(P, St, W, scope, slot, si, row, t):
    """The loop's _stat_at_row: statistic ``slot`` of the scope (``scope`` -1: the strategy) as settled
    after bar ``row``, the starting values before the run's start; a row the ring no longer holds
    raises in the loop (the kernel stops)."""
    k = row % St.RTHR.shape[0]
    if row >= P.START and St.RTHR[k] != row:
        if St.AI[AI_STATUS] == ST_OK:
            St.AI[AI_STATUS] = ST_VALUE_ERROR
            St.AI[AI_STATUS_BAR] = t
            St.AI[AI_STATUS_DETAIL] = 0
        return np.nan
    start = row < P.START
    if scope >= 0 and P.EXT_COMB[scope]:
        return P.RT_INIT_A[slot] if start else St.RTHA[k, slot]
    if scope >= 0 and P.EXT_GROUP[scope] >= 0:
        g = P.EXT_GROUP[scope]
        return P.RT_INIT_G[slot, g] if start else St.RTHG[k, slot, g]
    lo, hi = (P.EXT_PTR[scope], P.EXT_PTR[scope + 1]) if scope >= 0 else (0, 1)
    for i in range(lo, hi):
        m = P.EXT_MEM[i] if scope >= 0 else si
        W.symbuf[i - lo] = P.RT_INIT_S[slot, m] if start else St.RTH[k, slot, m]
    return npsum(W.symbuf, hi - lo)


@njit(cache=True)
def _netpct_stddev(P, St, W, scope, bars, si, t):
    """The loop's _eval_netpct_stddev: np.std of the scope's S.NetPct settled after bars t - n .. t - 1,
    NaN until n bars have completed since the run's start."""
    if t - bars < P.START:
        return np.nan
    buf = np.empty(bars)
    for i in range(bars):
        buf[i] = _rt_stat_row(P, St, W, scope, 1, si, t - bars + i, t)
    mean = npsum(buf, bars) / bars
    for i in range(bars):
        d = buf[i] - mean
        buf[i] = d * d
    return np.sqrt(npsum(buf, bars) / bars)


@njit(cache=True)
def _scope_mark(P, St, W, t, bar, j):
    """Scoped Extern valuation at its formula row, including carried account marks."""
    if P.MALFORMED.size and P.MALFORMED[bar, j]:
        return float(P.MARK_CLOSE[bar, j])
    if bar == t:
        return W.vclose[j]
    if P.LIFECYCLE and bar == t - 1 and t > P.START:
        return St.PVC[j] * split_r(P, t, bar, j)  # 8b C: rescaled by this bar's split
    if P.COARSE and P.COARSE_COL[j]:
        return float(P.XQC[bar, j])
    mark = float(P.C[bar, j])
    # G4: a wholly missing row carries from the symbol's CARRY_FROM row (every row with the
    # lifecycle, else a gap or an unknown ending), the loop's carry_from_rows
    if (bar >= P.CARRY_FROM[j] and P.O[bar, j] != P.O[bar, j] and P.H[bar, j] != P.H[bar, j]
            and P.L[bar, j] != P.L[bar, j] and mark != mark):
        for row in range(bar, -1, -1):
            if P.VALID[row, j]:
                mark = float(P.C[row, j])
                if P.SPLIT:
                    for split_row in range(row + 1, bar + 1):
                        ratio = P.SPLIT_M[split_row, j]
                        if ratio != 0.0:
                            mark = mark / ratio
                break
    return mark


@njit(cache=True)
def _snap_equity(P, St, W, t, m, bar):
    """Scoped strategy equity, using the same formula-row marks as its exposure and M2M."""
    F = St.F
    I = St.I
    m2m = 0.0
    pos = 0.0
    sd = float(P.SIDE[m])
    tg = P.TGT[m]
    for jj in range(P.N):
        if I[I_ACTIVE, m, jj] == 0:
            continue
        r_ = split_r(P, t, bar, jj)  # 8b C: in the formula row's units, as its marks
        sh = F[F_SHARES, m, jj] / r_
        fp = F[F_FILL_EXEC, m, jj] * r_
        if sh == 0.0 or not np.isfinite(fp):
            continue
        sdj = float(I[I_TSIDE, m, jj]) if tg else sd
        mk = _scope_mark(P, St, W, t, bar, jj)
        if np.isfinite(mk):
            m2m += point_value_term(sdj * sh * (mk - fp), P.PV_BY_SYMBOL, jj)
            pos += point_value_term(sdj * sh * mk, P.PV_BY_SYMBOL, jj)
    if P.SHARED or P.TRK[m]:
        r = St.SF[SF_REALIZED, m]
        if P.TRK[m]:
            r = (r + St.SF[SF_TRK_CARRY, m]) - St.SF[SF_CUM_COMM, m]
            return (P.INIT[m] + r) + m2m * P.PV
        r = (r + (St.OF[m] if P.OF else 0.0)) - 0.0
        # D1 (543): a shared real strategy's equity with its carry as it stands (the loop's _scope_carry)
        return ((P.INIT[m] + r) + m2m * P.PV) + St.SF[SF_TRK_CARRY, m]
    return St.SF[SF_CASH, m] + pos * P.PV


@njit(cache=True)
def _scope_value(P, St, W, t, slot, code, si, j, bar, outer):
    """One value of an Extern scope's members at the formula bar (the loop's full
    _eval_scope_extern path): counts, marks at the bar's close, previous-period stats;
    @combined takes Equity and Cash from the evaluating strategy's context. A real
    strategy's @combined members are the real rows (E.4), compacted in row order like
    the loop's member list, so every sum groups as in the run without trackers."""
    I = St.I
    F = St.F
    N = P.N
    lo = P.EXT_PTR[slot]
    hi = P.EXT_PTR[slot + 1]
    real_only = P.EXT_COMB[slot] and P.HAS_TRK and not P.TRK[si]
    if code >= SV_BPY:  # the one member's bars per period
        m = P.EXT_MEM[lo]
        if code == SV_BPY:
            return P.BPY[m]
        if code == SV_BPQ:
            return P.BPQ[m]
        return P.BPM[m] if code == SV_BPM else P.BPW[m]
    if code == SV_POS or code == SV_PEND:
        plane = I_ACTIVE if code == SV_POS else I_PEND
        c = 0
        for k in range(lo, hi):
            m = P.EXT_MEM[k]
            if real_only and P.TRK[m]:
                continue
            for jj in range(N):
                if I[plane, m, jj] != 0:
                    c += 1
        return float(c)
    if code >= SV_ENTRIES:
        c = 0
        for k in range(lo, hi):
            m = P.EXT_MEM[k]
            if real_only and P.TRK[m]:
                continue
            if code == SV_ENTRIES:
                v = float(St.SI[SI_PREV_ENTRIES, m])
            elif code == SV_EXITS:
                v = float(St.SI[SI_PREV_EXITS, m])
            elif code == SV_WINS:
                v = float(St.SI[SI_PREV_WINS, m])
            elif code == SV_LOSSES:
                v = float(St.SI[SI_PREV_LOSSES, m])
            elif code == SV_WIN_PCT:
                v = St.SF[SF_PREV_WIN_PCT, m]
            elif code == SV_LOSS_PCT:
                v = St.SF[SF_PREV_LOSS_PCT, m]
            elif code == SV_WIN_PCT_ALLOC:
                v = St.SF[SF_PREV_WIN_PCT_ALLOC, m]
            else:
                v = St.SF[SF_PREV_LOSS_PCT_ALLOC, m]
            W.symbuf[c] = v
            c += 1
        return npsum(W.symbuf, c)
    buf = W.xbuf
    if code == SV_M2M:
        n = 0
        for k in range(lo, hi):
            m = P.EXT_MEM[k]
            if real_only and P.TRK[m]:
                continue
            sd = float(P.SIDE[m])
            tg = P.TGT[m]
            for jj in range(N):
                v = 0.0
                if I[I_ACTIVE, m, jj] != 0:
                    sdj = float(I[I_TSIDE, m, jj]) if tg else sd
                    r_ = split_r(P, t, bar, jj)  # 8b C
                    v = (((_scope_mark(P, St, W, t, bar, jj) - F[F_FILL_EXEC, m, jj] * r_) * (F[F_SHARES, m, jj] / r_)) * sdj) * symbol_point_value((P.PV, P.PV_BY_SYMBOL), jj)
                buf[n] = 0.0 if v != v else v
                n += 1
        return npsum(buf, n)
    # long and short marks at the bar's close
    long_v = 0.0
    short_v = 0.0
    for pass_ in range(2):
        n = 0
        for k in range(lo, hi):
            m = P.EXT_MEM[k]
            if real_only and P.TRK[m]:
                continue
            sd = float(P.SIDE[m])
            tg = P.TGT[m]
            for jj in range(N):
                v = 0.0
                if I[I_ACTIVE, m, jj] != 0:
                    sdj = float(I[I_TSIDE, m, jj]) if tg else sd
                    v = ((sdj * (F[F_SHARES, m, jj] / split_r(P, t, bar, jj))) * _scope_mark(P, St, W, t, bar, jj)) * symbol_point_value((P.PV, P.PV_BY_SYMBOL), jj)
                keep = v > 0.0 if pass_ == 0 else v < 0.0
                buf[n] = v if keep else 0.0
                n += 1
        if pass_ == 0:
            long_v = npsum(buf, n)
        else:
            short_v = npsum(buf, n)
    if P.EXT_COMB[slot]:
        eq = outer[V_EQUITY]
    else:
        for k in range(lo, hi):  # SSS-6: the members' snapshots at the formula bar
            W.symbuf[k - lo] = _snap_equity(P, St, W, t, P.EXT_MEM[k], bar)
        eq = npsum(W.symbuf, hi - lo)
    if code == SV_EQUITY:
        return eq
    if code == SV_CASH:
        return outer[V_CASH] if P.EXT_COMB[slot] else (eq - long_v) - short_v
    den = eq if (np.isfinite(eq) and eq != 0.0) else 1.0
    if code == SV_LONG:
        return long_v / den
    if code == SV_SHORT:
        return short_v / den
    if code == SV_NET:
        return (long_v + short_v) / den
    return (long_v - short_v) / den


@njit(cache=True)
def strat_cash(P, St, si):
    """The cash a strategy's formulas, sizing clip and MinFreeCash read: the account's,
    or with separate accounts (shared_cash=False) the strategy's bucket."""
    return St.A[A_CASH] if P.SHARED else St.SF[SF_CASH, si]


@njit(cache=True)
def eq_base(P, St, si):
    """The equity a strategy's sizing and formulas read: the account's allocation base,
    except a tracker's own strategy equity (and every strategy's without combined equity),
    and a strategy's own S.Alloc under an allocation basis."""
    if P.TRK[si] or not P.COMBINED or P.ALLOC_BASIS[si] != 0:
        return St.SF[SF_EQ_BASE, si]
    return St.A[A_EQ_BASE]


@njit(cache=True)
def ss_eq_base(P, St, si):
    """eq_base for SetupSkip, whose bases may come from the previous close equity."""
    if P.TRK[si] or not P.COMBINED or P.ALLOC_BASIS[si] != 0:
        return St.SF[SF_SS_EQ_BASE, si]
    return St.A[A_SS_EQ_BASE]


@njit(cache=True)
def entry_formula_bar(P, si, t, row, j):
    """_entry_decision_formula_bar: the data bar of a runtime entry formula for the
    order of bar ``row``: the entry source row when clocked (``t`` when it has none),
    else the bar before ``row`` when the entry context is shifted (``row`` at the
    first bar, where no shifted entry exists), else ``row``."""
    if P.HAS_ENTRY_SRC[si]:
        src = P.ENTRY_SRC[si][row, j]
        return src if src >= 0 else t
    if P.ENTRY_SHIFTED[si] and row >= 1:
        return row - 1
    return row


@njit(cache=True)
def eval_setup_skip(P, St, W, t, si, j, lv, sv, rt, oo, csh, cne):
    """_eval_setup_skip_during_alloc on the AST route (``rt``: RealTest's live
    allocation, which also counts this call's scheduled entries and their exposure);
    otherwise the Python selectors' evaluation, whose OrderSum counts the working orders
    (SEL-2). ``oo``: NetExp and OrderNetExp under setupskip_netexp_source order_only.
    ``csh``, ``cne``: the candidate's order shares and NetExp in the live allocation (NaN and 0
    otherwise). True: skip."""
    eq = St.A[A_SS_EQ_MTM]
    outer = W.ss_outer
    outer[V_NETEXP] = oo if P.SS_ORDER_ONLY else (lv + sv) / eq + cne
    outer[V_LONGEXP] = lv / eq
    outer[V_SHORTEXP] = sv / eq
    outer[V_GROSSEXP] = (lv - sv) / eq
    pos = 0
    pend = 0
    for jj in range(P.N):
        pos += St.I[I_ACTIVE, si, jj]
        pend += St.I[I_PEND, si, jj]
    outer[V_POSCOUNT] = float(pos)
    outer[V_PENDCOUNT] = float(pend + W.sched_cnt[si]) if rt else float(pend)
    outer[V_EQUITY] = ss_eq_base(P, St, si)
    outer[V_CASH] = strat_cash(P, St, si)
    # SSG-5: the orders' net exposure: in RealTest's live pass the exposure scheduled so far,
    # else the working orders' (NetExp less the open book's)
    lo = St.A[A_LONG_OPEN]
    so = St.A[A_SHORT_OPEN]
    if P.SS_ORDER_ONLY:
        outer[V_ORDERNETEXP] = oo
    else:
        outer[V_ORDERNETEXP] = ((lv - lo) + (sv - so)) / eq if rt else (lv + sv) / eq - (lo + so) / eq
    bar = entry_formula_bar(P, si, t, t, j)
    if rt:
        outer[V_SETUP_SRC] = SU_MATERIALIZED  # SetupSum: the candidates reached so far
    else:
        outer[V_ORDER_SRC] = OS_WORKING  # SEL-2: the Python selectors' OrderSum
    outer[V_CAND_SH] = csh
    outer[V_SCHED_ANCHOR] = 1.0 if rt else 0.0
    v = run(P, St, W, P.SS_CODE[si], P.SS_CONST[si], si, j, bar, t)
    outer[V_CAND_SH] = np.nan
    outer[V_SCHED_ANCHOR] = 0.0
    outer[V_ORDER_SRC] = OS_SCHED
    outer[V_SETUP_SRC] = SU_SIGNALS
    return v != 0.0
