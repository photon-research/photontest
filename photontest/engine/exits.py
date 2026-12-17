"""Photon engine exits helpers.

Invariants:
- Ambiguity resolution is only needed when *both* stop and limit are touched inside a bar.
- `ambiguity_mode` values: "default" | "stop" | "target" | "neither".
  - default: infer path from bar shape (C>O => Low then High, C<O => High then Low, C==O => no ambiguous exit).
  - stop: always choose stop
  - target: always choose limit/target
  - neither: choose no exit
- Same-bar intrabar entry->exit compatibility follows the RealTest-style matrix:
  - limit->stop allowed; stop->limit allowed
  - limit->limit allowed when ambiguity_mode="target", or under "default" when
    bar path order puts the entry-side limit before the target-side limit
  - stop->stop allowed when ambiguity_mode="stop"; under "default", the
    native-proven bar-shape rule is available only through an explicit
    experimental gate
- Logical operators preserve missing values with RealTest left-to-right short-circuit
  values; division, comparisons and If follow the shared RealTest primitives in
  ``expr_eval`` (x/0 is 0, a missing comparison side or If condition is missing).
  A missing or infinite final rule result is no signal (`truthy` returns False).
- `OP_IF_ELSE` with `node_values[i] == 1.0` is the lowering's missing-value test (Min/Max/nz):
  the first branch unless the condition is missing.
- `OP_LOOKUP_OFFSET` uses `node_values[i]` as a non-negative integer offset and reads at `bar-offset`.
  If `bar-offset < 0`, the lookup evaluates to NaN (so it is False in boolean context).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numba import njit
from photontest.expr_eval import compare_values, divide_values, if_value, logical_and, logical_or, logical_not, remainder_values
from photontest.own_bars import own_lag_row

from . import codes

AmbiguityMode = Literal["default", "stop", "target", "neither"]


def truthy(val: float) -> bool:
    v = float(val)
    return bool(np.isfinite(v) and (v != 0.0))


def resolve_ambiguity(
    side: int,
    o: float,
    h: float,
    l: float,
    c: float,
    stop_px: float | None,
    limit_px: float | None,
    mode: str | AmbiguityMode,
) -> tuple[float | None, str | None]:
    m = str(mode or "default").lower()
    if stop_px is None and limit_px is None:
        return None, None
    if stop_px is None:
        return float(limit_px), "limit"
    if limit_px is None:
        return float(stop_px), "stop"
    if m == "stop":
        return float(stop_px), "stop"
    if m == "target":
        return float(limit_px), "limit"
    if m == "neither":
        return None, None
    if np.isfinite(o):
        if (side > 0 and o <= stop_px) or (side < 0 and o >= stop_px):
            return float(stop_px), "stop"
        if (side > 0 and o >= limit_px) or (side < 0 and o <= limit_px):
            return float(limit_px), "limit"
    # A doji (or a missing open/close) gives no order of the two touches: the stop is taken
    # (Wave Q8; RealTest keeps the position open, so a breached stop never exits).
    if not (np.isfinite(o) and np.isfinite(c)) or c == o:
        return float(stop_px), "stop"
    first_is_low = c > o
    if first_is_low:
        return (float(stop_px), "stop") if side > 0 else (float(limit_px), "limit")
    return (float(limit_px), "limit") if side > 0 else (float(stop_px), "stop")


def can_same_bar_exit_after_intrabar_entry(
    entry_kind: str,
    exit_kind: str,
    ambiguity_mode: str,
    *,
    side: int | None = None,
    open_price: float | None = None,
    close_price: float | None = None,
    stop_stop_default_bar_shape: bool = False,
) -> bool:
    ek = str(entry_kind or "").lower()
    xk = str(exit_kind or "").lower()
    am = str(ambiguity_mode or "default").lower()
    if ek == "limit" and xk == "stop":
        return True
    if ek == "stop" and xk == "limit":
        return True
    if ek == "limit" and xk == "limit":
        if am == "target":
            return True
        if am != "default" or side is None or open_price is None or close_price is None:
            return False
        if not (np.isfinite(open_price) and np.isfinite(close_price)) or float(open_price) == float(close_price):
            return False
        if side > 0:
            return float(close_price) > float(open_price)
        if side < 0:
            return float(close_price) < float(open_price)
        return False
    if ek == "stop" and xk == "stop":
        if am == "stop":
            return True
        if (
            not stop_stop_default_bar_shape
            or am != "default"
            or side is None
            or open_price is None
            or close_price is None
        ):
            return False
        if not (np.isfinite(open_price) and np.isfinite(close_price)) or float(open_price) == float(close_price):
            return False
        if side > 0:
            return float(close_price) < float(open_price)
        if side < 0:
            return float(close_price) > float(open_price)
        return False
    return False


@njit(cache=True)
def _apply_op(op: int, a: float, b: float) -> float:
    if op == codes.OP_ADD:
        return a + b
    if op == codes.OP_SUB:
        return a - b
    if op == codes.OP_MUL:
        return a * b
    if op == codes.OP_DIV:
        return divide_values(a, b)
    if op == codes.OP_FLOORDIV:
        return np.floor(a / b) if b != 0.0 else np.nan
    if op == codes.OP_MOD:
        return a % b if b != 0.0 else np.nan
    if op == codes.OP_RT_MOD:
        return remainder_values(a, b)
    if op == codes.OP_POW:
        return np.power(a, b)
    if op >= codes.OP_GT and op <= codes.OP_NE:
        return compare_values(op - codes.OP_GT, a, b)
    if op == codes.OP_AND:
        return logical_and(a, b)
    if op == codes.OP_OR:
        return logical_or(a, b)
    return np.nan


@njit(cache=True)
def eval_flatexpr_scalar(
    node_ops,
    node_values,
    node_children,
    node_matrix_ids,
    bar: int,
    j: int,
    bars_held: int,
    fill_price: float,
    matrix_stack,
    net_exp: float,
    long_exp: float,
    short_exp: float,
    gross_exp: float,
    pos_count: int,
    pending_count: int,
    equity: float,
    cash: float,
    core_pnl: float,
    is_exit: float = 0.0,
    strategy_equity: float = 0.0,
    strategy_drawdown: float = 0.0,
    t_profit: float = 0.0,
    t_bars_held: float = 0.0,
    exit_num: float = 0.0,
    fill_qty: float = 0.0,
    mae: float = 0.0,
    mfe: float = 0.0,
    high_since_entry: float = np.nan,
    low_since_entry: float = np.nan,
    close_high_since_entry: float = np.nan,
    close_low_since_entry: float = np.nan,
    position_shares: float = 0.0,
    formula_bar: int = -1,
    unrealized_pnl: float = 0.0,
    unrealized_pct: float = 0.0,
    strategy_m2m: float = 0.0,
    strategy_mae: float = 0.0,
    strategy_mfe: float = 0.0,
    strategy_drawdown_dlr: float = 0.0,
    strategy_drawdown_bars: float = 0.0,
    strategy_bars_per_year: float = 0.0,
    strategy_bars_per_quarter: float = 0.0,
    strategy_bars_per_month: float = 0.0,
    strategy_bars_per_week: float = 0.0,
    strategy_entries: float = 0.0,
    strategy_exits: float = 0.0,
    strategy_wins: float = 0.0,
    strategy_losses: float = 0.0,
    strategy_win_pct: float = 0.0,
    strategy_loss_pct: float = 0.0,
    strategy_win_pct_alloc: float = 0.0,
    strategy_loss_pct_alloc: float = 0.0,
    order_net_exp: float = 0.0,
    fill_shares: float = 0.0,
    fill_value: float = 0.0,
    position_side: float = 0.0,
    commission_lifetime_sum: float = 0.0,
    row_maps=None,
    own_equity: float = 0.0,
    account_equity: float = 0.0,
    stop_limit_fill: float = 0.0,
) -> float:
    data_bar = formula_bar if formula_bar >= 0 else bar
    n = len(node_ops)
    vals = np.empty(n, dtype=np.float64)
    for i in range(n):
        op = int(node_ops[i])
        if op == codes.OP_CONST:
            vals[i] = float(node_values[i])
            continue
        if op == codes.OP_LOOKUP:
            mid = int(node_matrix_ids[i])
            row = data_bar
            if row >= 0 and row_maps is not None and len(row_maps[mid]) != 0:
                row = row_maps[mid][row]
            vals[i] = float(matrix_stack[mid][row, j]) if row >= 0 else np.nan
            continue
        if op == codes.OP_LOOKUP_OFFSET:
            mid = int(node_matrix_ids[i])
            off = int(node_values[i])
            bb = -1
            if data_bar >= 0:
                bb = data_bar - off if row_maps is None else own_lag_row(row_maps, len(matrix_stack), j, data_bar, off)
            if bb >= 0:
                row = bb if row_maps is None or len(row_maps[mid]) == 0 else row_maps[mid][bb]
                vals[i] = float(matrix_stack[mid][row, j]) if row >= 0 else np.nan
            else:
                vals[i] = np.nan
            continue
        if op == codes.OP_RUNTIME_BARS_HELD:
            vals[i] = float(bars_held)
            continue
        if op == codes.OP_RUNTIME_FILL_PRICE:
            vals[i] = float(fill_price)
            continue
        if op == codes.OP_RUNTIME_FILL_SHARES:
            vals[i] = float(fill_shares)
            continue
        if op == codes.OP_RUNTIME_FILL_VALUE:
            vals[i] = float(fill_value)
            continue
        if op == codes.OP_RUNTIME_NET_EXP:
            vals[i] = float(net_exp)
            continue
        if op == codes.OP_RUNTIME_ORDER_NET_EXP:
            vals[i] = float(order_net_exp)
            continue
        if op == codes.OP_RUNTIME_LONG_EXP:
            vals[i] = float(long_exp)
            continue
        if op == codes.OP_RUNTIME_SHORT_EXP:
            vals[i] = float(short_exp)
            continue
        if op == codes.OP_RUNTIME_GROSS_EXP:
            vals[i] = float(gross_exp)
            continue
        if op == codes.OP_RUNTIME_POS_COUNT:
            vals[i] = float(pos_count)
            continue
        if op == codes.OP_RUNTIME_PENDING_COUNT:
            vals[i] = float(pending_count)
            continue
        if op == codes.OP_RUNTIME_EQUITY:
            vals[i] = float(equity)
            continue
        if op == codes.OP_RUNTIME_CASH:
            vals[i] = float(cash)
            continue
        if op == codes.OP_RUNTIME_CORE_PNL:
            vals[i] = float(core_pnl)
            continue
        if op == codes.OP_RUNTIME_COMMISSION_LIFETIME_SUM:
            vals[i] = float(commission_lifetime_sum)
            continue
        if op == codes.OP_RUNTIME_IS_EXIT:
            vals[i] = float(is_exit)
            continue
        if op == codes.OP_RUNTIME_STOP_LIMIT_FILL:
            vals[i] = float(stop_limit_fill)
            continue
        if op == codes.OP_RUNTIME_STRATEGY_EQUITY:
            vals[i] = float(strategy_equity)
            continue
        if op == codes.OP_RUNTIME_STRATEGY_DRAWDOWN:
            vals[i] = float(strategy_drawdown)
            continue
        if op == codes.OP_RUNTIME_OWN_EQUITY:
            vals[i] = float(own_equity)
            continue
        if op == codes.OP_RUNTIME_ACCOUNT_EQUITY:
            vals[i] = float(account_equity)
            continue
        if op == codes.OP_RUNTIME_STRATEGY_M2M:
            vals[i] = float(strategy_m2m)
            continue
        if op == codes.OP_RUNTIME_STRATEGY_MAE:
            vals[i] = float(strategy_mae)
            continue
        if op == codes.OP_RUNTIME_STRATEGY_MFE:
            vals[i] = float(strategy_mfe)
            continue
        if op == codes.OP_RUNTIME_STRATEGY_DRAWDOWN_DLR:
            vals[i] = float(strategy_drawdown_dlr)
            continue
        if op == codes.OP_RUNTIME_STRATEGY_DRAWDOWN_BARS:
            vals[i] = float(strategy_drawdown_bars)
            continue
        if op == codes.OP_RUNTIME_STRATEGY_BARS_PER_YEAR:
            vals[i] = float(strategy_bars_per_year)
            continue
        if op == codes.OP_RUNTIME_STRATEGY_BARS_PER_QUARTER:
            vals[i] = float(strategy_bars_per_quarter)
            continue
        if op == codes.OP_RUNTIME_STRATEGY_BARS_PER_MONTH:
            vals[i] = float(strategy_bars_per_month)
            continue
        if op == codes.OP_RUNTIME_STRATEGY_BARS_PER_WEEK:
            vals[i] = float(strategy_bars_per_week)
            continue
        if op == codes.OP_RUNTIME_STRATEGY_ENTRIES:
            vals[i] = float(strategy_entries)
            continue
        if op == codes.OP_RUNTIME_STRATEGY_EXITS:
            vals[i] = float(strategy_exits)
            continue
        if op == codes.OP_RUNTIME_STRATEGY_WINS:
            vals[i] = float(strategy_wins)
            continue
        if op == codes.OP_RUNTIME_STRATEGY_LOSSES:
            vals[i] = float(strategy_losses)
            continue
        if op == codes.OP_RUNTIME_STRATEGY_WIN_PCT:
            vals[i] = float(strategy_win_pct)
            continue
        if op == codes.OP_RUNTIME_STRATEGY_LOSS_PCT:
            vals[i] = float(strategy_loss_pct)
            continue
        if op == codes.OP_RUNTIME_STRATEGY_WIN_PCT_ALLOC:
            vals[i] = float(strategy_win_pct_alloc)
            continue
        if op == codes.OP_RUNTIME_STRATEGY_LOSS_PCT_ALLOC:
            vals[i] = float(strategy_loss_pct_alloc)
            continue
        if op == codes.OP_RUNTIME_T_PROFIT:
            vals[i] = float(t_profit)
            continue
        if op == codes.OP_RUNTIME_T_BARS_HELD:
            vals[i] = float(t_bars_held)
            continue
        if op == codes.OP_RUNTIME_EXIT_NUM:
            vals[i] = float(exit_num)
            continue
        if op == codes.OP_RUNTIME_FILL_QTY:
            vals[i] = float(fill_qty)
            continue
        if op == codes.OP_RUNTIME_MAE:
            vals[i] = float(mae)
            continue
        if op == codes.OP_RUNTIME_MFE:
            vals[i] = float(mfe)
            continue
        if op == codes.OP_RUNTIME_HIGH_SINCE_ENTRY:
            vals[i] = float(high_since_entry)
            continue
        if op == codes.OP_RUNTIME_LOW_SINCE_ENTRY:
            vals[i] = float(low_since_entry)
            continue
        if op == codes.OP_RUNTIME_CLOSE_HIGH_SINCE_ENTRY:
            vals[i] = float(close_high_since_entry)
            continue
        if op == codes.OP_RUNTIME_CLOSE_LOW_SINCE_ENTRY:
            vals[i] = float(close_low_since_entry)
            continue
        if op == codes.OP_RUNTIME_POSITION_SHARES:
            vals[i] = float(position_shares)
            continue
        if op == codes.OP_RUNTIME_POSITION_SIDE:
            vals[i] = float(position_side)
            continue
        if op == codes.OP_RUNTIME_UNREALIZED_PNL:
            vals[i] = float(unrealized_pnl)
            continue
        if op == codes.OP_RUNTIME_UNREALIZED_PCT:
            vals[i] = float(unrealized_pct)
            continue
        if op == codes.OP_IF_ELSE:
            cond = vals[int(node_children[i, 0])]
            a = vals[int(node_children[i, 1])]
            b = vals[int(node_matrix_ids[i])]
            if node_values[i] == 1.0:  # lowering's missing-value test (Min/Max/nz)
                vals[i] = b if np.isnan(cond) else a
            else:
                vals[i] = if_value(cond, a, b)
            continue
        if op == codes.OP_NOT:
            a = vals[int(node_children[i, 0])]
            vals[i] = logical_not(a)
            continue
        if op == codes.OP_NEG:
            vals[i] = -vals[int(node_children[i, 0])]
            continue
        a = vals[int(node_children[i, 0])]
        b = vals[int(node_children[i, 1])]
        vals[i] = _apply_op(op, a, b)
        if node_values[i] == 1.0:
            # float32 arithmetic of float32 matrix values (see flatten_expr)
            vals[i] = float(np.float32(vals[i]))
    return float(vals[n - 1])


@njit(cache=True)
def eval_flatexpr_batch_symbols(
    node_ops,
    node_values,
    node_children,
    node_matrix_ids,
    bar: int,
    n_symbols: int,
    bars_held: int,
    fill_price: float,
    matrix_stack,
    net_exp: float,
    long_exp: float,
    short_exp: float,
    gross_exp: float,
    pos_count: int,
    pending_count: int,
    equity: float,
    cash: float,
    core_pnl: float,
    is_exit: float = 0.0,
    strategy_equity: float = 0.0,
    strategy_drawdown: float = 0.0,
    t_profit: float = 0.0,
    t_bars_held: float = 0.0,
    exit_num: float = 0.0,
    fill_qty: float = 0.0,
    mae: float = 0.0,
    mfe: float = 0.0,
    high_since_entry: float = np.nan,
    low_since_entry: float = np.nan,
    close_high_since_entry: float = np.nan,
    close_low_since_entry: float = np.nan,
    position_shares: float = 0.0,
    formula_bar: int = -1,
    unrealized_pnl: float = 0.0,
    unrealized_pct: float = 0.0,
    strategy_m2m: float = 0.0,
    strategy_mae: float = 0.0,
    strategy_mfe: float = 0.0,
    strategy_drawdown_dlr: float = 0.0,
    strategy_drawdown_bars: float = 0.0,
    strategy_bars_per_year: float = 0.0,
    strategy_bars_per_quarter: float = 0.0,
    strategy_bars_per_month: float = 0.0,
    strategy_bars_per_week: float = 0.0,
    strategy_entries: float = 0.0,
    strategy_exits: float = 0.0,
    strategy_wins: float = 0.0,
    strategy_losses: float = 0.0,
    strategy_win_pct: float = 0.0,
    strategy_loss_pct: float = 0.0,
    strategy_win_pct_alloc: float = 0.0,
    strategy_loss_pct_alloc: float = 0.0,
    order_net_exp: float = 0.0,
    position_side: float = 0.0,
    row_maps=None,
):
    out = np.empty(n_symbols, dtype=np.float64)
    for j in range(n_symbols):
        out[j] = eval_flatexpr_scalar(
            node_ops,
            node_values,
            node_children,
            node_matrix_ids,
            bar,
            j,
            bars_held,
            fill_price,
            matrix_stack,
            net_exp,
            long_exp,
            short_exp,
            gross_exp,
            pos_count,
            pending_count,
            equity,
            cash,
            core_pnl,
            is_exit,
            strategy_equity,
            strategy_drawdown,
            t_profit,
            t_bars_held,
            exit_num,
            fill_qty,
            mae,
            mfe,
            high_since_entry,
            low_since_entry,
            close_high_since_entry,
            close_low_since_entry,
            position_shares,
            formula_bar,
            unrealized_pnl,
            unrealized_pct,
            strategy_m2m,
            strategy_mae,
            strategy_mfe,
            strategy_drawdown_dlr,
            strategy_drawdown_bars,
            strategy_bars_per_year,
            strategy_bars_per_quarter,
            strategy_bars_per_month,
            strategy_bars_per_week,
            strategy_entries,
            strategy_exits,
            strategy_wins,
            strategy_losses,
            strategy_win_pct,
            strategy_loss_pct,
            strategy_win_pct_alloc,
            strategy_loss_pct_alloc,
            order_net_exp,
            0.0,
            0.0,
            position_side,
            row_maps=row_maps,
        )
    return out


__all__ = [
    "truthy",
    "resolve_ambiguity",
    "can_same_bar_exit_after_intrabar_entry",
    "eval_flatexpr_batch_symbols",
    "eval_flatexpr_scalar",
]
