"""Bar-by-bar parity between the Python loop and the spike kernel.

``run_parity(build)`` runs one ``run_backtest`` with two hooks: the setup hook
builds the kernel's program and initial state from the loop's setup, and the
per-bar digest hook records a projection of everything the loop carries. The
kernel then replays the same bars one at a time and every projection, the
trades, the equity curves and the runtime warnings must be equal bit for bit
(NaN payloads are not compared). The projection covers ``SimulationState`` and
the loop-carried locals the kernel models (plan section 12).
"""
from __future__ import annotations

import copy
import sys
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

import photontest.engine.run as run_module
from photontest.engine.core import layout as L
from photontest.engine.core import program as prog
from photontest.engine.core.bridge import Runner
from photontest.engine.driver_accounting import reconcile_account_events

_KIND = {"": 0, "market": 1, "limit": 2, "stop": 3, "eod": 4, "end_of_data": 5, "pyramid_trailing_stop": 6, "rebalance_trim": 7, "exit_drain": 8,
         "maintenance_liquidation": 9, "data_ended": 10}

# name -> (loop getter(state, frame_locals), kernel getter(St))
_FIELDS: dict[str, tuple[Callable, Callable]] = {
    "cash": (lambda s, f: s.cash[:1], lambda k: k.A[L.A_CASH:L.A_CASH + 1]),
    "active": (lambda s, f: s.active, lambda k: k.I[L.I_ACTIVE]),
    "shares": (lambda s, f: s.shares, lambda k: k.F[L.F_SHARES]),
    "fill_price": (lambda s, f: s.fill_price, lambda k: k.F[L.F_FILL]),
    "fill_price_exec": (lambda s, f: s.fill_price_exec, lambda k: k.F[L.F_FILL_EXEC]),
    "prev_exit_stop": (lambda s, f: s.prev_exit_stop if s.prev_exit_stop is not None else np.empty((0,0)), lambda k: k.PXS),
    "prev_exit_limit": (lambda s, f: s.prev_exit_limit if s.prev_exit_limit is not None else np.empty((0,0)), lambda k: k.PXL),
    "prev_exit_stop_row": (lambda s, f: s.prev_exit_stop_row if s.prev_exit_stop_row is not None else np.empty((0,0),np.int64), lambda k: k.PXS_ROW),
    "prev_exit_limit_row": (lambda s, f: s.prev_exit_limit_row if s.prev_exit_limit_row is not None else np.empty((0,0),np.int64), lambda k: k.PXL_ROW),
    "entry_trade_value_open": (lambda s, f: f['entry_trade_value_open'], lambda k: k.TV_IN),
    "last_trade_reason": (lambda s, f: f['last_trade_reason'], lambda k: k.TV_REASON),
    "bars_held": (lambda s, f: s.bars_held, lambda k: k.I[L.I_BARS_HELD]),
    "entry_bar_idx": (lambda s, f: s.entry_bar_idx, lambda k: k.I[L.I_ENTRY_BAR]),
    "entry_fill_qty": (lambda s, f: s.entry_fill_qty, lambda k: k.F[L.F_ENTRY_QTY]),
    "exit_num": (lambda s, f: s.exit_num, lambda k: k.I[L.I_EXIT_NUM]),
    "high_since_entry": (lambda s, f: s.high_since_entry, lambda k: k.F[L.F_HI]),
    "low_since_entry": (lambda s, f: s.low_since_entry, lambda k: k.F[L.F_LO]),
    "close_high_since_entry": (lambda s, f: s.close_high_since_entry, lambda k: k.F[L.F_CHI]),
    "close_low_since_entry": (lambda s, f: s.close_low_since_entry, lambda k: k.F[L.F_CLO]),
    "pend_entry": (lambda s, f: s.pend_entry, lambda k: k.I[L.I_PEND]),
    "pend_entry_age": (lambda s, f: s.pend_entry_age, lambda k: k.I[L.I_PEND_AGE]),
    "pend_entry_stop_px": (lambda s, f: s.pend_entry_stop_px, lambda k: k.F[L.F_P_STOP]),
    "pend_entry_limit_px": (lambda s, f: s.pend_entry_limit_px, lambda k: k.F[L.F_P_LIMIT]),
    "pend_entry_limit_extra": (lambda s, f: s.pend_entry_limit_extra, lambda k: k.F[L.F_P_EXTRA]),
    "pend_entry_shares": (lambda s, f: s.pend_entry_shares, lambda k: k.F[L.F_P_SHARES]),
    "pend_next_open_exits": (lambda s, f: s.pend_next_open_exits, lambda k: k.I[L.I_P_EXIT]),
    "pend_next_open_exit_qty_pct": (lambda s, f: s.pend_next_open_exit_qty_pct,
                                    lambda k: k.F[L.F_PX_QPCT]),
    "exited_this_bar": (lambda s, f: s.exited_this_bar, lambda k: k.I[L.I_EXITED]),
    "exited_any_this_bar": (lambda s, f: s.exited_any_this_bar, lambda k: k.X_ANY),
    "was_active_prev_close": (lambda s, f: s.was_active_prev_close, lambda k: k.I[L.I_WAS_ACTIVE]),
    "realized_pnl": (lambda s, f: f["realized_pnl"], lambda k: k.SF[L.SF_REALIZED]),
    "cum_commission_paid": (lambda s, f: f["cum_commission_paid"], lambda k: k.SF[L.SF_CUM_COMM]),
    "entry_commission_open": (lambda s, f: f["entry_commission_open"], lambda k: k.F[L.F_E_COMM]),
    "entry_allocation_open": (lambda s, f: f["entry_allocation_open"], lambda k: k.F[L.F_E_ALLOC]),
    "entry_fraction_allocation_open": (lambda s, f: f["entry_fraction_allocation_open"], lambda k: k.F[L.F_E_FRAC_ALLOC]),
    "entry_qty_price_open": (lambda s, f: f["entry_qty_price_open"], lambda k: k.F[L.F_E_QPX]),
    "raw_entry_open": (lambda s, f: f["raw_entry_open"], lambda k: k.F[L.F_E_RAW]),
    "entry_kind_open": (
        lambda s, f: np.vectorize(lambda v: _KIND[str(v or "")], otypes=[np.int64])(f["entry_kind_open"]),
        lambda k: k.I[L.I_E_KIND]),
    "pend_entry_priority": (lambda s, f: f["pend_entry_priority"], lambda k: k.I[L.I_P_PRIO]),
    "pending_qty_price_reference": (lambda s, f: f["pending_qty_price_reference"],
                                    lambda k: k.F[L.F_P_QREF]),
    "pending_owner_expiry_row": (lambda s, f: f["pending_owner_expiry_row"],
                                 lambda k: k.I[L.I_P_OWNER_EXP]),
    "scheduled_exit_stop_owner_key": (lambda s, f: f["scheduled_exit_stop_owner_key"],
                                      lambda k: k.I[L.I_SX_STOP_KEY]),
    "scheduled_exit_limit_owner_key": (lambda s, f: f["scheduled_exit_limit_owner_key"],
                                       lambda k: k.I[L.I_SX_LIMIT_KEY]),
    "scheduled_exit_stop_px": (lambda s, f: f["scheduled_exit_stop_px"], lambda k: k.F[L.F_SX_STOP_PX]),
    "scheduled_exit_limit_px": (lambda s, f: f["scheduled_exit_limit_px"], lambda k: k.F[L.F_SX_LIMIT_PX]),
    "scheduled_exit_stop_qty_pct": (lambda s, f: f["scheduled_exit_stop_qty_pct"],
                                    lambda k: k.F[L.F_SX_STOP_Q]),
    "scheduled_exit_limit_qty_pct": (lambda s, f: f["scheduled_exit_limit_qty_pct"],
                                     lambda k: k.F[L.F_SX_LIMIT_Q]),
    "entry_was_reduced": (lambda s, f: f["entry_was_reduced"], lambda k: k.I[L.I_REDUCED]),
    "entry_target_shares": (lambda s, f: f["entry_target_shares"], lambda k: k.F[L.F_TARGET_SH]),
    "last_trade_profit": (lambda s, f: f["last_trade_profit"], lambda k: k.F[L.F_LAST_PROFIT]),
    "last_trade_bars_held": (lambda s, f: f["last_trade_bars_held"], lambda k: k.F[L.F_LAST_BARS]),
    "strat_equity_live": (lambda s, f: f["strat_equity_live"], lambda k: k.SF[L.SF_EQ_LIVE]),
    "cash_strat": (lambda s, f: s.cash_strat if s.cash_strat is not None else np.full(s.active.shape[0], np.nan),
                   lambda k: k.SF[L.SF_CASH]),
    "strat_equity_peak": (lambda s, f: f["strat_equity_peak"], lambda k: k.SF[L.SF_EQ_PEAK]),
    "strat_drawdown_bars": (lambda s, f: f["strat_drawdown_bars"], lambda k: k.SI[L.SI_DD_BARS]),
    "_strat_scores": (lambda s, f: f["_strat_scores"], lambda k: k.SF[L.SF_SCORE]),
    "prev_close_equity_strat": (lambda s, f: f["prev_close_equity_strat"],
                                lambda k: k.SF[L.SF_PREV_CLOSE_EQ]),
    "prev_close_equity_portfolio": (lambda s, f: [f["prev_close_equity_portfolio"]],
                                    lambda k: k.A[L.A_PREV_CLOSE_EQ:L.A_PREV_CLOSE_EQ + 1]),
    "rt_statistics": (lambda s, f: f['rt_statistics'], lambda k: k.SF[L.SF_RT_STATS:L.SF_RT_STATS+11]),
    "rt_investment": (lambda s, f: f["rt_investment"], lambda k: k.RINV),
    "rt_account_statistics": (lambda s, f: f['rt_account_statistics'], lambda k: k.A[L.A_RT_STATS:L.A_RT_STATS+11]),
    "rt_group_statistics": (lambda s, f: f["rt_group_statistics"], lambda k: k.GRS),
    "rt_stat_history": (lambda s, f: f["rt_stat_history"], lambda k: k.RTH),
    "rt_account_history": (lambda s, f: f["rt_account_history"], lambda k: k.RTHA),
    "rt_group_history": (lambda s, f: f["rt_group_history"], lambda k: k.RTHG),
    "rt_stat_history_rows": (lambda s, f: f["rt_stat_history_rows"], lambda k: k.RTHR),
    "prev_period_entries": (lambda s, f: f["prev_period_entries"], lambda k: k.SI[L.SI_PREV_ENTRIES]),
    "prev_period_exits": (lambda s, f: f["prev_period_exits"], lambda k: k.SI[L.SI_PREV_EXITS]),
    "prev_period_wins": (lambda s, f: f["prev_period_wins"], lambda k: k.SI[L.SI_PREV_WINS]),
    "prev_period_losses": (lambda s, f: f["prev_period_losses"], lambda k: k.SI[L.SI_PREV_LOSSES]),
    "prev_period_win_pct": (lambda s, f: f["prev_period_win_pct"], lambda k: k.SF[L.SF_PREV_WIN_PCT]),
    "prev_period_loss_pct": (lambda s, f: f["prev_period_loss_pct"], lambda k: k.SF[L.SF_PREV_LOSS_PCT]),
    "prev_period_win_pct_alloc": (lambda s, f: f["prev_period_win_pct_alloc"],
                                  lambda k: k.SF[L.SF_PREV_WIN_PCT_ALLOC]),
    "prev_period_loss_pct_alloc": (lambda s, f: f["prev_period_loss_pct_alloc"],
                                   lambda k: k.SF[L.SF_PREV_LOSS_PCT_ALLOC]),
    "new_entries_bar_strat": (lambda s, f: f["new_entries_bar_strat"], lambda k: k.SI[L.SI_NEW_ENTRIES]),
    "new_entries_bar": (lambda s, f: [f["new_entries_bar"]],
                        lambda k: k.AI[L.AI_NEW_ENTRIES:L.AI_NEW_ENTRIES + 1]),
    "last_strategy_budget_owner": (lambda s, f: f["last_strategy_budget_owner"],
                                   lambda k: k.SI[L.SI_LAST_BUDGET_OWNER]),
    "last_test_budget_owner": (lambda s, f: [f["last_test_budget_owner"]],
                               lambda k: k.AI[L.AI_LAST_TEST_OWNER:L.AI_LAST_TEST_OWNER + 1]),
    "order_priority_counter": (lambda s, f: [f["order_priority_counter"]],
                               lambda k: k.AI[L.AI_ORDER_COUNTER:L.AI_ORDER_COUNTER + 1]),
    "long_val_open": (lambda s, f: [f["long_val_open"]], lambda k: k.A[L.A_LONG_OPEN:L.A_LONG_OPEN + 1]),
    "short_val_open": (lambda s, f: [f["short_val_open"]], lambda k: k.A[L.A_SHORT_OPEN:L.A_SHORT_OPEN + 1]),
    "core_pnl": (lambda s, f: [f["core_pnl"]], lambda k: k.A[L.A_CORE_PNL:L.A_CORE_PNL + 1]),
    "eq_open": (lambda s, f: [f["eq_open"]], lambda k: k.A[L.A_EQ_OPEN:L.A_EQ_OPEN + 1]),
    "eq_mtm": (lambda s, f: [f["eq_mtm"]], lambda k: k.A[L.A_EQ_MTM:L.A_EQ_MTM + 1]),
    "eq_base_combined": (lambda s, f: [f["eq_base_combined"]], lambda k: k.A[L.A_EQ_BASE:L.A_EQ_BASE + 1]),
    "entry_budget_base_combined": (
        lambda s, f: [np.nan if f.get("entry_budget_base_combined") is None else f["entry_budget_base_combined"]],
        lambda k: k.A[L.A_BUDGET:L.A_BUDGET + 1]),
    "new_exposure_blocked": (lambda s, f: [int(bool(f["new_exposure_blocked"]))],
                             lambda k: k.AI[L.AI_BLOCKED:L.AI_BLOCKED + 1]),
    "cap_ruin_warned": (lambda s, f: [int(bool(f["_cap_ruin_warned"][0]))],
                        lambda k: k.AI[L.AI_CAP_WARNED:L.AI_CAP_WARNED + 1]),
    "lev_bp_warned": (lambda s, f: [int(bool(f["_lev_bp_warned"][0]))],
                      lambda k: k.AI[L.AI_LEV_WARNED:L.AI_LEV_WARNED + 1]),
    "last_observed_close_marks": (
        lambda s, f: (f["last_observed_close_marks"] if f["last_observed_close_marks"] is not None
                      else np.full(s.active.shape[1], np.nan)),
        lambda k: k.MK),
    "group_entry_counts": (lambda s, f: _group_book(f["group_entry_counts"]), lambda k: k.GE[L.GE_COUNT]),
    "group_entry_allowances": (lambda s, f: _group_book(f["group_entry_allowances"]),
                               lambda k: k.GE[L.GE_ALLOW]),
    "entry_category": (lambda s, f: (s.entry_category if s.entry_category is not None
                                     else np.zeros(s.active.shape, np.int64)),
                       lambda k: k.I[L.I_ECAT]),
    "cat_counts": (lambda s, f: np.asarray(f["cat_counts"], np.int64), lambda k: k.CC),
    "latent_entry": (lambda s, f: s.latent_entry, lambda k: k.I[L.I_LAT]),
    "latent_entry_age": (lambda s, f: s.latent_entry_age, lambda k: k.I[L.I_LAT_AGE]),
    "latent_entry_shares": (lambda s, f: s.latent_entry_shares, lambda k: k.F[L.F_LAT_SH]),
    "latent_signal_bar": (lambda s, f: s.latent_signal_bar, lambda k: k.I[L.I_LAT_SIG]),
    "latent_entry_qref": (lambda s, f: s.latent_entry_qref, lambda k: k.F[L.F_LAT_QREF]),
    "pyramid_level": (lambda s, f: s.pyramid_level, lambda k: k.I[L.I_PYR_LVL]),
    "pend_exit_drain": (lambda s, f: s.pend_exit_drain, lambda k: k.F[L.F_XDRAIN]),
    "pend_entry_unfilled_qty": (lambda s, f: s.pend_entry_unfilled_qty, lambda k: k.F[L.F_P_UNFILLED]),
    "roll_accrued_open": (lambda s, f: f["roll_accrued_open"], lambda k: k.F[L.F_ROLL_ACC]),
    "funding_accrued_open": (lambda s, f: f["funding_accrued_open"], lambda k: k.F[L.F_FUND_ACC]),
    "ledger_component_totals": (
        lambda s, f: [(s.ledger_component_totals or {}).get(c, np.nan) for c in L.LCT_NAMES],
        lambda k: k.A[L.A_LCT:L.A_LCT + len(L.LCT_NAMES)]),
    "ledger_component_order": (
        lambda s, f: [list(s.ledger_component_totals or {}).index(c) if c in (s.ledger_component_totals or {})
                      else -1 for c in L.LCT_NAMES],
        lambda k: k.AI[L.AI_LCT_RANK:L.AI_LCT_RANK + len(L.LCT_NAMES)]),
    "tracker_analytic_carry": (lambda s, f: f["tracker_analytic_carry"], lambda k: k.SF[L.SF_TRK_CARRY]),
    "cum_exogenous_carry": (lambda s, f: [f["cum_exogenous_carry"]], lambda k: k.A[L.A_EXO:L.A_EXO + 1]),
    "pyramid_best_px": (lambda s, f: s.pyramid_best_px, lambda k: k.F[L.F_PYR_BEST]),
    "exp_group_long_val": (lambda s, f: _group_book(f["exp_group_long_val"]), lambda k: k.EG[L.EG_L]),
    "exp_group_short_val": (lambda s, f: _group_book(f["exp_group_short_val"]), lambda k: k.EG[L.EG_S]),
    "trade_mae": (lambda s, f: s.trade_mae if s.trade_mae is not None else np.zeros(s.active.shape),
                  lambda k: k.F[L.F_MAE]),
    "trade_mfe": (lambda s, f: s.trade_mfe if s.trade_mfe is not None else np.zeros(s.active.shape),
                  lambda k: k.F[L.F_MFE]),
    "maintenance_exit_pending": (
        lambda s, f: (s.maintenance_exit_pending if s.maintenance_exit_pending is not None
                      else np.zeros(s.active.shape, np.int64)),
        lambda k: k.I[L.I_MX_PEND]),
    "maintenance_exit_attempts": (
        lambda s, f: (s.maintenance_exit_attempts if s.maintenance_exit_attempts is not None
                      else np.zeros(s.active.shape, np.int64)),
        lambda k: k.I[L.I_MX_ATT]),
    "maintenance_terminal": (lambda s, f: [L.MX_TERM_NAMES.index(s.maintenance_terminal_status)],
                             lambda k: k.AI[L.AI_MX_TERM:L.AI_MX_TERM + 1]),
    "maintenance_decisions_count": (lambda s, f: [len(s.maintenance_decisions or [])],
                                    lambda k: [int(np.count_nonzero(k.MD[:, L.MD_STATUS] >= 0))]),
    "liq_warned": (lambda s, f: [int(bool(f["_liq_warned"][0]))],
                   lambda k: k.AI[L.AI_LIQ_WARNED:L.AI_LIQ_WARNED + 1]),
}


_PYTHON_WARNINGS = {prog.SIDE2_DEGRADED_MESSAGE, "capital_sizing_equity_nonpositive", prog.LEV_BP_MESSAGE}


def _group_book(values: Any) -> np.ndarray:
    """The loop's per-group array as float64, padded like the kernel's (2, max(G, 1)) book."""
    arr = np.asarray(values, dtype=np.float64)
    return arr if arr.size else np.zeros(1)
_CAP_FIELDS = {
    "cap_position_counts": ("stats_group_cap_position_counts", L.CB_POS),
    "cap_new_counts": ("stats_group_cap_new_counts", L.CB_NEW),
    "cap_long_values": ("stats_group_cap_long_values", L.CB_LV),
    "cap_short_values": ("stats_group_cap_short_values", L.CB_SV),
}


def _canonical(value: Any) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype.kind == "b":
        return arr.astype(np.int64)
    if arr.dtype.kind in "iu":
        return arr.astype(np.int64)
    arr = arr.astype(np.float64)
    bits = arr.view(np.int64).copy()
    bits[np.isnan(arr)] = 0x7FF8000000000000
    return bits


def _rank(seq: np.ndarray) -> np.ndarray:
    """Dict order of the present cells (seq >= 0) as ranks 0.., -1 absent."""
    out = np.full(seq.shape, -1, np.int64)
    cells = np.argwhere(seq >= 0)
    order = np.argsort(seq[seq >= 0], kind="stable")
    for rank, k in enumerate(order):
        out[tuple(cells[k])] = rank
    return out


def _dict_planes(values: dict, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    plane = np.full(shape, np.nan)
    rank = np.full(shape, -1, np.int64)
    for k, (key, value) in enumerate(values.items()):
        plane[key] = value
        rank[key] = k
    return plane, rank


def project_target_loop(ts: Any) -> dict[str, np.ndarray]:
    """The target state as the kernel's planes and logs can show it after every bar."""
    shape = ts.sides.shape
    prior, prior_rank = _dict_planes(ts.prior_targets, shape)
    work, work_rank = _dict_planes(ts.working_orders, shape)
    lots = [float(x) for (si, j), items in ts.lots.items()
            for x in (si, j, len(items), *(v for lot in items for v in (
                lot.side, lot.quantity, lot.formula_price, lot.execution_price, lot.opened_bar,
                lot.entry_commission, lot.dividends)))]
    return {
        "target_sides": _canonical(ts.sides), "target_prior": _canonical(prior),
        "target_prior_rank": _canonical(prior_rank), "target_working": _canonical(work),
        "target_working_rank": _canonical(work_rank), "target_lots": _canonical(np.asarray(lots)),
        "target_counts": _canonical([len(ts.decisions), len(ts.adjustments), len(ts.orders), len(ts.fills),
                                     len(ts.episodes)]),
    }


def project_target_kernel(P: prog.Program, St: L.State) -> dict[str, np.ndarray]:
    I, F = St.I, St.F
    lots = []
    seq = I[L.I_LOT_SEQ]
    for si, j in sorted(np.argwhere(seq >= 0).tolist(), key=lambda c: seq[c[0], c[1]]):
        items, k = [], int(I[L.I_LOT_HEAD, si, j])
        while k >= 0:
            row = St.LOT[k]
            items.extend(float(row[c]) for c in (L.LT_SIDE, L.LT_Q, L.LT_FPX, L.LT_XPX, L.LT_BAR, L.LT_COMM, L.LT_DIV))
            k = int(row[L.LT_NEXT])
        lots.extend([float(si), float(j), float(len(items) // 7), *items])
    on_p, on_w = I[L.I_TPRIOR_SEQ] >= 0, I[L.I_TWORK_SEQ] >= 0
    return {
        "target_sides": _canonical(np.where(P.TGT[:, None], I[L.I_TSIDE], 0)),
        "target_prior": _canonical(np.where(on_p, F[L.F_TPRIOR], np.nan)),
        "target_prior_rank": _canonical(_rank(I[L.I_TPRIOR_SEQ])),
        "target_working": _canonical(np.where(on_w, F[L.F_TWORK], np.nan)),
        "target_working_rank": _canonical(_rank(I[L.I_TWORK_SEQ])),
        "target_lots": _canonical(np.asarray(lots)),
        "target_counts": _canonical([St.AI[L.AI_NTD], St.AI[L.AI_NTADJ], St.AI[L.AI_NTORD], St.AI[L.AI_NTF],
                                     St.AI[L.AI_NTE]]),
    }


def kernel_target_state(P: prog.Program, St: L.State, loc: dict[str, Any]) -> Any:
    """The TargetState the bridge would write back, built on a fresh empty one."""
    from types import SimpleNamespace

    from photontest.engine.target_state import TargetState

    ts = TargetState.allocate(strategy_mask=np.asarray(P.TGT), n_symbols=P.N)
    prog.target_records(P, St, dict(loc, state=SimpleNamespace(target_state=ts)))
    return ts


def target_difference(loop: Any, kernel: Any) -> str | None:
    from photontest.engine.state_digest import state_digest

    for name in ("sides", "lots", "prior_targets", "working_orders", "decisions", "adjustments",
                 "adjustment_context", "orders", "fills", "episodes"):
        a, b = getattr(loop, name), getattr(kernel, name)
        if state_digest(a) == state_digest(b):
            continue
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                return f"target {name}: {len(a)} vs {len(b)}"
            for k, (x, y) in enumerate(zip(a, b)):
                if state_digest(x) != state_digest(y):
                    return f"target {name}[{k}]: {x!r} vs {y!r}"
        if isinstance(a, dict) and isinstance(b, dict):
            if list(a) != list(b):
                return f"target {name} keys differ"
            for key in a:
                if state_digest(a[key]) != state_digest(b[key]):
                    return f"target {name}[{key!r}]: {a[key]!r} vs {b[key]!r}"
        return f"target {name} differs"
    return None


def project_loop(state: Any, frame_locals: dict[str, Any], bar: int, groups: int) -> dict[str, np.ndarray]:
    out = {name: _canonical(get(state, frame_locals)) for name, (get, _) in _FIELDS.items()}
    if getattr(state, "target_state", None) is not None:
        out.update(project_target_loop(state.target_state))
    out["equity_row"] = _canonical(state.equity_curves[bar])
    out["net_row"] = _canonical(state.strategy_net_equity_curves[bar])
    out["exposure_row"] = _canonical(state.exposure_notional[bar])
    if state.beta_exposure_series is not None:
        row = state.beta_exposure_series[-1]
        out["beta_row"] = _canonical([row["net_beta_exposure"], row["gross_beta_exposure"],
                                      row["unknown_beta_notional"]])
        counts = state.beta_constraint_counts
        out["beta_counts"] = _canonical([counts["constrained_order_count"], counts["missing_beta_block_count"]])
    if frame_locals.get("next_close_equity_base_history") is not None:
        out["nc_eq_row"] = _canonical(frame_locals["next_close_equity_base_history"][bar])
        out["nc_cash_row"] = _canonical(frame_locals["next_close_cash_base_history"][bar])
    if groups:
        for name, (local, _) in _CAP_FIELDS.items():
            out[name] = _canonical(frame_locals[local])
    return out


def project_kernel(St: L.State, bar: int, groups: int, P: prog.Program | None = None) -> dict[str, np.ndarray]:
    out = {name: _canonical(get(St)) for name, (_, get) in _FIELDS.items()}
    if P is not None and P.TGT_ON:
        out.update(project_target_kernel(P, St))
    out["equity_row"] = _canonical(St.EQ[bar])
    out["net_row"] = _canonical(St.NET[bar])
    out["exposure_row"] = _canonical(St.EXP[bar])
    if St.BX.shape[0] == St.EQ.shape[0]:  # beta_calculation keeps a per-bar row
        out["beta_row"] = _canonical(St.BX[bar])
        out["beta_counts"] = _canonical(St.AI[L.AI_BETA_CON:L.AI_BETA_CON + 2])
    if St.NCH.shape[1] == St.EQ.shape[0]:  # scheduled NextClose keeps a per-bar history
        out["nc_eq_row"] = _canonical(St.NCH[0, bar])
        out["nc_cash_row"] = _canonical(St.NCH[1, bar])
    if groups:
        for name, (_, row) in _CAP_FIELDS.items():
            out[name] = _canonical(St.CB[row, :groups])
    return out


@dataclass
class ParityReport:
    bars: int = 0
    mismatch: str | None = None
    status: int = L.ST_OK
    loop_error: str | None = None
    trades: int = 0
    warnings: int = 0
    loop_seconds: float = 0.0
    kernel_seconds: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.mismatch is None


def _first_difference(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> str | None:
    for name in a:
        x, y = a[name], b[name]
        if x.shape != y.shape:
            return f"{name}: shape {x.shape} vs {y.shape}"
        diff = np.flatnonzero(x.ravel() != y.ravel())
        if diff.size:
            k = int(diff[0])
            return f"{name}[{np.unravel_index(k, x.shape)}]: loop={x.ravel()[k]} kernel={y.ravel()[k]}"
    return None


def snapshot(St: L.State) -> dict[str, np.ndarray]:
    """In-memory snapshot of the kernel's carried state (a copy of its arrays)."""
    return {name: getattr(St, name).copy() for name in L.CARRIED + L.LOGS}


def restore_into(St: L.State, saved: dict[str, np.ndarray]) -> L.State:
    """Restore a snapshot; the trade and warning buffers may have grown since."""
    return St._replace(**{name: value.copy() for name, value in saved.items()})


def run_all(runner: Runner, St: L.State, t0: int, t1: int) -> L.State | None:
    """Run bars t0..t1; None when the kernel stops for a reason other than growth."""
    St, status = runner.run(St, t0, t1)
    return St if status == L.ST_OK else None


def rewind_check(P: prog.Program, St0: L.State, splits: list[tuple[int, int]]) -> str | None:
    """For each (K, M): run to K, snapshot, run on to M, restore, finish; compare
    the final state, trades and warnings with one uninterrupted kernel run."""
    runner = Runner(P)
    straight = run_all(runner, prog_copy(St0), P.START, P.D)
    if straight is None:
        return "uninterrupted run did not finish"
    want = project_kernel(straight, P.D - 1, P.G, P)
    for k, m in splits:
        St = run_all(runner, prog_copy(St0), P.START, k)
        if St is None:
            return f"split {k}->{m}: run to {k} did not finish"
        saved = snapshot(St)
        St = run_all(runner, St, k, m)
        if St is None:
            return f"split {k}->{m}: run on to {m} did not finish"
        St = restore_into(St, saved)
        St = run_all(runner, St, k, P.D)
        if St is None:
            return f"split {k}->{m}: run did not finish"
        diff = _first_difference(want, project_kernel(St, P.D - 1, P.G, P))
        if diff is not None:
            return f"split {k}->{m}: {diff}"
        n = int(straight.AI[L.AI_NTRADES])
        if int(St.AI[L.AI_NTRADES]) != n or not np.array_equal(
                _canonical(straight.TR[:n]), _canonical(St.TR[:n])):
            return f"split {k}->{m}: trades differ"
        if not _same_array(straight.EQ, St.EQ):
            return f"split {k}->{m}: equity differs"
        w = int(straight.AI[L.AI_NWARN])
        if int(St.AI[L.AI_NWARN]) != w or not np.array_equal(
                _canonical(straight.WN[:w]), _canonical(St.WN[:w])):
            return f"split {k}->{m}: warnings differ"
        e = int(straight.AI[L.AI_NLEDGER])
        if int(St.AI[L.AI_NLEDGER]) != e or not np.array_equal(
                _canonical(straight.LG[:e]), _canonical(St.LG[:e])):
            return f"split {k}->{m}: account ledger differs"
        a = int(straight.AI[L.AI_NMA])
        if int(St.AI[L.AI_NMA]) != a or not np.array_equal(
                _canonical(straight.MA[:a]), _canonical(St.MA[:a])):
            return f"split {k}->{m}: maintenance actions differ"
        for name, count in (("TD", L.AI_NTD), ("TA", L.AI_NTA), ("TF", L.AI_NTF), ("TE", L.AI_NTE),
                            ("TS", L.AI_NTS)):
            c = int(straight.AI[count])
            if int(St.AI[count]) != c or not np.array_equal(
                    _canonical(getattr(straight, name)[:c]), _canonical(getattr(St, name)[:c])):
                return f"split {k}->{m}: target log {name} differs"
    return None


def prog_copy(St: L.State) -> L.State:
    return L.State(**{name: getattr(St, name).copy() for name in L.State._fields})


def run_parity(build: Callable[[], tuple[list[Any], Any, dict[str, Any], float]],
               *, check_bars: bool = True, rewind_splits: int = 0) -> ParityReport:
    """Run the loop once with hooks, then replay the kernel bar by bar and compare."""
    strategies, frame, options, capital = build()
    captured: dict[str, Any] = {}
    projections: list[dict[str, np.ndarray]] = []
    real = run_module.run_simulation
    report = ParityReport()

    def setup_sink(values: dict[str, Any]) -> None:
        captured["loc"] = values
        try:
            P = prog.build_program(values)
        except prog.Unsupported as exc:
            captured["unsupported"] = str(exc)
            return
        captured["P"] = P
        captured["St0"] = prog.init_state(P, values)

    def digest_sink(bar: int, state: Any) -> None:
        if "P" not in captured or not check_bars:
            return
        frame_locals = sys._getframe(1).f_locals
        projections.append(project_loop(state, frame_locals, bar, captured["P"].G))

    def wrapper(portfolio, **kwargs):
        options_ = dict(kwargs.pop("options", None) or {})
        options_["_setup_locals_sink"] = setup_sink
        options_["_bar_digest_sink"] = digest_sink
        state = real(portfolio, options=options_, **kwargs)
        captured["state"] = state
        return state

    run_module.run_simulation = wrapper
    started = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # The parity check wraps the Python engine's loop; run_backtest defaults to the Rust core.
            run_module.run_backtest(strategies, frame, capital, {"core": "python", **options})
    except Exception as exc:  # noqa: BLE001 - the kernel must fail the same way
        report.loop_error = type(exc).__name__
    finally:
        run_module.run_simulation = real
    report.loop_seconds = time.perf_counter() - started
    if "unsupported" in captured:
        report.mismatch = f"unsupported: {captured['unsupported']}"
        return report
    P, St = captured["P"], captured["St0"]
    St_initial = prog_copy(St)
    runner = Runner(P)
    started = time.perf_counter()
    for t in range(P.START, P.D):
        St, status = runner.run(St, t, t + 1)
        if status != L.ST_OK:
            report.status = int(status)
            report.details["status_detail"] = int(St.AI[L.AI_STATUS_DETAIL])
            report.bars = t
            break
        report.bars = t + 1
        if check_bars and t - P.START < len(projections):
            got = project_kernel(St, t, P.G, P)
            diff = _first_difference(projections[t - P.START], got)
            if diff is not None:
                report.mismatch = f"bar {t}: {diff}"
                report.kernel_seconds = time.perf_counter() - started
                return report
    report.kernel_seconds = time.perf_counter() - started
    if report.loop_error is not None or report.status != L.ST_OK:
        expected = {"NonFiniteCloseViolation": L.ST_NONFINITE_CLOSE,
                    "AccountingIdentityViolation": L.ST_AUDIT,
                    "ValueError": L.ST_VALUE_ERROR,
                    "ExpressionError": L.ST_VALUE_ERROR, "OverflowError": L.ST_VALUE_ERROR,
                    }.get(report.loop_error or "", -1)
        if report.status != expected or (check_bars and report.bars - P.START != len(projections)):
            report.mismatch = (f"loop raised {report.loop_error}, kernel status {report.status} "
                               f"at bar {report.bars} (loop reached {len(projections)})")
        return report
    state = captured["state"]
    loc = captured["loc"]
    kernel_trades = prog.trades(P, St, loc)
    for si in range(P.S):
        if not _same_records(state.trades[si], kernel_trades[si]):
            report.mismatch = f"trades of strategy {si} differ" + _record_diff(state.trades[si], kernel_trades[si])
            return report
    report.trades = sum(len(t) for t in kernel_trades)
    if not _same_array(state.equity_curves, St.EQ) or not _same_array(
            state.strategy_net_equity_curves, St.NET):
        report.mismatch = "equity curves differ"
        return report
    kernel_warnings = prog.warnings(P, St, loc)
    # the loop's one-shot Python warnings are replayed from rows of the kernel's list
    kernel_python = [w["python_warning"] for w in kernel_warnings if "python_warning" in w]
    kernel_warnings = [w for w in kernel_warnings if "python_warning" not in w]
    # Q5/G1: the driver reports a held ending's repeats once, as it replays the kernel's list
    from photontest.engine.driver_runtime import after_ending_repeat
    seen: set = set()
    kernel_warnings = [w for w in (after_ending_repeat(w, loc["ending_warning_rows"], seen)
                                   for w in kernel_warnings) if w is not None]
    loop_python = [str(w.message) for w in caught if str(w.message) in _PYTHON_WARNINGS]
    if loop_python != kernel_python:
        report.mismatch = f"Python warnings differ ({loop_python} vs {kernel_python})"
        return report
    loop_warnings = list(state.runtime_warnings or [])
    if loop_warnings != kernel_warnings:
        report.mismatch = f"runtime warnings differ ({len(loop_warnings)} vs {len(kernel_warnings)})"
        return report
    if P.LEDGER:
        kernel_ledger = reconcile_account_events(tuple(prog.ledger_events(P, St, loc)))
        if (kernel_ledger.events != tuple(state.account_ledger_events or ())
                or kernel_ledger.evidence_hash != state.account_ledger_evidence_hash):
            report.mismatch = (f"account ledger differs ({len(state.account_ledger_events or ())} vs "
                               f"{len(kernel_ledger.events)} events)")
            return report
    if state.maintenance_decisions is not None and \
            list(state.maintenance_decisions) != prog.maintenance_decisions(P, St):
        report.mismatch = f"maintenance decisions differ ({len(state.maintenance_decisions)} decisions)"
        return report
    if P.TGT_ON:
        diff = target_difference(state.target_state, kernel_target_state(P, St, loc))
        if diff is not None:
            report.mismatch = diff
            return report
        report.details["target"] = {name: len(getattr(state.target_state, name))
                                    for name in ("decisions", "adjustments", "fills", "episodes")}
    report.warnings = len(kernel_warnings)
    if rewind_splits and P.D - P.START > 4:
        rng = np.random.default_rng(P.D * 7919 + P.N)
        splits = []
        for _ in range(rewind_splits):
            k = int(rng.integers(P.START + 1, P.D - 2))
            m = int(rng.integers(k + 1, P.D))
            splits.append((k, m))
        splits.append((P.D - 2, P.D - 1))
        failure = rewind_check(P, St_initial, splits)
        if failure is not None:
            report.mismatch = f"rewind: {failure}"
        report.details["rewind_splits"] = len(splits)
    return report


def _same_array(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.array_equal(_canonical(a), _canonical(b)))


def _same_value(a: Any, b: Any) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        a, b = float(a), float(b)
        return (a == b and np.copysign(1.0, a) == np.copysign(1.0, b)) or (a != a and b != b)
    return a == b


def _same_records(loop: list[dict], kernel: list[dict]) -> bool:
    if len(loop) != len(kernel):
        return False
    for x, y in zip(loop, kernel):
        if list(x) != list(y):
            return False
        if not all(_same_value(x[key], y[key]) for key in x):
            return False
    return True


def _record_diff(loop: list[dict], kernel: list[dict]) -> str:
    if len(loop) != len(kernel):
        return f": {len(loop)} vs {len(kernel)} records"
    for index, (x, y) in enumerate(zip(loop, kernel)):
        if list(x) != list(y):
            return f": record {index} keys {list(x)} vs {list(y)}"
        for key in x:
            if not _same_value(x[key], y[key]):
                return f": record {index} {key} {x[key]!r} vs {y[key]!r}"
    return ""
