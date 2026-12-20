"""Build the spike's program, state and scratch from ``run_simulation``'s setup.

``capture_setup`` runs ``run_simulation`` only up to its bar loop and returns
the setup locals (the resolved options, the compiled program and the initial
state). ``build_program`` checks that the portfolio is inside subset A and
lays the program out for the kernel; anything outside raises ``Unsupported``.
``init_state`` copies the loop's initial state into the kernel's arrays, and
``trades`` / ``warnings`` rebuild the loop's result records from the kernel's.
"""
from __future__ import annotations

import hashlib
from collections import namedtuple
from contextvars import ContextVar
from typing import Any

import numpy as np
from numba import typed, types

from photontest.engine import codes
from photontest.engine.codes import OP_RUNTIME_NET_EXP, OP_RUNTIME_ORDER_NET_EXP
from photontest.engine.core import layout as L
from photontest.engine.core.exprs import (
    MODE_ENTRY_SETUP, MODE_ENTRY_SKIP, MODE_EXIT_LEVEL, MODE_GROUP_RULE, MODE_SETUP_SKIP, MODE_HELD_ROLL, OP_EXTERN_SH,
    OP_ORDERSUM, OP_POSSUM, OP_SETUPSUM, OP_VAR, V_NETEXP, V_ORDERNETEXP, ExprTable, Unsupported,
    compile_expression,
)
from photontest.engine.core.numerics import step_digits
from photontest.engine.driver_accounting import MaintenanceDecision, MaintenanceReductionAction
from photontest.engine.driver_fill_math import exit_qty_closes_everything
from photontest.engine.driver_runtime import data_gap_warning, runtime_expression_text
from photontest.engine.types import ClockRows
from photontest.engine.types import ScheduledRows
from photontest.expr_ast import Expr
from photontest.numeric_validation import require_finite_number
from photontest.target_planning import _economic_leg

Program = namedtuple("Program", [
    "D", "START", "N", "S", "G", "GS", "O", "H", "L", "C", "VALID", "ORD", "UNIV",
    "PHO", "PHC", "PXO", "PXH", "PXL", "PXC", "PXC1", "XQC", "OK_OPEN", "OK_CLOSE", "OK_PERIOD", "COARSE", "COARSE_J",
    "DEFER", "LIFECYCLE", "SETTLE", "HAS_SETTLE", "CARRY_FROM", "ER", "ER_FACTOR", "ER_PART", "ER_SPREAD",
    "ER_HALT", "ER_LULD", "ER_CANSHORT", "ER_BORROW", "ER_SSR", "SIDE", "ACCOUNT_CHECK", "MAXPOS_T", "MPT", "MS_KIND", "MS_STATIC", "MS_OPS", "MS_VALS", "MS_CH", "MS_MIDS", "MS_CODE", "MS_CONST",
    "GE_N", "GE_GI", "GE_OWNER", "GE_MEM", "GE_CODE", "GE_CONST", "ESC_FLAG", "ESC_MAT", "ANY_ESC", "QTY_TYPE", "QTY", "HAS_QTY_ROWS", "QTY_ROWS",
    "QTY_B2R", "ORDER_PRICE", "ANY_ORDER_PRICE", "QP_FILL", "ENTRY_TIME", "HAS_PRICE_ORDER",
    "HAS_STOP_ROWS", "STOP_ROWS", "STOP_B2R", "HAS_LIMIT_ROWS", "LIMIT_ROWS", "LIMIT_B2R",
    "HAS_LX_ROWS", "LX_ROWS", "LX_B2R",
    "PR_KIND", "PR_SCODE", "PR_CODE", "PR_TAB", "PR_TAB_SINT", "PR_TAB_E", "PR_RTX", "PR_XCODE",
    "QR_DECLARED", "QR_STEP", "QR_HAS_ROWS", "QR_ROWS", "QR_B2R", "ANY_QTY_ROUND",
    "SIG", "GATED", "RTE", "RTE_CODE", "RTE_CONST", "RTS", "RTS_CODE", "RTS_CONST", "ANY_RT", "SCORE_ROWS", "SCORE_B2R", "EXIT_MAT_FLAG", "EXIT_MAT", "EXIT_FLAT_FLAG",
    "FLAT_OPS", "FLAT_VALS", "FLAT_CH", "FLAT_MIDS", "MATRIX_STACK", "ROW_MAPS",
    "NEED_OPEN_CTX", "XRULE_T", "XSTOP_T", "XLIMIT_T", "HAS_NC_SRC", "NC_SRC", "CLOSE_EXITS",
    "XSTOP_FLAG", "XSTOP", "XLIMIT_FLAG", "XLIMIT",
    "XSTOP_AST", "XSTOP_OPS", "XSTOP_VALS", "XSTOP_CH", "XSTOP_MIDS",
    "XLIMIT_AST", "XLIMIT_OPS", "XLIMIT_VALS", "XLIMIT_CH", "XLIMIT_MIDS", "NEED_IB_CTX",
    "XQ_FLAG", "XQ_FULL", "XQ_OPS", "XQ_VALS", "XQ_CH", "XQ_MIDS",
    "RT_SLIP", "RT_SLIP_FLAG", "RT_SLIP_OPS", "RT_SLIP_VALS", "RT_SLIP_CH", "RT_SLIP_MIDS",
    "SLIP_AST", "SLIP_PRICE", "SLIP_OPS", "SLIP_VALS", "SLIP_CH", "SLIP_MIDS",
    "COMM_AST", "COMM_OPS", "COMM_VALS", "COMM_CH", "COMM_MIDS",
    "COMM_SUM", "CSUM_OPS", "CSUM_VALS", "CSUM_CH", "CSUM_MIDS",
    "SLIP_MODEL", "SLIP_MODEL_BPS", "SLIP_MODEL_COEF", "VOL", "VOLG", "VOLGATE", "SYMCAP",
    "SS_FLAG", "SS_CODE",
    "SS_CONST", "X_BOOL", "X_VALS", "X_MAPS", "EXT_PTR", "EXT_MEM", "EXT_COMB", "EXT_GROUP",
    "GRP_MEM", "RT_LAG", "RT_INIT_S", "RT_INIT_A", "RT_INIT_G",
    "ES_KIND", "ES_OPS", "ES_VALS", "ES_CH", "ES_MIDS", "ES_CODE", "ES_CONST",
    "SSF_FLAG", "ANY_SSF", "SSF_OPS", "SSF_VALS", "SSF_CH", "SSF_MIDS", "SS_MODE", "BPY", "BPQ", "BPM", "BPW",
    "QTY_KIND", "QTY_OPS", "QTY_VALS", "QTY_CH", "QTY_MIDS", "QTY_CODE", "QTY_CONST", "QTY_FILL_BAR",
    "QF_FLAG", "QF_OPS", "QF_VALS", "QF_CH", "QF_MIDS",
    "XRULE_FB", "XRULE_FB_CODE", "XRULE_FB_CONST",
    "XSTOP_FB", "XSTOP_FB_CODE", "XSTOP_FB_CONST", "XLIMIT_FB", "XLIMIT_FB_CODE", "XLIMIT_FB_CONST",
    "SHIFTED", "ENTRY_SHIFTED", "FEE_COMMISSION", "FAST_COST", "COST_BPS", "SLIP_BPS", "FEE_BPS",
    "STOP_SLIP", "LIMIT_SLIP", "OPEN_SLIP", "CLOSE_SLIP", "ENTRY_RATE", "EXIT_RATE", "FIXED",
    "PV", "INIT", "INIT_CAPITAL", "INIT_COVERED", "SIDE2_INIT", "TRK", "HAS_TRK", "CORE_EXCL", "LEDGER", "SHARED", "COMBINED", "BASE_CASH", "CAP", "CAP_FACTOR", "CAP_FIXED", "LEV_MULT", "ALLOW_NEG_CASH", "FILL_PRE_FEE",
    "QRS", "QR_MODE", "LOT", "QMIN", "CAP_LONG", "CAP_SHORT", "MIN_NET", "MAX_NET",
    "CAP_GROSS", "WEIGHT", "MAX_INV", "MAX_LINV", "MAX_SINV", "MAX_NEW", "CAP_ON", "CAP_MEM",
    "CAP_VAL", "CAP_STRATS", "BND", "BND_VAL", "BND_NEW", "BND_SYM", "BND_CAT", "BND_KEYS", "BND_CASH", "SG_MEM", "SG_MSS", "BLOCK_REENTRY", "REQ_FLAT_PREV",
    "ALLOW_MULTI", "ALLOW_OPP", "LIQ_END", "LIQ_SYM_END", "REAL_EOD", "SRC_LAST", "EOD", "RELEASE_ON", "TURNS",
    "SELECTOR", "NONRT", "XDEP_IDS", "XDEP_CNT", "SS_MAT",
    "MIN_FREE_CASH", "MAX_NEW_STRAT",
    "F32", "ALLOW_WO", "SAME_BAR_EXIT", "AMB", "ALLOW_RULE_ENTRY_BAR",
    "AUDIT", "STRICT_HELD", "CHECK_HELD", "EXC", "ALLOC_PREV", "SS_PREV", "EXPR_PRIOR", "GATE_BH", "HAS_MASKS", "DEC_GATE", "HAS_DEC", "DEC", "BH_DEC", "BH_OPEN",
    "CLOCK_MANAGED", "HAS_EXEC_SRC", "EXEC_SRC", "NC_SCHED", "NC_FREEZE", "HAS_NO_SRC", "NO_SRC", "HAS_ENTRY_SRC",
    "ENTRY_SRC", "OWNER", "SCHED_PRICE", "EXPIRY", "STOP_TIF_DAY", "LIMIT_TIF_DAY", "IB_OVR",
    "DAY_SESSION", "HAS_PLAN", "PLAN_HTF", "HAS_TEST_PLAN", "TEST_HTF",
    "CAT_ON", "CATV", "CAT_MID", "CAT_CAP", "SG_MSC", "MSC", "CAT_IDS", "EG_N", "EG_MEM", "EG_CAP",
    "GUARD_L", "GUARD_S", "ANY_GUARD_L", "ANY_GUARD_S", "GCAP_L", "GCAP_S", "GBAD_L", "GBAD_S",
    "GRAW_L", "GRAW_S", "GUARD_WJ", "FILL_ROUND", "FR_ON", "LEV", "MAXLEV", "LAT", "MVP",
    "PYR", "PYR_ON", "PYR_MAX", "PYR_TRAIL", "ROLL", "ROLL_M", "ROLL_ABS", "ROLL_SCALE", "ATTR_ROLL",
    "FUND", "FUND_M", "ATTR_FUND", "FIN", "FIN_PPY", "FIN_LONG", "FIN_SHORT", "BAL", "BAL_YEARS",
    "BAL_CASH", "BAL_MARGIN", "BAL_BORROW", "BAL_PROCEEDS", "CHARGE", "DIV", "DIV_M", "DIV_IGNORE", "SPLIT", "SPLIT_M", "SPLIT_CUM", "DS_FLAG", "DS_MAT", "ANY_DS", "HAS_SCORES", "SC_FLAG", "SC_OPS", "SC_VALS", "SC_CH", "SC_MIDS", "XSNAP", "QSNAP", "RT_SAME_BAR", "REBAL", "REBAL_THR_MODE", "REBAL_BOUND",
    "REBAL_W", "REBAL_THR", "XVP", "SPILL", "CANCEL_REM", "CF", "CF_IN", "CF_FEE", "CF_K", "OF", "OF_IDS", "OF_VALUES", "OC_VALUES",
    "MX", "MX_FM", "MX_MF", "MX_MODE", "MX_MAX", "MX_LOG", "MX_SCHED", "BETA", "BETA_V", "BETA_B", "WOP", "EBA", "SGX", "STAGE", "RED", "RED_STEP",
    "TGT_ON", "TGT", "TGT_ET", "TGT_UNIT", "TGT_ALLOC", "TGT_SSCORE", "TGT_MPT", "TGT_NRANK", "TGT_SORD",
    "TGT_SRANK", "TGT_MDW", "TGT_MTV", "TGT_DRB", "TGT_CAPS", "TGT_LOT", "TGT_VOL", "TGT_FLAT", "TGT_FB",
    "TGT_NOSHORT", "HAS_ALLOC", "ALLOC_BASIS", "ALLOC_K", "ALLOC_OFF", "SOLE", "COARSE_COL", "LAST_DC",
    "SS_SETUPSUM", "POM_CLOSE", "AMO", "HAS_PCS", "PCS", "PRS_GE1", "PRS_LT1", "TGT_WEEKLY_CLOSE",
    "RT_STATS", "RT_NUMBER", "RT_CALENDAR", "RT_COMPOUNDED", "RT_DD_COMPOUNDED",
    "XQ_CODE", "XQ_CONST",
    "RT_INTRADAY", "SS_ORDER_ONLY", "SS_CAND", "TGT_SCOPE",
    "EVT_CODE", "EVT_CONST", "XVT_CODE", "XVT_CONST", "PV_BY_SYMBOL", "PV_FINITE",
    "FCASH", "FM_DEFAULT", "FM_AST", "FM_OPS", "FM_VALS", "FM_CH", "FM_MIDS", "FM_CODE", "FM_CONST",
    "ROLL_FORMULA", "ROLL_EVENT", "RC_AST", "RC_OPS", "RC_VALS", "RC_CH", "RC_MIDS", "RC_CODE", "RC_CONST", "RC_SNAP", "RT_COST",
    "RED_FLOOR", "XSTOP_KEEP_PREV", "XLIMIT_KEEP_PREV",
    "RTC_FLAGS", "RTC_PRICES", "PNL", "REFUSED", "PNL_DAY", "PNL_START",
    "PR_DEF_HI", "PR_DEF_LO", "ENTRY_DAY", "SESSION", "GAPS", "STALE", "OWN_DEC", "INTRADAY_DAILY",
    "COARSE_CLOCK", "RED_AST", "RED_OPS", "RED_VALS", "RED_CH", "RED_MIDS",
    "RAW_C", "MARK_CLOSE", "MALFORMED",
])

Scratch = namedtuple("Scratch", [
    "marks", "longs", "shorts", "row", "rel", "nxt", "act", "open_pos", "open_pend",
    "eqs", "pnls", "cand", "cand_len", "cursor", "cscore", "tmp", "sched", "sched_sh",
    "sched_prio", "order", "po", "pcat", "slots", "sched_cnt", "taken", "sgc", "cpx",
    "p_stop", "p_limit", "p_frozen", "p_has", "p_px", "p_kind", "p_cls",
    "q_src", "q_si", "q_j", "q_px", "q_kind", "q_cls", "q_prio", "q_idx", "q_score",
    "acnt", "al", "as_", "pcnt", "pval", "buf_l", "buf_s", "ss_outer", "ss_stack",
    "symq", "symq_p", "symbuf", "ss_item", "maxsetups", "p_drop", "vopen", "vclose", "carried",
    "dc_n", "dc_si", "dc_j", "dc_prio", "dc_sh", "dc_union", "p_key", "p_perm",
    "al_sig", "al_score", "al_skip", "al_univ", "al_act", "al_pend", "al_exit", "al_wap",
    "al_pcnt", "al_ms", "al_trk", "al_catv", "al_catc", "al_ecat", "al_gcat", "ss_snap", "tmp2", "xgs",
    "cnt", "dc_cnt", "dc_cash", "rt_sig", "rt_score", "xbuf", "cc", "egl", "egs", "lvrun",
    "pyr_eq", "pyr_lv", "ivals", "icomp", "xcons", "vcons", "mx", "ft_cell", "ft_key", "sord", "snap", "bw", "win",
    "maxpos", "oo_own", "pvn",
    "tvol", "tg_due", "tg_b", "tg_inb", "tg_px", "tg_ref", "tg_real", "tg_eqs", "tg_pnls", "tg_alloc", "tg_unit",
    "tg_ss", "tg_mpt", "tg_nr", "tg_raw", "tg_elig", "tg_setup", "tg_pos", "tg_wk", "tg_won", "tg_mq", "tg_mon",
    "tg_mord", "tg_mn", "tg_cf", "tg_ci", "tg_perm", "tg_ptmp", "tg_buf", "tg_gcnt", "tg_goff", "tg_gidx",
    "tg_gord", "tg_forced", "tg_adm", "tg_resid", "tg_met", "tg_planned", "tg_ea", "tg_ef", "tg_wseq", "tg_wkey",
    "tg_eon", "tg_eord", "tg_enet", "tg_ex", "tg_ecomm", "tg_ebasis", "tg_ereason", "tg_ehead", "tg_etail",
    "tg_ecnt", "tg_pq", "tg_xon", "tg_xord", "tg_xq", "tg_xc", "tg_vl", "tg_vs", "tg_tfr", "tg_cb", "tg_caps",
    "tg_held", "pyr_xn", "setup_mat", "tc_dead", "tc_sh", "tc_cand", "tc_on", "tc_dropped", "tc_bounded",
    "al_detail", "ref_cap", "ref_owner", "occ", "occ_n", "sp_pos", "sp_c", "sp_k", "sp_pl", "sp_ps",
    "ib_lv", "ib_at", "vexp", "a3", "qnf", "sched_reduced", "tc_reserved", "tg_snap_sh", "tg_snap_cash", "tg_snap_sc",
])

_MX_MODES = {"warn_only": 0, "propose_conservative": 1, "schedule_conservative": 2}

_FLAT_OPS_OK = {
    codes.OP_CONST, codes.OP_LOOKUP, codes.OP_LOOKUP_OFFSET,
    codes.OP_ADD, codes.OP_SUB, codes.OP_MUL, codes.OP_DIV, codes.OP_MOD, codes.OP_RT_MOD, codes.OP_POW,
    codes.OP_FLOORDIV, codes.OP_GT, codes.OP_LT, codes.OP_GE, codes.OP_LE, codes.OP_EQ,
    codes.OP_NE, codes.OP_AND, codes.OP_OR, codes.OP_NOT, codes.OP_NEG, codes.OP_IF_ELSE,
    codes.OP_RUNTIME_BARS_HELD, codes.OP_RUNTIME_FILL_PRICE, codes.OP_RUNTIME_NET_EXP,
    codes.OP_RUNTIME_LONG_EXP, codes.OP_RUNTIME_SHORT_EXP, codes.OP_RUNTIME_GROSS_EXP,
    codes.OP_RUNTIME_POS_COUNT, codes.OP_RUNTIME_PENDING_COUNT, codes.OP_RUNTIME_EQUITY,
    codes.OP_RUNTIME_CASH, codes.OP_RUNTIME_CORE_PNL, codes.OP_RUNTIME_IS_EXIT,
    codes.OP_RUNTIME_T_PROFIT, codes.OP_RUNTIME_T_BARS_HELD, codes.OP_RUNTIME_EXIT_NUM,
    codes.OP_RUNTIME_FILL_QTY, codes.OP_RUNTIME_HIGH_SINCE_ENTRY,
    codes.OP_RUNTIME_LOW_SINCE_ENTRY, codes.OP_RUNTIME_CLOSE_HIGH_SINCE_ENTRY,
    codes.OP_RUNTIME_CLOSE_LOW_SINCE_ENTRY, codes.OP_RUNTIME_POSITION_SHARES,
}
# Cost formulas also read the fill's shares, value and side (and, for commission, the
# lifetime Sum); the loop passes 0.0 for everything else.
_COST_OPS_OK = _FLAT_OPS_OK | {
    codes.OP_RUNTIME_FILL_SHARES, codes.OP_RUNTIME_FILL_VALUE, codes.OP_RUNTIME_POSITION_SIDE,
    codes.OP_RUNTIME_STOP_LIMIT_FILL,
}
_COMMISSION_OPS_OK = _COST_OPS_OK | {codes.OP_RUNTIME_COMMISSION_LIFETIME_SUM}
_TARGET_OPS_OK = _FLAT_OPS_OK | {codes.OP_RUNTIME_POSITION_SIDE}
# A FlatExpr EntrySkip reads the position side as 0.0 (the loop passes none). OrderNetExp is refused there at compile.
_ENTRY_SKIP_OPS_OK = _FLAT_OPS_OK | {codes.OP_RUNTIME_POSITION_SIDE}
# A FlatExpr SetupSkip also reads the strategy's previous-period statistics, its bars per
# period and OrderNetExp.
_SETUP_SKIP_OPS_OK = _FLAT_OPS_OK | {
    codes.OP_RUNTIME_STRATEGY_ENTRIES, codes.OP_RUNTIME_STRATEGY_EXITS, codes.OP_RUNTIME_STRATEGY_WINS,
    codes.OP_RUNTIME_STRATEGY_LOSSES, codes.OP_RUNTIME_STRATEGY_WIN_PCT, codes.OP_RUNTIME_STRATEGY_LOSS_PCT,
    codes.OP_RUNTIME_STRATEGY_WIN_PCT_ALLOC, codes.OP_RUNTIME_STRATEGY_LOSS_PCT_ALLOC,
    codes.OP_RUNTIME_STRATEGY_BARS_PER_YEAR, codes.OP_RUNTIME_STRATEGY_BARS_PER_QUARTER,
    codes.OP_RUNTIME_STRATEGY_BARS_PER_MONTH, codes.OP_RUNTIME_STRATEGY_BARS_PER_WEEK,
    codes.OP_RUNTIME_ORDER_NET_EXP,
}
# Exit rules and runtime exit levels also read the strategy runtime snapshot (the loop's
# _strategy_runtime_snapshot at the formula bar).
_SNAPSHOT_OPS = {
    codes.OP_RUNTIME_STRATEGY_EQUITY, codes.OP_RUNTIME_STRATEGY_DRAWDOWN, codes.OP_RUNTIME_STRATEGY_M2M,
    codes.OP_RUNTIME_STRATEGY_MAE, codes.OP_RUNTIME_STRATEGY_MFE, codes.OP_RUNTIME_STRATEGY_DRAWDOWN_DLR,
    codes.OP_RUNTIME_STRATEGY_DRAWDOWN_BARS,
    # f7a: OwnEquity is the snapshot's equity net of commission from the strategy's start;
    # AccountEquity is the account at the formula bar (a snapshot flag's bit 2)
    codes.OP_RUNTIME_OWN_EQUITY, codes.OP_RUNTIME_ACCOUNT_EQUITY,
}
# Exit contexts also read the position's unrealized PnL / return at the formula bar's close, the
# trade's MAE / MFE (track_excursions) and the strategy's current-period statistics and bars
# per period (the loop's is_exit=1 route: current_period_* and current alloc percentages).
_EXIT_SCALAR_OPS = {
    codes.OP_RUNTIME_MAE, codes.OP_RUNTIME_MFE,
    codes.OP_RUNTIME_UNREALIZED_PNL, codes.OP_RUNTIME_UNREALIZED_PCT,
    codes.OP_RUNTIME_STRATEGY_BARS_PER_YEAR, codes.OP_RUNTIME_STRATEGY_BARS_PER_QUARTER,
    codes.OP_RUNTIME_STRATEGY_BARS_PER_MONTH, codes.OP_RUNTIME_STRATEGY_BARS_PER_WEEK,
    codes.OP_RUNTIME_STRATEGY_ENTRIES, codes.OP_RUNTIME_STRATEGY_EXITS, codes.OP_RUNTIME_STRATEGY_WINS,
    codes.OP_RUNTIME_STRATEGY_LOSSES, codes.OP_RUNTIME_STRATEGY_WIN_PCT, codes.OP_RUNTIME_STRATEGY_LOSS_PCT,
    codes.OP_RUNTIME_STRATEGY_WIN_PCT_ALLOC, codes.OP_RUNTIME_STRATEGY_LOSS_PCT_ALLOC,
}
_EXIT_OPS_OK = _FLAT_OPS_OK | _SNAPSHOT_OPS | _EXIT_SCALAR_OPS
# ExitQty reads the same scalars; its StrategyEquity is the live one, not the snapshot (not modelled)
_EXIT_QTY_OPS_OK = _FLAT_OPS_OK | _EXIT_SCALAR_OPS
# Quantity and QtyFinal read the previous-period statistics and bars per period (prev_period_*)
_SIZING_OPS_OK = _FLAT_OPS_OK | (_EXIT_SCALAR_OPS - {
    codes.OP_RUNTIME_MAE, codes.OP_RUNTIME_MFE, codes.OP_RUNTIME_UNREALIZED_PNL,
    codes.OP_RUNTIME_UNREALIZED_PCT})
# Quantity and QtyFinal formulas also read the strategy snapshot at their formula bar, the
# entry side and the cell's current position size (FF-6).
_QTY_OPS_OK = _SIZING_OPS_OK | _SNAPSHOT_OPS | {codes.OP_RUNTIME_FILL_SHARES, codes.OP_RUNTIME_POSITION_SIDE}
# A StrategyScore formula reads StrategyEquity / StrategyDrawdown of the previous close.
_SCORE_OPS_OK = _FLAT_OPS_OK | {codes.OP_RUNTIME_STRATEGY_EQUITY, codes.OP_RUNTIME_STRATEGY_DRAWDOWN,
                                codes.OP_RUNTIME_OWN_EQUITY, codes.OP_RUNTIME_ACCOUNT_EQUITY}


def _snap_flag(ops) -> int:
    """A formula's snapshot flag: 1 when it reads the strategy snapshot, plus 2 when it reads
    AccountEquity (f7a)."""
    ops = {int(op) for op in ops}
    return (1 if ops & _SNAPSHOT_OPS else 0) | (2 if codes.OP_RUNTIME_ACCOUNT_EQUITY in ops else 0)
_CONTEXT_OPS = {
    codes.OP_RUNTIME_NET_EXP, codes.OP_RUNTIME_LONG_EXP, codes.OP_RUNTIME_SHORT_EXP,
    codes.OP_RUNTIME_GROSS_EXP, codes.OP_RUNTIME_EQUITY,
}


class _SetupCaptured(Exception):
    pass


def capture_setup(portfolio: Any, options: dict[str, Any], selector_mode: str) -> dict[str, Any]:
    """Run run_simulation's setup only and return its locals just before the bar loop."""
    from photontest.engine.driver import run_simulation

    captured: dict[str, Any] = {}

    def sink(values: dict[str, Any]) -> None:
        captured.update(values)
        raise _SetupCaptured

    opts = dict(options or {})
    opts["_setup_locals_sink"] = sink
    try:
        run_simulation(portfolio, selector_mode=selector_mode, options=opts)
    except _SetupCaptured:
        pass
    return captured


# Set only inside census(), per thread and task: a concurrent build must still refuse.
_CENSUS: ContextVar[list[str] | None] = ContextVar("core_census", default=None)
BUILD_ERRORS = (ValueError, TypeError, IndexError, KeyError, AttributeError)


def _require(condition: bool, reason: str) -> None:
    if not condition:
        found = _CENSUS.get()
        if found is not None:
            found.append(reason)
            return
        raise Unsupported(reason)


def census(loc: dict[str, Any]) -> list[str]:
    """Every core requirement the program misses (the build may still stop after one)."""
    found: list[str] = []
    token = _CENSUS.set(found)
    try:
        build_program(loc)
    except BUILD_ERRORS as exc:
        found.append(f"(build stopped: {type(exc).__name__}: {exc})")
    finally:
        _CENSUS.reset(token)
    return found


def _rows(matrix: Any, d: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(matrix, ScheduledRows):
        return (np.ascontiguousarray(matrix.rows, dtype=np.float64),
                np.asarray(matrix.bar_to_row, dtype=np.int64))
    arr = np.ascontiguousarray(np.asarray(matrix), dtype=np.float64)
    _require(arr.shape == (d, n), "row matrix shape")
    return arr, np.arange(d, dtype=np.int64)


def _ro(value: Any) -> Any:
    """Read-only view: one numba type whatever the source array's flags."""
    if isinstance(value, np.ndarray):
        view = np.ascontiguousarray(value).view()
        view.setflags(write=False)
        return view
    return value


def _row_list(values: list[np.ndarray]) -> typed.List:
    out = typed.List()
    for value in values:
        out.append(_ro(value))
    return out


def _clock_row(values: Any, d: int) -> np.ndarray:
    arr = np.asarray(values)
    _require(arr.ndim == 1 and arr.shape[0] == d, "per-plan clock row")
    return arr.astype(np.int64)


class _ClockMaps:
    """Per-strategy (D, N) clock maps read as ``P.MAP[si][t, j]``: a 1-D source is a
    zero-copy broadcast view, a per-symbol source one shared read-only copy."""

    def __init__(self, d: int, n: int) -> None:
        self.d, self.n = d, n
        self._copies: dict[tuple[int, str], np.ndarray] = {}

    def lists(self, count: int, dtype: Any) -> typed.List:
        item = types.Array(types.int64 if dtype == np.int64 else types.bool_, 2, "A", readonly=True)
        out = typed.List.empty_list(item)
        fill = np.broadcast_to(np.int64(-1) if dtype == np.int64 else np.True_, (self.d, self.n))
        for _ in range(count):
            out.append(fill)
        return out

    def view(self, values: Any, dtype: Any) -> np.ndarray:
        arr = np.asarray(values)
        if arr.ndim == 1:
            _require(arr.shape == (self.d,), "clock map shape")
            return np.broadcast_to(arr.astype(dtype)[:, None], (self.d, self.n))
        _require(arr.shape == (self.d, self.n), "per-symbol clock map shape")
        key = (id(values), np.dtype(dtype).str)
        if key not in self._copies:
            copy = np.ascontiguousarray(arr, dtype=dtype)
            copy.setflags(write=False)
            self._copies[key] = copy
        return self._copies[key]


def _gated_signal_rows(st: Any, d: int, n: int, start: int, shifted: bool) -> np.ndarray:
    """The signal rows the loop's runtime pass writes for an entry setup compiled
    to a static gate: bar t reads the gate at its formula bar (t - 1 when the
    entry context is shifted, else t), or at the strategy's entry source row, per
    symbol when the map is per symbol; a negative row gives no signal."""
    gate = st.entry_setup_static_gate
    if isinstance(gate, ClockRows):  # values at each bar's row, as ClockRows indexing reads them
        gate = np.asarray(gate.values)[np.asarray(gate.bar_to_row, dtype=np.int64)]
    _require(isinstance(gate, np.ndarray) and gate.shape == (d, n), "entry gate rows")
    gate = np.asarray(gate, dtype=np.bool_)
    rows = np.zeros((d, n), np.bool_)
    lag = 1 if shifted else 0
    first = max(start, lag)
    source = getattr(st, "entry_source_rows", None)
    if source is None:
        source = getattr(st, "execution_source_rows", None)
    if source is None:
        rows[first:] = gate[first - lag: d - lag]
        return rows
    source = np.asarray(source, dtype=np.int64)
    for t in range(first, d):
        at = source[t]
        if at.ndim == 0:
            if int(at) >= 0:
                rows[t] = gate[int(at)]
        else:
            valid = np.flatnonzero(at >= 0)
            rows[t, valid] = gate[at[valid], valid]
    return rows


def _signal_bits(bits: np.ndarray, gate_rows: dict[int, np.ndarray], start: int) -> np.ndarray:
    """The packed signals as the kernel reads them: gated strategies' rows from
    ``start`` are the ones the loop writes into its own copy during the run
    (results count the portfolio's unmodified panel, so nothing is written back)."""
    if not gate_rows:
        return np.asarray(bits)
    out = np.array(bits, copy=True)
    for si, rows in gate_rows.items():
        out[si, start:] = np.packbits(rows[start:], axis=-1, bitorder="big")
    return out


def _daily_gated(bits: np.ndarray, strategies: Any, rte: np.ndarray) -> np.ndarray:
    """DailySetup gates every entry signal, so it is folded into the compiled bits once
    (runtime setups evaluate first and apply it in the kernel's setup pass)."""
    if not any(getattr(st, "daily_setup_matrix", None) is not None for st in strategies):
        return bits
    out = np.array(bits, copy=True)
    for si, st in enumerate(strategies):
        gate = getattr(st, "daily_setup_matrix", None)
        if gate is not None and not rte[si]:
            packed = np.packbits(np.asarray(gate, dtype=np.bool_), axis=-1, bitorder="big")
            out[si] &= packed[:, : out.shape[2]]
    return out


class _StepTable:
    """Distinct positive PriceRound steps with their decimal digits (numerics.step_digits)."""

    def __init__(self) -> None:
        self.steps: list[float] = [1.0]  # index 0 keeps the arrays non-empty; never referenced
        self.sint: list[int] = [1]
        self.e: list[int] = [0]
        self._index: dict[float, int] = {}

    def code(self, value: float) -> int:
        value = float(value)
        if not np.isfinite(value) or value <= 0.0:
            return -1
        code = self._index.get(value)
        if code is None:
            s_int, e = step_digits(value)
            _require(s_int < 2 ** 62, "price_round step digits")
            code = self._index[value] = len(self.steps)
            self.steps.append(value)
            self.sint.append(int(s_int))
            self.e.append(int(e))
        return code


def _max_positions_by_bar(loc: dict[str, Any], d: int, s: int) -> np.ndarray:
    """Broadcast the authored strategy caps over the execution rows."""
    return np.broadcast_to(np.asarray(loc["max_positions"], dtype=np.int64), (d, s)).copy()


_AMBIGUITY = {"default": 0, "stop": 1, "target": 2, "neither": 3}


def _order_expiry_bars(loc: dict[str, Any]) -> int:
    """The working-order age (bars, before latency) at which the loop's P25 expiry drops an
    order: entry_order_days, or the entry_order_calendar_days bars (cal_bars), whichever
    comes first; 0 means no expiry."""
    days = int(loc["entry_order_days"])
    cal = loc.get("cal_bars")
    if cal is None:
        return days
    _require(int(cal) >= 1, "cal_bars < 1")
    return min(days, int(cal)) if days > 0 else int(cal)


def build_program(loc: dict[str, Any]) -> Program:
    """Lay out the subset-A program from run_simulation's setup locals."""
    portfolio = loc["portfolio"]
    opts = loc["opts"]
    # Native check pending: stored values publish after end-of-period accounting.
    # The existing Unsupported route runs the whole script in the Python loop;
    # no partial core execution may precede StratData history maintenance.
    _require(not opts.get("strat_data"), "StratData end-of-period history requires the loop path")
    # MinOrder: specs runs in the loop (driver._below_exchange_minimum); the kernel has no copy of the rule.
    _require(not opts.get("min_order"), "MinOrder: specs requires the loop path")
    strategies = portfolio.strategies
    s, d, n = int(loc["s"]), int(loc["d"]), int(loc["n"])
    owner_ids = [si for si, st in enumerate(strategies)
                 if st.owner_fees_in_out is not None or st.owner_cash_in_out is not None]

    def _owner_row(values):
        return np.zeros(d, np.float64) if values is None else np.asarray(values, np.float64)
    selector = L.SELECTOR_CODES.get(str(loc["selector_mode"]))
    _require(selector is not None, "selector_mode")
    realtest = selector == L.SEL_REALTEST
    for name, want in (
        ("has_impact_model", False),
        ("allocator_trace_configured", False),
    ):
        value = loc.get(name, want)
        same = value is None if want is None else (not isinstance(value, np.ndarray) and value == want)
        _require(bool(same), f"{name}={'<array>' if isinstance(value, np.ndarray) else repr(value)}")
    _require(str(loc["runtime_ambiguity_mode"]) in _AMBIGUITY, "ambiguity_mode")
    # beta_calculation: the Python selectors never read the betas (run_simulation refuses them); the
    # allocator's Reduce shrink-to-fit against the beta capacity is not modelled
    beta = loc.get("beta_calculation")
    _require(beta is None or realtest, "beta_calculation with a Python selector")
    _require(beta is None or loc["reduce_flags"] is None or not np.any(loc["reduce_flags"]),
             "beta_calculation with Reduce")
    # the target planner's beta projection stays out of the core even once target mode is in
    _require(beta is None or loc["state"].target_state is None, "beta_calculation with target mode")
    _require(loc["exit_order_expr_timing"] in ("prior_bar", "current_bar"), "exit timing")
    # phase-level timing runs on the core (no per-bar checkpoints); per-bar sub-phase timing
    # and path counters are loop diagnostics
    _require(loc["_phase_timing_aggregate_sink"] is None and loc["_runtime_path_counters"] is None,
             "diagnostic sinks")
    state = loc["state"]

    o, h, l, c = (np.asarray(loc[name]) for name in ("o", "h", "l", "c"))
    _require(len({o.dtype, h.dtype, l.dtype, c.dtype}) == 1 and o.dtype.kind == "f", "OHLC dtypes")
    # Widen once (exact for float32) so the kernel compiles one specialization;
    # F32 keeps the source dtype for the float32 trigger-equivalence proofs.
    o, h, l, c = (np.ascontiguousarray(x, dtype=np.float64) for x in (o, h, l, c))
    malformed = loc["malformed_bars"]

    side = np.asarray(loc["sides"], dtype=np.int64)
    # Account model: the loop checks each entry fill; with every symbol allowed and shorts
    # supported, only non-finite shares can fail it, and the kernel stops on those.
    account = loc.get("account_capabilities")
    if account is not None:
        _require(portfolio.symbols is not None
                 and all(str(sym).strip() in account.allowed_symbols for sym in portfolio.symbols)
                 and (account.model.supports_shorting
                      or not (side[~np.asarray(loc["tracker_mask"], np.bool_)] < 0).any()),
                 "account model")
    qty_type = np.zeros(s, np.int64)
    qty = np.zeros(s)
    has_qty_rows = np.zeros(s, np.bool_)
    qty_rows, qty_b2r = [], np.full((s, d), -1, np.int64)
    order_price = np.zeros(s, np.bool_)
    fill_price_qty = np.zeros(s, np.bool_)
    entry_time = np.zeros(s, np.int64)
    has_price_order = np.zeros(s, np.bool_)
    has_stop, has_limit, has_lx = np.zeros(s, np.bool_), np.zeros(s, np.bool_), np.zeros(s, np.bool_)
    stop_rows, limit_rows, lx_rows = [], [], []
    stop_b2r, limit_b2r = np.full((s, d), -1, np.int64), np.full((s, d), -1, np.int64)
    lx_b2r = np.full((s, d), -1, np.int64)
    pr_kind, pr_scode, pr_code = np.zeros(s, np.int64), np.full(s, -1, np.int64), []
    steps = _StepTable()
    step_codes: dict[int, np.ndarray] = {}
    qr_declared, qr_step = np.zeros(s, np.bool_), np.zeros(s)
    rt_round = {}  # filled after the strategy loop
    qr_has_rows, qr_rows, qr_b2r = np.zeros(s, np.bool_), [], np.full((s, d), -1, np.int64)
    exit_mat_flag, exit_mats = np.zeros(s, np.bool_), []
    flat_flag = np.zeros(s, np.bool_)
    flat_ops, flat_vals, flat_ch, flat_mids = [], [], [], []
    need_ctx = False
    # ExitTime (rule) and ExitStopTime/ExitLimitTime codes; which phase evaluates each
    xrule_t, xstop_t, xlimit_t = (np.zeros(s, np.int64) for _ in range(3))
    xstop_flag, xstops = np.zeros(s, np.bool_), []
    xlimit_flag, xlimits = np.zeros(s, np.bool_), []
    level_flat = {attr: (np.zeros(s, np.bool_), [], [], [], []) for attr in ("exit_stop", "exit_limit")}
    need_ib_ctx = False
    ss_flag, ss_code, ss_const = np.zeros(s, np.bool_), [], []
    has_route_slip = any(st.route_slip_asts for st in strategies)
    route_flat = (np.zeros(s * 4 if has_route_slip else 0, np.bool_), [], [], [], [])
    if not has_route_slip:
        _append_flat((np.zeros(1, np.bool_), *route_flat[1:]), 0, None, _COST_OPS_OK, "unused route slip")
    cost_flat = {key: (np.zeros(s, np.bool_), [], [], [], []) for key in ("slip", "comm", "csum")}
    slip_price = np.zeros(s, np.bool_)
    volgate = np.zeros(s, np.int64)
    gated = np.zeros(s, np.bool_)
    rte, rts = np.zeros(s, np.bool_), np.zeros(s, np.bool_)
    rte_code, rte_const, rts_code, rts_const = [], [], [], []
    gate_rows: dict[int, np.ndarray] = {}
    table = ExprTable(loc["mats"], d, n, loc["strategy_index_by_name"],
                      loc["stats_group_index_by_name"], np.asarray(loc["stats_group_members"]), s)
    table.use_available_bars = bool(opts.get("rt_library_use_available_bars", opts.get("use_available_bars", False)))
    table.stat_lag = bool(loc["rt_stat_lag_on"])
    evt_code, evt_const, xvt_code, xvt_const = [], [], [], []
    for st in strategies:
        for ast, code_rows, const_rows, mode in (
            (st.entry_trade_value_ast, evt_code, evt_const, 5),
            (st.exit_trade_value_ast, xvt_code, xvt_const, 6),
        ):
            if ast is None:
                code_rows.append(np.empty(0, np.int64))
                const_rows.append(np.empty(0))
            else:
                code, consts, _ = _compile(ast, table, mode, f"{st.name}: trade value", trades=True)
                code_rows.append(code)
                const_rows.append(consts)
    es_kind = np.zeros(s, np.int64)
    ms_kind, ms_static = np.zeros(s, np.int64), np.zeros(s, np.int64)
    ms_flat = (np.zeros(s, np.bool_), [], [], [], [])
    ms_code, ms_const = [], []
    esc_flag, esc_mats = np.zeros(s, np.bool_), []
    es_flat = (np.zeros(s, np.bool_), [], [], [], [])
    es_code, es_const = [], []
    ssf_flat = (np.zeros(s, np.bool_), [], [], [], [])
    ss_setupsum = False  # a SetupSkip reads SetupSum (RealTest's allocation keeps W.setup_mat)
    qty_kind = np.zeros(s, np.int64)
    qty_flat = (np.zeros(s, np.bool_), [], [], [], [])
    qty_code, qty_const = [], []
    qf_flat = (np.zeros(s, np.bool_), [], [], [], [])
    sc_flat = (np.zeros(s, np.bool_), [], [], [], [])
    xsnap = np.zeros((s, 3), np.int8)  # [rule, stop, limit] snapshot flags (_snap_flag)
    qsnap = np.zeros((s, 3), np.int8)  # [Quantity, QtyFinal, StrategyScore] snapshot flags
    fb_levels = {attr: (np.zeros(s, np.bool_), [], []) for attr in ("exit_stop", "exit_limit")}
    xrule_fb, xrule_fb_code, xrule_fb_const = np.zeros(s, np.bool_), [], []
    xq_flag = np.zeros((s, 3), np.int8)  # absent, FlatExpr, source AST
    xq_code, xq_const = [], []
    xq_full = np.ones(s, np.bool_)  # the rule's ExitQty always closes everything
    xq_flat = (np.zeros(3 * s, np.bool_), [], [], [], [])
    empty_f = np.zeros((0, 0), np.float64)
    empty_b = np.zeros((0, 0), np.bool_)
    for si, st in enumerate(strategies):
        name = st.name
        xrule_t[si] = L.ENTRY_TIME_CODES[loc["exit_rule_times"][si]]
        xstop_t[si] = L.ENTRY_TIME_CODES[loc["exit_stop_times"][si]]
        xlimit_t[si] = L.ENTRY_TIME_CODES[loc["exit_limit_times"][si]]
        qt = str(st.qty_type or "shares").strip().lower()
        if str(getattr(st, "position_mode", "orders")) == "target":
            qt = "shares"  # the target lowering owns the unit (_targets)
        _require(qt in L.QTY_TYPE_CODES, f"{name}: qty_type")
        qty_type[si] = L.QTY_TYPE_CODES.get(qt, L.QT_SHARES)  # a census records the refusal and goes on
        qty[si] = float(st.quantity)
        # a runtime quantity: the FlatExpr, else the AST family (a matrix wins over both)
        qty_flat_ast = st.quantity_ast if st.quantity_matrix is None else None
        qty_fallback = (st.quantity_fallback_ast if st.quantity_matrix is None and qty_flat_ast is None
                        else None)
        # a target formula also reads the target slot's own side
        _append_flat(qty_flat, si, qty_flat_ast,
                     _TARGET_OPS_OK if getattr(st, "position_mode", "orders") == "target" else _QTY_OPS_OK,
                     f"{name}: quantity")
        if qty_flat_ast is not None:
            qsnap[si, 0] = _snap_flag(qty_flat_ast.node_ops)
        if qty_fallback is not None:
            code, consts, _ = _compile(qty_fallback, table, MODE_ENTRY_SKIP, f"{name}: quantity")
            # RES-5: OrderSum counts the working orders other than the one sized; a target
            # quantity's reads none in the loop (the kernel's target pass does not set the source)
            _require(getattr(st, "position_mode", "orders") != "target"
                     or not np.isin(code[0::2], (OP_ORDERSUM,)).any(), f"{name}: target quantity OrderSum")
            qty_kind[si] = 2
        else:
            code, consts = np.zeros(2, np.int64), np.zeros(1, np.float64)
            qty_kind[si] = 1 if qty_flat_ast is not None else 0
        qty_code.append(code)
        qty_const.append(consts)
        if st.quantity_matrix is not None:
            rows, b2r = _rows(st.quantity_matrix, d, n)
            has_qty_rows[si] = True
            qty_rows.append(rows)
            qty_b2r[si] = b2r
        else:
            qty_rows.append(empty_f)
        _require(st.qty_price in (None, "order_price", "fill_price"), f"{name}: qty_price")
        order_price[si] = st.qty_price == "order_price"
        fill_price_qty[si] = st.qty_price == "fill_price"
        # without combined equity the loop values open OrderPrice positions at strategy equity
        _require(not order_price[si] or bool(loc["use_combined_equity"]), "OrderPrice with strategy equity")
        et = loc["entry_times"][si]
        _require(et in (None, "next_open", "intraday", "this_close", "next_close"), f"{name}: entry_time {et!r}")
        entry_time[si] = L.ENTRY_TIME_CODES[et]
        has_price_order[si] = bool(st.has_entry_price_order)
        for attr, flags, store, b2rs in (
            ("entry_stop", has_stop, stop_rows, stop_b2r),
            ("entry_limit", has_limit, limit_rows, limit_b2r),
            ("limit_extra", has_lx, lx_rows, lx_b2r),  # the extra move an intraday limit needs
        ):
            matrix = getattr(st, attr)
            if matrix is None:
                store.append(empty_f)
                continue
            rows, b2r = _rows(matrix, d, n)
            flags[si] = True
            store.append(rows)
            b2rs[si] = b2r
        # PriceRound: the scalar, else the matrix cell of the bar being processed; a
        # non-finite or zero step means declared without rounding.
        if st.price_round is not None:
            step = float(st.price_round)
            _require(step >= 0.0, f"{name}: negative price_round")
            pr_kind[si] = 1
            pr_scode[si] = steps.code(step)
            pr_code.append(np.zeros((0, 0), np.int32))
        elif st.price_round_matrix is not None:
            matrix = st.price_round_matrix
            _require(isinstance(matrix, np.ndarray) and matrix.shape == (d, n),
                     f"{name}: price_round matrix shape")
            codes = step_codes.get(id(matrix))
            if codes is None:
                values = np.asarray(matrix, dtype=np.float64)
                _require(not np.any(np.isfinite(values) & (values < 0.0)), f"{name}: negative price_round")
                unique, inverse = np.unique(values, return_inverse=True)
                lut = np.array([steps.code(v) for v in unique], dtype=np.int32)
                codes = step_codes[id(matrix)] = np.ascontiguousarray(lut[inverse].reshape(d, n))
            pr_kind[si] = 2
            pr_code.append(codes)
        else:
            pr_code.append(np.zeros((0, 0), np.int32))
        # QtyRound: the scalar wins; a matrix is aligned like the quantity rows.
        if st.qty_round is not None:
            qr_declared[si] = True
            qr_step[si] = float(st.qty_round) if np.isfinite(float(st.qty_round)) else 0.0
            _require(qr_step[si] >= 0.0, f"{name}: negative qty_round")
            qr_rows.append(empty_f)
        elif st.qty_round_matrix is not None:
            rows, b2r = _rows(st.qty_round_matrix, d, n)
            _require(not np.any(np.isfinite(rows) & (rows < 0.0)), f"{name}: negative qty_round")
            qr_declared[si] = True
            qr_has_rows[si] = True
            qr_rows.append(rows)
            qr_b2r[si] = b2r
        else:
            qr_rows.append(empty_f)
        _require(not getattr(st, "book_read_fields", None),
                 f"{name}: {sorted(st.book_read_fields)} read the book at the formula bar's close (loop path)")
        # runtime entry setups and setup scores: evaluated per bar before the allocation
        for ast, flags, codes_, consts_, label in (
                (st.entry_setup_fallback_ast, rte, rte_code, rte_const, "entry setup"),
                (st.setup_score_fallback_ast, rts, rts_code, rts_const, "setup score")):
            if ast is not None:
                # a target's runtime SetupScore is evaluated again by the target pass (the loop's
                # _target_setup_score: the quantity's context, SetupSum, the closed-trade context)
                tscore = label == "setup score" and str(getattr(st, "position_mode", "orders")) == "target"
                code, consts, _ = _compile(ast, table, MODE_ENTRY_SETUP, f"{name}: {label}",
                                           setupsum=tscore, trades=tscore)
                # (the loop's target pass reads no orders; the kernel's does not set the source)
                _require(not tscore or not np.isin(code[0::2], (OP_ORDERSUM,)).any(),
                         f"{name}: target setup score OrderSum")
                flags[si] = True  # RES-5: OrderSum counts the working orders (kernel _runtime_setups)
            else:
                code, consts = np.zeros(2, np.int64), np.zeros(1, np.float64)
            codes_.append(code)
            consts_.append(consts)
        if st.entry_setup_static_gate is not None:
            gated[si] = True
            gate_rows[si] = _gated_signal_rows(
                st, d, n, int(loc["start"]), bool(loc["entry_context_shifted"][si])
            )
        if loc["tracker_mask"][si] and int(loc["tracker_entry_start"]) > int(loc["start"]):
            # E.4: no tracker entry before the all-strategy strict-warmup start; a
            # runtime entry setup is gated like the loop, which clears those rows.
            if rte[si] and not gated[si]:
                gated[si] = True
                gate_rows[si] = np.ones((d, n), np.bool_)
            if gated[si]:
                gate_rows[si][: int(loc["tracker_entry_start"])] = False
        _require(not getattr(st, "entry_skip_each_bar", False), f"{name}: EntrySkipEachBar")
        # EntrySkip: the AST family wins over a FlatExpr, as in _entry_skip_blocks.
        entry_skip_fallback = getattr(st, "entry_skip_fallback_ast", None)
        entry_skip_flat = getattr(st, "entry_skip_ast", None) if entry_skip_fallback is None else None
        _append_flat(es_flat, si, entry_skip_flat, _ENTRY_SKIP_OPS_OK, f"{name}: EntrySkip")
        if entry_skip_fallback is not None:
            code, consts, _ = _compile(entry_skip_fallback, table, MODE_ENTRY_SKIP, f"{name}: EntrySkip")
            es_kind[si] = 2
        else:
            code, consts = np.zeros(2, np.int64), np.zeros(1, np.float64)
            es_kind[si] = 1 if entry_skip_flat is not None else 0
        es_code.append(code)
        es_const.append(consts)
        # ExitQty: the fraction an exit closes, per exit kind (market, stop, limit); a
        # stop or limit exit reads its own formula, else the general one.
        for k, ast in enumerate((
                st.exit_qty_ast,
                st.exit_stop_qty_ast if st.exit_stop_qty_ast is not None else st.exit_qty_ast,
                st.exit_limit_qty_ast if st.exit_limit_qty_ast is not None else st.exit_qty_ast)):
            fallback = isinstance(ast, Expr)
            _append_flat(xq_flat, 3 * si + k, None if fallback else ast, _EXIT_QTY_OPS_OK, f"{name}: exit qty")
            if fallback:
                code, const, ctx = _compile(ast, table, MODE_EXIT_LEVEL, f"{name}: exit qty")
            else:
                code, const, ctx = np.zeros(2, np.int64), np.zeros(1, np.float64), False
            xq_code.append(code); xq_const.append(const)
            xq_flag[si, k] = 2 if fallback else int(ast is not None)
            if ctx or ast is not None and not fallback and {int(op) for op in ast.node_ops} & _CONTEXT_OPS:
                times = (xrule_t[si], xstop_t[si], xlimit_t[si])[k]
                need_ctx = need_ctx or times == L.ET_NEXT_OPEN
                need_ib_ctx = need_ib_ctx or (k > 0 and times == L.ET_INTRADAY)
        xq_full[si] = exit_qty_closes_everything(st.exit_qty_ast)
        # MaxSetups: a static count, else a FlatExpr, else the AST family (it reads bar data),
        # evaluated per allocation phase.
        ms_fallback = (st.max_setups_fallback_ast if st.max_setups is None and st.max_setups_ast is None
                       else None)
        if ms_fallback is not None:
            code, consts, _ = _compile(ms_fallback, table, MODE_ENTRY_SKIP, f"{name}: MaxSetups",
                                       setupsum=True)  # SetupSum reads the bar's entry signals
            ms_kind[si] = 3  # OrderSum counts the working orders (kernel _max_setups)
        else:
            code, consts = np.zeros(2, np.int64), np.zeros(1, np.float64)
        ms_code.append(code)
        ms_const.append(consts)
        if st.max_setups is not None:
            static = int(max(0, int(st.max_setups)))
            _require(static < 2 ** 31, f"{name}: MaxSetups overflow")
            ms_kind[si], ms_static[si] = 1, static
        elif st.max_setups_ast is not None:
            ms_kind[si] = 2
        _append_flat(ms_flat, si, st.max_setups_ast if st.max_setups is None else None,
                     _SIZING_OPS_OK, f"{name}: MaxSetups")
        for attr, ok, target in (("slippage_ast", _COST_OPS_OK, cost_flat["slip"]),
                                 ("commission_ast", _COMMISSION_OPS_OK, cost_flat["comm"]),
                                 ("commission_lifetime_sum_ast", _COST_OPS_OK, cost_flat["csum"])):
            flat = getattr(st, attr, None)
            if attr != "slippage_ast" and loc["fee_model"] != "commission":
                flat = None  # commission formulas apply only under the commission fee model
            _append_flat(target, si, flat, ok, f"{name}: {attr}")
        if has_route_slip:
            for slot, ast in enumerate(st.route_slip_asts or (None, None, None, None)):
                _append_flat(route_flat, si * 4 + slot, ast, _COST_OPS_OK, f"{name}: route slippage")
        slip_price[si] = getattr(st, "slippage_mode", None) == "price"
        anv = getattr(st, "allow_no_volume", None)
        if anv is None:
            volgate[si] = L.VG_POSITIVE if loc["rt_skip_zero_volume_fills"] else L.VG_PASS
        else:
            volgate[si] = L.VG_PASS if anv else L.VG_REALTEST
        _require(getattr(st, "qty_final_fallback_ast", None) is None, f"{name}: QtyFinal AST fallback")
        _append_flat(qf_flat, si, getattr(st, "qty_final_ast", None), _QTY_OPS_OK, f"{name}: QtyFinal")
        if getattr(st, "qty_final_ast", None) is not None:
            qsnap[si, 1] = _snap_flag(st.qty_final_ast.node_ops)
        _append_flat(sc_flat, si, st.strategy_score_ast, _SCORE_OPS_OK, f"{name}: StrategyScore")
        if st.strategy_score_ast is not None:
            qsnap[si, 2] = _snap_flag(st.strategy_score_ast.node_ops)
        # EntryScore (matrix form): a non-finite score drops the scheduled plan.
        _require(getattr(st, "entry_score_ast", None) is None, f"{name}: EntryScore formula")
        score_matrix = getattr(st, "entry_score_matrix", None)
        if score_matrix is not None:
            _require(isinstance(score_matrix, np.ndarray) and score_matrix.shape == (d, n),
                     f"{name}: EntryScore shape")
            esc_flag[si] = True
            esc_mats.append(np.ascontiguousarray(score_matrix, dtype=np.float64))
        else:
            esc_mats.append(empty_f)
        # Exit rule: static matrix or FlatExpr on whitelisted operations.
        if st.exit_rule_matrix is not None:
            exit_mat_flag[si] = True
            exit_mats.append(np.ascontiguousarray(st.exit_rule_matrix, dtype=np.bool_))
        else:
            exit_mats.append(empty_b)
        if st.exit_rule_ast is not None:
            ops = {int(op) for op in st.exit_rule_ast.node_ops}
            _require(ops <= _EXIT_OPS_OK, f"{name}: exit rule ops {sorted(ops - _EXIT_OPS_OK)}")
            xsnap[si, 0] = _snap_flag(ops)
            # the close phase always computes its context; the open one only when read
            need_ctx = need_ctx or (bool(ops & _CONTEXT_OPS) and xrule_t[si] == L.ET_NEXT_OPEN)
            flat_flag[si] = True
            flat = st.exit_rule_ast
            flat_ops.append(np.ascontiguousarray(flat.node_ops))
            flat_vals.append(np.ascontiguousarray(flat.node_values))
            flat_ch.append(np.ascontiguousarray(flat.node_children))
            flat_mids.append(np.ascontiguousarray(flat.node_matrix_ids))
        else:
            flat_ops.append(np.zeros(0, np.int8))
            flat_vals.append(np.zeros(0, np.float64))
            flat_ch.append(np.zeros((0, 2), np.int32))
            flat_mids.append(np.zeros(0, np.int32))
        # an AST-family exit rule is read only when there is neither a matrix nor a FlatExpr
        rule_fallback = st.exit_rule_fallback_ast if (st.exit_rule_matrix is None
                                                     and st.exit_rule_ast is None) else None
        if rule_fallback is not None:
            code, consts, uses_context = _compile(rule_fallback, table, MODE_EXIT_LEVEL, f"{name}: exit rule")
            xrule_fb[si] = True
            need_ctx = need_ctx or (uses_context and xrule_t[si] == L.ET_NEXT_OPEN)
        else:
            code, consts = np.zeros(2, np.int64), np.zeros(1, np.float64)
        xrule_fb_code.append(code)
        xrule_fb_const.append(consts)
        for attr, flags, store in (("exit_stop", xstop_flag, xstops), ("exit_limit", xlimit_flag, xlimits)):
            mode = xstop_t[si] if attr == "exit_stop" else xlimit_t[si]
            matrix = getattr(st, f"{attr}_matrix")
            if matrix is None:
                store.append(empty_f)
            else:
                flags[si] = True
                store.append(np.ascontiguousarray(matrix, dtype=np.float64))
            # A runtime level (FlatExpr) is read only when there is no matrix, as in the loop.
            flat = getattr(st, f"{attr}_ast") if matrix is None else None
            ast_flags, l_ops, l_vals, l_ch, l_mids = level_flat[attr]
            if flat is not None:
                ops = {int(op) for op in flat.node_ops}
                _require(ops <= _EXIT_OPS_OK, f"{name}: {attr} ops {sorted(ops - _EXIT_OPS_OK)}")
                xsnap[si, 1 if attr == "exit_stop" else 2] = _snap_flag(ops)
                if ops & _CONTEXT_OPS:
                    need_ib_ctx = need_ib_ctx or mode == L.ET_INTRADAY
                    need_ctx = need_ctx or mode == L.ET_NEXT_OPEN
                ast_flags[si] = True
                l_ops.append(np.ascontiguousarray(flat.node_ops))
                l_vals.append(np.ascontiguousarray(flat.node_values))
                l_ch.append(np.ascontiguousarray(flat.node_children))
                l_mids.append(np.ascontiguousarray(flat.node_matrix_ids))
            else:
                l_ops.append(np.zeros(0, np.int8))
                l_vals.append(np.zeros(0, np.float64))
                l_ch.append(np.zeros((0, 2), np.int32))
                l_mids.append(np.zeros(0, np.int32))
            # An AST-family level is read only when there is neither a matrix nor a FlatExpr.
            fallback = getattr(st, f"{attr}_fallback_ast") if (matrix is None and flat is None) else None
            fb_flags, fb_code, fb_const = fb_levels[attr]
            if fallback is not None:
                code, consts, uses_context = _compile(fallback, table, MODE_EXIT_LEVEL, f"{name}: {attr}")
                fb_flags[si] = True
                if uses_context:
                    need_ib_ctx = need_ib_ctx or mode == L.ET_INTRADAY
                    need_ctx = need_ctx or mode == L.ET_NEXT_OPEN
            else:
                code, consts = np.zeros(2, np.int64), np.zeros(1, np.float64)
            fb_code.append(code)
            fb_const.append(consts)
        # SetupSkip: the static matrix is ignored on this path; the AST family is live.
        _append_flat(ssf_flat, si, st.setup_skip_ast, _SETUP_SKIP_OPS_OK, f"{name}: SetupSkip")
        if st.setup_skip_fallback_ast is not None:
            code, consts, _ = _compile(st.setup_skip_fallback_ast, table, MODE_SETUP_SKIP,
                                       f"{name}: SetupSkip", setupsum=True)
            if np.isin(code[0::2], (OP_SETUPSUM,)).any():
                ss_setupsum = True
            # OrderSum: RealTest's allocation counts its scheduled orders, the Python
            # selectors the working orders (SEL-2; kernel eval_setup_skip)
            ss_flag[si] = True
            ss_code.append(code)
            ss_const.append(consts)
        else:
            ss_code.append(np.zeros(2, np.int64))
            ss_const.append(np.zeros(1, np.float64))
    for obj in getattr(portfolio, "strategy_objs", None) or ():
        _require(not callable(getattr(obj, "on_bar", None))
                 and not callable(getattr(obj, "compile_targets", None))
                 and getattr(obj, "python_order_hooks", False) is not True, "Python hooks")
        _require(not (str(getattr(obj, "position_mode", "orders")) == "target"
                      and bool(getattr(obj, "_live_run_off", False))),
                 "live target run-off owner eligibility")

    # Clocks
    plans = loc["strategy_clock_plans"]
    maps = loc["strategy_decision_maps"]
    masks = loc["strategy_decision_masks"]
    hetero = bool(loc["heterogeneous_strategy_clocks"])
    cm = _ClockMaps(d, n)
    has_dec = np.zeros(s, np.bool_)
    dec = cm.lists(s, np.bool_)
    for si in range(s):
        if maps[si] is not None:
            has_dec[si] = True
            dec[si] = cm.view(maps[si], np.bool_)
    own_dec = cm.lists(s, np.bool_)  # the row decides its own period (not a D17/Q6 late row), as the loop
    for si, rows in enumerate(loc["strategy_own_decision_rows"]):
        if rows is not None:
            own_dec[si] = cm.view(rows, np.bool_)
    gate_bh = masks is not None or hetero
    dec_gate = (np.asarray(masks, dtype=np.bool_) if masks is not None
                else np.ones((s, d), np.bool_))
    bh_dec = np.zeros(s, np.bool_)
    clock_managed = np.zeros(s, np.bool_)
    has_exec, exec_src = np.zeros(s, np.bool_), cm.lists(s, np.int64)
    nc_freeze = np.zeros(s, np.bool_)
    has_no, no_src = np.zeros(s, np.bool_), cm.lists(s, np.int64)
    has_nc, nc_src = np.zeros(s, np.bool_), cm.lists(s, np.int64)
    has_pcs, pcs = np.zeros(s, np.bool_), cm.lists(s, np.int64)
    has_entry_src, entry_src = np.zeros(s, np.bool_), cm.lists(s, np.int64)
    owner = cm.lists(s, np.int64)
    sched_price = np.asarray(loc["scheduled_price_strategy"], dtype=np.bool_).copy()
    expiry = cm.lists(s, np.int64)
    stop_day, limit_day = np.zeros(s, np.bool_), np.zeros(s, np.bool_)
    day_session = cm.lists(s, np.int64)
    has_plan, plan_htf = np.zeros(s, np.bool_), np.full((s, d), -1, np.int64)
    from photontest.engine.strategy_clock import daily_grid_plan
    for si, st in enumerate(strategies):
        bar_size = str(getattr(st, "bar_size", "daily"))
        exec_rows = getattr(st, "execution_source_rows", None)
        bh_dec[si] = maps[si] is not None and (exec_rows is not None or bar_size != "daily")
        clock_managed[si] = plans is not None and (exec_rows is not None or bar_size != "daily")
        # a scheduled NextClose sizes from its decision row's recorded bases; a source row
        # before the start places no order (NC-3)
        nc_freeze[si] = (exec_rows is not None and loc["entry_times"][si] == "next_close"
                         and str(getattr(st, "position_mode", "orders")) != "target")  # a target never sizes so
        if exec_rows is not None:
            has_exec[si] = True
            exec_src[si] = cm.view(exec_rows, np.int64)
            compiled_owner = getattr(st, "owner_period_index", None)
            if compiled_owner is not None:
                owner[si] = cm.view(compiled_owner, np.int64)
            else:
                _require(plans is not None, "owner plan")
                owner[si] = cm.view(plans[si].higher_timeframe_row_index, np.int64)
        rows = getattr(st, "next_open_source_rows", None)
        if rows is not None:
            has_no[si] = True
            no_src[si] = cm.view(rows, np.int64)
        rows = getattr(st, "next_close_source_rows", None)
        if rows is not None:
            has_nc[si] = True
            nc_src[si] = cm.view(rows, np.int64)
        rows = getattr(st, "period_close_start_rows", None)
        if rows is not None and loc["coarse_bindings"] is None:  # As in the loop.
            has_pcs[si] = True
            pcs[si] = cm.view(rows, np.int64)
        entry_rows = getattr(st, "entry_source_rows", None)
        entry_rows = entry_rows if entry_rows is not None else exec_rows
        if entry_rows is not None:
            has_entry_src[si] = True
            entry_src[si] = cm.view(entry_rows, np.int64)
        # scheduled price orders, and with volume spill every clocked strategy's remainders,
        # expire at the end of their owner period
        if sched_price[si] or (bool(loc["volume_spill_enabled"]) and exec_rows is not None):
            tif = loc["entry_order_tifs"][si]
            if tif == "day":
                expiry[si] = cm.view(st.day_order_expiry_rows, np.int64)
            elif getattr(st, "order_expiry_rows", None) is not None:
                expiry[si] = cm.view(st.order_expiry_rows, np.int64)
            else:
                expiry[si] = cm.view(loc["scheduled_order_expiry_by_source"][si], np.int64)
        stop_day[si] = loc["exit_stop_tifs"][si] == "day"
        limit_day[si] = loc["exit_limit_tifs"][si] == "day"
        if (stop_day[si] or limit_day[si]) and exec_rows is not None:
            day_session[si] = cm.view(st.day_session_index, np.int64)
        # a clock of its own: the daily grid's own plan is none (open exits need a bar, budgets reset each row)
        if plans is not None and plans[si] is not None and not daily_grid_plan(plans[si]):
            has_plan[si] = True
            from photontest.engine.strategy_clock import entry_budget_owner_rows
            plan_htf[si] = _clock_row(entry_budget_owner_rows(plans[si]), d)
    test_plan = loc["test_clock_plan"]
    from photontest.engine.strategy_clock import entry_budget_owner_rows
    test_htf = (_clock_row(entry_budget_owner_rows(test_plan), d)
                if test_plan is not None else np.full(d, -1, np.int64))

    # Scores and stats groups
    _require(not any(getattr(loc["portfolio"], "stats_group_max_new_rules", ()) or ()),
             "MaxNewPos formulas are evaluated by the loop on the book at the decision bar's close")
    _require(not (getattr(loc["portfolio"], "stats_group_cap_rules", ()) or ()),
             "formula StatsGroup caps are evaluated by the loop on the book at the decision bar's close")
    bounded_ = np.asarray(loc["stats_group_bounded_cap_values"], dtype=np.float64)
    cap_members_ = np.asarray(loc["stats_group_cap_members"], dtype=np.bool_)
    target_rows_ = np.asarray([str(getattr(st, "position_mode", "orders")) == "target"
                               for st in loc["portfolio"].strategies], dtype=np.bool_)
    _require(not (bounded_.shape[0] and cap_members_.ndim == 2 and cap_members_.shape == (bounded_.shape[0], s)
                  and np.any(np.isfinite(bounded_[:, 4:6]).any(axis=1) & (cap_members_ & target_rows_).any(axis=1))),
             "a StatsGroup MaxSymbolExposure or MinFreeCash over target members is checked by the loop's target fills")
    scores = loc["setup_scores_packed"]
    score_rows = _row_list([np.ascontiguousarray(rows, dtype=np.float64) for rows in scores.rows])
    cap_on = bool(loc["stats_group_cap_enabled"])
    cap_mem = np.asarray(loc["stats_group_cap_members"], dtype=np.bool_)
    cap_val = np.asarray(loc["stats_group_cap_values"], dtype=np.float64)
    if not cap_on or cap_mem.ndim != 2 or cap_mem.shape[1] != s:
        cap_mem = np.zeros((0, s), np.bool_)
        cap_val = np.zeros((0, 10), np.float64)
    sg_mem = np.asarray(loc["stats_group_members"], dtype=np.bool_)
    if sg_mem.ndim != 2 or sg_mem.shape[0] == 0:
        sg_mem = np.zeros((0, s), np.bool_)
    sg_mss = np.asarray(loc["stats_group_max_same_symbol"], dtype=np.int64)[: sg_mem.shape[0]]

    source_last = loc["source_last_rows"]
    fee_commission = loc["fee_model"] == "commission"
    # Per strategy: a real strategy checks the real strategies' Slippage / PriceRound
    # only, a tracker every strategy's (the loop's _compute_fill_price gate, E.4).
    fast_cost_base = (not loc["has_fill_type_slip"] and not fee_commission
                      and not loc["has_slippage_model"] and not loc["event_realism"]
                      and not loc["has_fill_round"] and loc["rt_price_round_matrix"] is None)
    fast_cost = np.where(
        np.asarray(loc["tracker_mask"], np.bool_),
        fast_cost_base and not loc["any_strat_has_price_round"]
        and not loc["any_strat_has_slippage_ast"],
        fast_cost_base and not loc["real_strat_has_price_round"]
        and not loc["real_strat_has_slippage_ast"],
    )
    rt_policy = str(opts.get("rt_selection_mode", "default") or "default").strip().lower()
    rows = _coarse_rows(loc, o, h, l, c)
    rt_round.update(_rt_price_round(loc, strategies, pr_kind, pr_code, steps, d, n, rows))
    # D1: RealTest's default TickSize for strategies still without a step (driver rt_default_tick)
    if loc["rt_default_tick"]:
        pr_kind[pr_kind == 0] = 3
    rt_round.update(PR_DEF_HI=np.int64(steps.code(0.01) if loc["rt_default_tick"] else -1),
                    PR_DEF_LO=np.int64(steps.code(0.0001) if loc["rt_default_tick"] else -1))
    # the compiler refuses latency with scheduled clocks; the ages are int32 in the loop
    _require(not (loc["has_fill_latency"] and has_exec.any()), "fill latency with scheduled clocks")
    _require(int(loc["fill_latency_bars"]) < 2 ** 31 - 1, "fill_latency_bars range")
    # the loop carries a market entry over a named missed_open row (missed_entry_window_rows);
    # the kernel has no latent slot of that origin, so it would fill the entry on the named row
    _require(not loc["has_missed_entry_carry"], "missed_entry_window_rows")
    order_only = str(loc["setupskip_netexp_source"]) == "order_only"
    guards = _guards(loc, s, d, realtest)
    fm_flat = (np.zeros(s, np.bool_), [], [], [], [])
    reduce_flat = (np.zeros(s, np.bool_), [], [], [], [])
    fm_code, fm_const = [], []
    for si, st in enumerate(strategies):
        reduce_ast = loc["reduce_formulas"][si]
        _require(not isinstance(reduce_ast, Expr), f"{st.name}: Reduce formula requires the Python evaluator")
        _append_flat(reduce_flat, si, reduce_ast, _QTY_OPS_OK, f"{st.name}: Reduce")
        if reduce_ast is not None:
            qsnap[si, 0] |= _snap_flag(reduce_ast.node_ops)
        ast = getattr(st, 'futures_margin_ast', None)
        if isinstance(ast, Expr):
            code, consts, _ = _compile(ast, table, MODE_ENTRY_SKIP, f"{st.name}: FuturesMargin")
            flat = None
        else:
            flat = ast
            code, consts = np.zeros(0, np.int64), np.zeros(1)
        _append_flat(fm_flat, si, flat, _QTY_OPS_OK, f"{st.name}: FuturesMargin")
        if flat is not None:
            qsnap[si, 0] |= _snap_flag(flat.node_ops)
        fm_code.append(code)
        fm_const.append(consts)
    authored_roll = bool(np.any(loc['authored_roll_rows']))
    rc_flat = (np.zeros(s if authored_roll else 0, np.bool_), [], [], [], [])
    rc_code, rc_const = [], []
    rc_snap = np.zeros(s if authored_roll else 0, np.int64)
    for si, st in enumerate(strategies if authored_roll else ()):
        ast = getattr(st, 'roll_cost_ast', None)
        if isinstance(ast, Expr):
            code, consts, _ = _compile(ast, table, MODE_HELD_ROLL, f"{st.name}: RollCost")
            flat = None
        else:
            flat = ast
            code, consts = np.zeros(0, np.int64), np.zeros(1)
        _append_flat(rc_flat, si, flat, _EXIT_OPS_OK | _COST_OPS_OK, f"{st.name}: RollCost")
        if flat is not None:
            rc_snap[si] = _snap_flag(flat.node_ops)
        rc_code.append(code)
        rc_const.append(consts)
    if not authored_roll:
        # One empty typed row pins the existing bytecode/list ABI without
        # creating an unused AST row for every ordinary strategy.
        _append_flat(rc_flat, 0, None, set(), 'RollCost')
        rc_code.append(np.zeros(0, np.int64))
        rc_const.append(np.zeros(0))
    return _readonly_program(Program(
        RTC_FLAGS=loc["rt_compare_flags"], RTC_PRICES=loc["rt_compare_prices"],
        ROLL_FORMULA=(loc['authored_roll_rows'] if authored_roll else np.zeros(0, np.bool_)),
        ROLL_EVENT=loc['roll_event_mask'], RC_AST=rc_flat[0],
        RC_OPS=_row_list(rc_flat[1]), RC_VALS=_row_list(rc_flat[2]), RC_CH=_row_list(rc_flat[3]), RC_MIDS=_row_list(rc_flat[4]),
        RC_CODE=_row_list(rc_code), RC_CONST=_row_list(rc_const), RC_SNAP=rc_snap,
        FCASH=bool(loc['native_futures_cash']), FM_DEFAULT=loc['default_futures_margin'],
        FM_AST=fm_flat[0], FM_OPS=_row_list(fm_flat[1]), FM_VALS=_row_list(fm_flat[2]), FM_CH=_row_list(fm_flat[3]), FM_MIDS=_row_list(fm_flat[4]),
        FM_CODE=_row_list(fm_code), FM_CONST=_row_list(fm_const),
        RT_STATS=bool(loc['rt_stats_needed']),
        RT_COMPOUNDED=loc['rt_compounded'],
        RT_COST=loc['realtest_cost_semantics'],
        RT_DD_COMPOUNDED=loc['rt_drawdown_compounded'],
        RT_INTRADAY=bool(loc['rt_intraday']),
        # SetupSkip's NetExp (and OrderNetExp) read the orders only, not the open book
        SS_ORDER_ONLY=order_only,
        # the RealTest allocation sizes the candidate's order before a SetupSkip that reads
        # OrderSum, NetExp or OrderNetExp, and before a NetExp guard (the loop's
        # _rt_candidate_order_needed)
        SS_CAND=np.array([
            bool(ss_flag[si] and np.any((ss_code[si][0::2] == OP_ORDERSUM)
                                        | ((ss_code[si][0::2] == OP_VAR)
                                           & np.isin(ss_code[si][1::2], (V_NETEXP, V_ORDERNETEXP)))))
            or bool(ssf_flat[0][si] and np.isin(ssf_flat[1][si], (OP_RUNTIME_NET_EXP,
                                                                  OP_RUNTIME_ORDER_NET_EXP)).any())
            for si in range(s)], np.bool_) | guards["GUARD_L"] | guards["GUARD_S"],
        RT_NUMBER=loc['rt_period_numbers'],
        RT_CALENDAR=loc['rt_calendar_dates'],
        D=d, START=int(loc["start"]), N=n, S=s, G=int(cap_mem.shape[0]), GS=int(sg_mem.shape[0]),
        EVT_CODE=_row_list(evt_code), EVT_CONST=_row_list(evt_const),
        XVT_CODE=_row_list(xvt_code), XVT_CONST=_row_list(xvt_const),
        O=o, H=h, L=l, C=c,
        RAW_C=c if malformed is None else np.ascontiguousarray(loc["raw_c"], dtype=np.float64),
        MARK_CLOSE=c if malformed is None else np.ascontiguousarray(loc["mark_close"], dtype=np.float64),
        MALFORMED=malformed if malformed is not None else np.empty((0, 0), dtype=np.bool_),
        VALID=np.asarray(loc["valid_close_mask"], dtype=np.bool_), **rows,
        ORD=np.asarray(loc["valid_bar_ordinals"], dtype=np.int32),
        UNIV=np.asarray(loc["is_in_universe"], dtype=np.bool_),
        SIDE=side, MAXPOS_T=_max_positions_by_bar(loc, d, s),
        MPT=np.asarray(loc["_max_per_turn"], np.int64),
        DEFER=bool(loc["defer_realtest_this_close"]), **_lifecycle(loc, s, n),
        ACCOUNT_CHECK=account is not None, MS_KIND=ms_kind, MS_STATIC=ms_static, MS_OPS=_row_list(ms_flat[1]),
        MS_VALS=_row_list(ms_flat[2]), MS_CH=_row_list(ms_flat[3]), MS_MIDS=_row_list(ms_flat[4]),
        MS_CODE=_row_list(ms_code), MS_CONST=_row_list(ms_const),
        **_group_entry_rules(loc, s, d),
        ESC_FLAG=esc_flag, ESC_MAT=_row_list(esc_mats), ANY_ESC=bool(esc_flag.any()),
        # DailySetup: a destination-session gate ANDed into every entry signal
        # StrategyScores order the strategies' turns (highest first; W.sord, every bar)
        HAS_SCORES=bool(loc["has_strat_scores"]), SC_FLAG=sc_flat[0], SC_OPS=_row_list(sc_flat[1]),
        SC_VALS=_row_list(sc_flat[2]), SC_CH=_row_list(sc_flat[3]), SC_MIDS=_row_list(sc_flat[4]),
        XSNAP=xsnap, QSNAP=qsnap,
        # the RealTest bar path filters each touched same-bar exit by the entry's kind and the
        # bar's shape before resolving an ambiguity (stop after stop too)
        RT_SAME_BAR=bool(loc["use_realtest_same_bar_path"]),
        # scheduled rebalance: trim over-weight positions back to equal weight at the close
        REBAL=bool(loc["has_rebalance"]), REBAL_THR_MODE=loc["rebalance_mode"] == "threshold",
        REBAL_BOUND=(np.ascontiguousarray(loc["rebalance_boundary"], dtype=np.bool_)
                     if loc["rebalance_boundary"] is not None else np.zeros(d, np.bool_)),
        REBAL_W=np.asarray(loc["rebalance_weights"], np.float64), REBAL_THR=float(loc["rebalance_threshold"]),
        # exit volume cap: each exit closes at most this share of the bar's volume (0: off)
        XVP=float(loc["exit_volume_participation"]),
        # volume spill: a capped entry fills the bar's remaining budget and carries the rest as a
        # working order
        SPILL=bool(loc["volume_spill_enabled"]),
        CANCEL_REM=bool(loc["cancel_remainder"]),
        # external cash flows (CashInOut, FeesInOut) at bar start; separate accounts split them
        # evenly over the non-tracker strategies
        CF=bool(loc["has_cash_flows"]), CF_IN=np.asarray(loc["cash_in_out"], np.float64),
        CF_FEE=np.asarray(loc["fees_in_out"], np.float64),
        OF=bool(loc["has_owner_fees"]),
        # owner FeesList (OF_VALUES, P&L) and CashList (OC_VALUES, external flows) rows per OF_IDS owner
        OF_IDS=np.asarray(owner_ids, np.int64),
        OF_VALUES=(np.asarray([_owner_row(strategies[si].owner_fees_in_out) for si in owner_ids], np.float64)
                   if loc["has_owner_fees"] else np.zeros((0, 0))),
        OC_VALUES=(np.asarray([_owner_row(strategies[si].owner_cash_in_out) for si in owner_ids], np.float64)
                   if loc["has_owner_fees"] else np.zeros((0, 0))),
        CF_K=int(np.count_nonzero(~np.asarray(loc["tracker_mask"], np.bool_))),
        # futures maintenance margin: a per-contract requirement checked at the close; the
        # propose and schedule modes record a decision per bar, schedule also liquidates the
        # proposed cells at the next open and blocks new account exposure while any is queued
        MX=bool(loc["has_futures_margin"]), MX_FM=float(loc["_fut_margin"]),
        MX_MF=float(loc["_maint_frac"]), MX_MODE=_MX_MODES[loc["_maint_action_mode"]],
        MX_MAX=int(loc["_maint_max_attempts"]),
        MX_LOG=bool(loc["has_futures_margin"]),
        MX_SCHED=loc["_maint_action_mode"] == "schedule_conservative",
        # benchmark-beta limits: the loop's beta_aligned_values (the policy's rolling betas, computed
        # once at compile time, in runtime-symbol order) and the policy bounds (NaN: no bound)
        BETA=beta is not None,
        BETA_V=(np.ascontiguousarray(loc["beta_aligned_values"], dtype=np.float64) if beta is not None
                else np.full((1, 1), np.nan)),
        BETA_B=np.array([np.nan if v is None else float(v) for v in (
            (beta.policy.min_net_beta_exposure, beta.policy.max_net_beta_exposure,
             beta.policy.max_gross_beta_exposure) if beta is not None else (None, None, None))], np.float64),
        # A.4 working order priority: 0 none, 1 creation, 2 score (any other string is none)
        WOP={"creation": 1, "score": 2}.get(str(loc["working_order_priority"]), 0),
        # C.1 intrabar exits before the allocation; B.5 exited slots; C.5 freed-slot staging
        EBA=bool(loc["exit_before_alloc"]),
        SGX={"free": 0, "blocked": 1}[str(loc["sg_exited_mode"])],
        STAGE=bool(loc["rt_stage_cap_to_free_slots"]) and bool(loc["exit_before_alloc"]),
        DS_FLAG=np.array([getattr(st, "daily_setup_matrix", None) is not None for st in strategies], np.bool_),
        ANY_DS=any(getattr(st, "daily_setup_matrix", None) is not None for st in strategies),
        DS_MAT=_row_list([np.ascontiguousarray(st.daily_setup_matrix, dtype=np.bool_)
                          if getattr(st, "daily_setup_matrix", None) is not None else np.zeros((0, 0), np.bool_)
                          for st in strategies]),
        QTY_TYPE=qty_type, QTY=qty, HAS_QTY_ROWS=has_qty_rows,
        QTY_ROWS=_row_list([r if r.size else empty_f for r in qty_rows]), QTY_B2R=qty_b2r,
        ORDER_PRICE=order_price, ANY_ORDER_PRICE=bool(order_price.any()), QP_FILL=fill_price_qty,
        ENTRY_TIME=entry_time, HAS_PRICE_ORDER=has_price_order,
        HAS_STOP_ROWS=has_stop, STOP_ROWS=_row_list(stop_rows), STOP_B2R=stop_b2r,
        HAS_LIMIT_ROWS=has_limit, LIMIT_ROWS=_row_list(limit_rows), LIMIT_B2R=limit_b2r,
        HAS_LX_ROWS=has_lx, LX_ROWS=_row_list(lx_rows), LX_B2R=lx_b2r,
        PR_KIND=pr_kind, PR_SCODE=pr_scode, PR_CODE=_row_list(pr_code), **rt_round,
        PR_TAB=np.asarray(steps.steps, np.float64), PR_TAB_SINT=np.asarray(steps.sint, np.int64),
        PR_TAB_E=np.asarray(steps.e, np.int64),
        QR_DECLARED=qr_declared, QR_STEP=qr_step, QR_HAS_ROWS=qr_has_rows, QR_ROWS=_row_list(qr_rows),
        QR_B2R=qr_b2r, ANY_QTY_ROUND=bool(loc["any_strat_has_qty_round"]),
        SIG=_daily_gated(_signal_bits(loc["entry_signals_packed"].bits, gate_rows, int(loc["start"])),
                         strategies, rte),
        GATED=gated,
        RTE=rte, RTE_CODE=_row_list(rte_code), RTE_CONST=_row_list(rte_const),
        RTS=rts, RTS_CODE=_row_list(rts_code), RTS_CONST=_row_list(rts_const), ANY_RT=bool((rte | rts).any()),
        SCORE_ROWS=score_rows, SCORE_B2R=np.asarray(scores.bar_to_row, dtype=np.int64),
        EXIT_MAT_FLAG=exit_mat_flag, EXIT_MAT=_row_list(exit_mats),
        EXIT_FLAT_FLAG=flat_flag, FLAT_OPS=_row_list(flat_ops), FLAT_VALS=_row_list(flat_vals),
        FLAT_CH=_row_list(flat_ch), FLAT_MIDS=_row_list(flat_mids),
        MATRIX_STACK=loc["matrix_stack"], ROW_MAPS=loc["matrix_row_maps"],
        NEED_OPEN_CTX=need_ctx, XRULE_T=xrule_t, XSTOP_T=xstop_t, XLIMIT_T=xlimit_t,
        HAS_NC_SRC=has_nc, NC_SRC=nc_src,
        CLOSE_EXITS=bool(np.isin(np.concatenate([xrule_t, xstop_t, xlimit_t]),
                                 (L.ET_THIS_CLOSE, L.ET_NEXT_CLOSE)).any()),
        XSTOP_FLAG=xstop_flag, XSTOP=_row_list(xstops), XLIMIT_FLAG=xlimit_flag,
        XSTOP_KEEP_PREV=loc['rts_previous_exit_levels']['stop'],
        XLIMIT_KEEP_PREV=loc['rts_previous_exit_levels']['limit'],
        XLIMIT=_row_list(xlimits),
        XSTOP_AST=level_flat["exit_stop"][0], XSTOP_OPS=_row_list(level_flat["exit_stop"][1]),
        XSTOP_VALS=_row_list(level_flat["exit_stop"][2]), XSTOP_CH=_row_list(level_flat["exit_stop"][3]),
        XSTOP_MIDS=_row_list(level_flat["exit_stop"][4]),
        XLIMIT_AST=level_flat["exit_limit"][0], XLIMIT_OPS=_row_list(level_flat["exit_limit"][1]),
        XLIMIT_VALS=_row_list(level_flat["exit_limit"][2]), XLIMIT_CH=_row_list(level_flat["exit_limit"][3]),
        XLIMIT_MIDS=_row_list(level_flat["exit_limit"][4]),
        NEED_IB_CTX=need_ib_ctx,
        XQ_FLAG=xq_flag, XQ_FULL=xq_full, XQ_OPS=_row_list(xq_flat[1]), XQ_VALS=_row_list(xq_flat[2]),
        XQ_CH=_row_list(xq_flat[3]), XQ_MIDS=_row_list(xq_flat[4]),
        XQ_CODE=_row_list(xq_code), XQ_CONST=_row_list(xq_const),
        RT_SLIP=has_route_slip, RT_SLIP_FLAG=route_flat[0],
        RT_SLIP_OPS=_row_list(route_flat[1]), RT_SLIP_VALS=_row_list(route_flat[2]),
        RT_SLIP_CH=_row_list(route_flat[3]), RT_SLIP_MIDS=_row_list(route_flat[4]),
        SLIP_AST=cost_flat["slip"][0], SLIP_PRICE=slip_price,
        SLIP_OPS=_row_list(cost_flat["slip"][1]), SLIP_VALS=_row_list(cost_flat["slip"][2]),
        SLIP_CH=_row_list(cost_flat["slip"][3]), SLIP_MIDS=_row_list(cost_flat["slip"][4]),
        COMM_AST=cost_flat["comm"][0],
        COMM_OPS=_row_list(cost_flat["comm"][1]), COMM_VALS=_row_list(cost_flat["comm"][2]),
        COMM_CH=_row_list(cost_flat["comm"][3]), COMM_MIDS=_row_list(cost_flat["comm"][4]),
        COMM_SUM=cost_flat["csum"][0] & cost_flat["comm"][0],
        CSUM_OPS=_row_list(cost_flat["csum"][1]), CSUM_VALS=_row_list(cost_flat["csum"][2]),
        CSUM_CH=_row_list(cost_flat["csum"][3]), CSUM_MIDS=_row_list(cost_flat["csum"][4]),
        SLIP_MODEL={"fixed": L.SM_FIXED, "sqrt_impact": L.SM_SQRT}.get(str(loc["slippage_model"]), L.SM_NONE),
        SLIP_MODEL_BPS=float(loc["slippage_model_bps"]), SLIP_MODEL_COEF=float(loc["slippage_model_coef"]),
        VOL=np.ascontiguousarray(loc["fill_volume_matrix"], dtype=np.float64), VOLGATE=volgate,
        VOLG=np.ascontiguousarray(loc["gate_volume_matrix"], dtype=np.float64),
        **_event_realism(loc, side),
        SYMCAP=float(loc["max_symbol_exposure_scalar"]),
        SS_FLAG=ss_flag, SS_CODE=_row_list(ss_code), SS_CONST=_row_list(ss_const),
        X_BOOL=_row_list(table.bools or [np.zeros((0, 0), np.bool_)]),
        X_VALS=_row_list(table.vals or [np.zeros((0, 0), np.float64)]),
        X_MAPS=_row_list(table.maps or [np.zeros(0, np.int64)]),
        EXT_PTR=np.asarray(table.scope_ptr, np.int64), EXT_MEM=np.asarray(table.scope_mem or [0], np.int64),
        EXT_COMB=np.asarray(table.scope_comb or [False], np.bool_),
        **_group_statistics(loc, table, s),
        ES_KIND=es_kind, ES_OPS=_row_list(es_flat[1]), ES_VALS=_row_list(es_flat[2]),
        ES_CH=_row_list(es_flat[3]), ES_MIDS=_row_list(es_flat[4]),
        ES_CODE=_row_list(es_code), ES_CONST=_row_list(es_const),
        SSF_FLAG=ssf_flat[0], ANY_SSF=bool(ssf_flat[0].any()), SSF_OPS=_row_list(ssf_flat[1]), SSF_VALS=_row_list(ssf_flat[2]),
        SSF_CH=_row_list(ssf_flat[3]), SSF_MIDS=_row_list(ssf_flat[4]),
        SS_MODE=np.asarray(loc["setup_skip_eval_modes"], np.int64),
        BPY=np.asarray(loc["strategy_bars_per_year"], np.float64),
        BPQ=np.asarray(loc["strategy_bars_per_quarter"], np.float64),
        BPM=np.asarray(loc["strategy_bars_per_month"], np.float64),
        BPW=np.asarray(loc["strategy_bars_per_week"], np.float64),
        QTY_KIND=qty_kind, QTY_OPS=_row_list(qty_flat[1]), QTY_VALS=_row_list(qty_flat[2]),
        QTY_CH=_row_list(qty_flat[3]), QTY_MIDS=_row_list(qty_flat[4]),
        QTY_CODE=_row_list(qty_code), QTY_CONST=_row_list(qty_const),
        QTY_FILL_BAR=bool(loc["entry_quantity_expr_uses_fill_bar"]),
        QF_FLAG=qf_flat[0], QF_OPS=_row_list(qf_flat[1]), QF_VALS=_row_list(qf_flat[2]),
        QF_CH=_row_list(qf_flat[3]), QF_MIDS=_row_list(qf_flat[4]),
        XRULE_FB=xrule_fb, XRULE_FB_CODE=_row_list(xrule_fb_code), XRULE_FB_CONST=_row_list(xrule_fb_const),
        XSTOP_FB=fb_levels["exit_stop"][0], XSTOP_FB_CODE=_row_list(fb_levels["exit_stop"][1]),
        XSTOP_FB_CONST=_row_list(fb_levels["exit_stop"][2]),
        XLIMIT_FB=fb_levels["exit_limit"][0], XLIMIT_FB_CODE=_row_list(fb_levels["exit_limit"][1]),
        XLIMIT_FB_CONST=_row_list(fb_levels["exit_limit"][2]),
        SHIFTED=np.asarray([
            bool(loc["use_prev_bar_for_entries"]) if loc["entry_times"][si] is None
            else loc["entry_times"][si] != "this_close" for si in range(s)
        ], dtype=np.bool_),
        ENTRY_SHIFTED=np.asarray(loc["entry_context_shifted"], dtype=np.bool_),
        FEE_COMMISSION=fee_commission, FAST_COST=fast_cost,
        # fill_price_round_step snaps fill prices of strategies without their own PriceRound
        FILL_ROUND=float(loc["fill_price_round_step"]),
        FR_ON=np.array([bool(loc["has_fill_round"]) and getattr(st, "price_round", None) is None
                        and getattr(st, "price_round_matrix", None) is None and not loc["rt_default_tick"]
                        for st in strategies], np.bool_),
        COST_BPS=float(loc["cost_bps"]), SLIP_BPS=float(loc["slippage_bps"]),
        FEE_BPS=float(loc["fee_bps"]), STOP_SLIP=float(loc["stop_slip_bps"]),
        LIMIT_SLIP=float(loc["limit_slip_bps"]), OPEN_SLIP=float(loc["open_slip_bps"]),
        CLOSE_SLIP=float(loc["close_slip_bps"]),
        ENTRY_RATE=np.asarray(loc["strat_entry_fee_rate"], np.float64),
        EXIT_RATE=np.asarray(loc["strat_exit_fee_rate"], np.float64),
        FIXED=np.asarray(loc["strat_commission_fixed"], np.float64),
        PV=float(loc["point_value_factor"]), PV_BY_SYMBOL=(loc["point_value"] if loc["mixed_point_values"] else None),
        PV_FINITE=(not loc["mixed_point_values"]) or bool(np.isfinite(np.asarray(loc["point_value"], np.float64)).all()), INIT=np.asarray(loc["per_strat_init_arr"], np.float64),
        INIT_CAPITAL=float(loc["init_capital"]), **_side2(loc),
        TRK=np.asarray(loc["tracker_mask"], np.bool_), HAS_TRK=bool(loc["has_trackers"]),
        CORE_EXCL=np.asarray(loc["core_pnl_exclude_mask"], np.bool_),
        COMBINED=bool(loc["use_combined_equity"]), BASE_CASH=loc["alloc_base_mode"] == "cash",
        # RealTest Allocation formulas: the basis code (0 default, 1 combined, 2 own, 3 start),
        # its scale and the offset from the strategy's equity to its own start
        HAS_ALLOC=bool(loc["has_alloc_basis"]),
        ALLOC_BASIS=np.asarray(loc["alloc_basis_code"], np.int64).copy(),
        ALLOC_K=np.asarray(loc["alloc_scale"], np.float64).copy(),
        ALLOC_OFF=np.asarray(loc["alloc_own_offset"], np.float64).copy(),
        # 1f: the sole real strategy owning the shared account (-1: none); its OwnEquity adds the
        # account's postings (the loop's _own_equity_value)
        SOLE=int(loc["sole_account_owner"]),
        PNL=bool(loc["opts"].get("include_pnl_attribution")),
        PNL_START=int(loc["rts_output_capture"].get("result_recording", {}).get("symbol_start_bar", 0)),
        REFUSED=bool(loc["opts"].get("include_refused_entries")),
        PNL_DAY=np.array(loc["rts_output_capture"].get("result_recording", {}).get("symbol_day", np.empty(0, np.int64)), copy=True),
        LEDGER=bool(loc["account_ledger_audit"]), SHARED=bool(loc["shared_cash"]),
        ALLOW_NEG_CASH=bool(loc["allow_negative_free_cash"]),
        CAP=bool(loc["_cap_sizing_active"]), CAP_FACTOR=float(loc["_cap_factor"]),
        CAP_FIXED=np.nan if loc["_cap_fixed"] is None else float(loc["_cap_fixed"]),
        LEV_MULT=float(loc["max_leverage"]) if loc["has_leverage"] else 1.0,  # QTY-6
        # leverage: a long entry's budget is the buying power left (equity times the
        # multiple, less the long exposure) instead of cash
        LEV=bool(loc["has_leverage"]), MAXLEV=float(loc["max_leverage"]),
        # fill latency: market entries wait N bars in the latent queue, stop/limit orders rest
        # dormant for N bars
        LAT=int(loc["fill_latency_bars"]) if loc["has_fill_latency"] else 0,
        # an entry fill is truncated to this share of the bar's volume (0: off)
        MVP=float(loc["max_volume_participation"]),
        # pyramiding: adds to a held position when its setup fires again (levels never exceed
        # the bar count, so the clamp is exact), and the close-based trailing stop
        PYR=bool(loc["has_pyramid"]),
        PYR_ON=np.array([bool(st.allow_pyramid) and int(st.max_pyramid) > 0 for st in strategies], np.bool_),
        PYR_MAX=np.array([min(int(st.max_pyramid), d + 1) if st.allow_pyramid else 0 for st in strategies],
                         np.int64),
        PYR_TRAIL=float(loc["pyramid_trailing_stop"]),
        # futures roll cost: a cash flow at bar start on every held position
        ROLL=bool(loc["has_roll_cost"]),
        ROLL_M=(np.ascontiguousarray(loc["roll_cost_matrix"], dtype=np.float64) if loc["has_roll_cost"]
                else np.zeros((0, 0))),
        ROLL_ABS=bool(loc["roll_cost_is_absolute"]), ROLL_SCALE=float(loc["_roll_scale"]),
        ATTR_ROLL=bool(loc["attribute_roll"]), **_carry_flows(loc, d),
        # separate cash dividends (bar start, per held cell) and stock splits (bar start, before
        # any price use): the loop's own matrices, NaN cells included
        DIV=bool(loc["has_dividends"]),
        DIV_IGNORE=(np.asarray([st.ignore_dividends for st in strategies], np.bool_)
                    if any(st.ignore_dividends for st in strategies) else np.zeros(0, np.bool_)),
        DIV_M=(np.ascontiguousarray(loc["div_matrix"], dtype=np.float64) if loc["has_dividends"]
               else np.zeros((0, 0))),
        SPLIT=bool(loc["has_splits"]),
        SPLIT_M=(np.ascontiguousarray(loc["split_matrix"], dtype=np.float64) if loc["has_splits"]
                 else np.zeros((0, 0))),
        # 8b C: the cumulative split factors (driver split_cum), empty without a split
        SPLIT_CUM=(np.ascontiguousarray(loc["split_cum"], dtype=np.float64) if loc.get("split_cum") is not None
                   else np.zeros((0, 0))),
        FILL_PRE_FEE=bool(loc["rt_fillprice_pre_fee"]),
        QRS=float(loc["qty_round_step"]),
        # RealTest Reduce (other selector modes refuse enabled values)
        RED=(np.asarray(loc["reduce_flags"], dtype=np.bool_).copy() if loc["reduce_flags"] is not None
             else np.zeros(s, np.bool_)),
        RED_STEP=np.asarray(loc["realtest_reduce_qty_round_steps"], dtype=np.float64).copy(),
        RED_FLOOR=np.asarray(loc["reduce_floors"], dtype=np.float64).copy(),
        RED_AST=reduce_flat[0], RED_OPS=_row_list(reduce_flat[1]), RED_VALS=_row_list(reduce_flat[2]),
        RED_CH=_row_list(reduce_flat[3]), RED_MIDS=_row_list(reduce_flat[4]),
        QR_MODE={"ceil": 1, "round": 2}.get(str(loc["qty_round_mode"]), 0),
        LOT=float(loc["qty_lot_size"]), QMIN=float(loc["qty_min"]),
        CAP_LONG=float(loc["max_long_scalar"]), CAP_SHORT=float(loc["max_short_scalar"]),
        MIN_NET=float(loc["min_net_scalar"]), MAX_NET=float(loc["max_net_scalar"]),
        CAP_GROSS=float(loc["max_gross_scalar"]), WEIGHT=bool(loc["use_weight_exposure"]),
        MAX_INV=float(loc["max_invested"]), MAX_LINV=float(loc["max_long_invested"]),
        MAX_SINV=float(loc["max_short_invested"]), MAX_NEW=int(loc["max_new_entries"]),
        CAP_ON=cap_on and cap_mem.shape[0] > 0, CAP_MEM=cap_mem, CAP_VAL=cap_val,
        BND=bool(loc["has_bounded_group_caps"]),
        BND_VAL=np.asarray(loc["stats_group_bounded_cap_values"], np.float64),
        BND_NEW=bool(loc["has_bounded_new_caps"]),
        BND_SYM=bool(loc["has_bounded_symbol_caps"]),
        BND_CAT=bool(loc["has_bounded_category_caps"]),
        BND_KEYS=np.asarray(loc["stats_group_cap_category_ids"], np.int64),
        BND_CASH=bool(loc["has_bounded_cash_caps"]),
        CAP_STRATS=np.asarray(loc["stats_group_cap_strategies"], np.int64),
        SG_MEM=sg_mem, SG_MSS=sg_mss,
        BLOCK_REENTRY=bool(loc["block_same_bar_reentry"]),
        REQ_FLAT_PREV=bool(loc["entry_require_flat_prev_close"]),
        ALLOW_MULTI=bool(loc["allow_multi_strategy_same_symbol"]),
        ALLOW_OPP=bool(loc["allow_opposite_same_sym"]),
        LIQ_END=bool(loc["liquidate_on_end"]), LIQ_SYM_END=bool(loc["liquidate_on_symbol_end"]),
        # the last row with real prices when tracker-only coarse event rows trail it
        REAL_EOD=int(loc["real_eod_row"]),
        SRC_LAST=(np.asarray(source_last, np.int64) if source_last is not None
                  else np.full(n, -2, np.int64)),
        EOD=_order_expiry_bars(loc),
        RELEASE_ON=realtest and (rt_policy == "turns" or bool(loc["stats_group_cap_enabled"])),
        SELECTOR=selector, NONRT=not realtest,
        XDEP_IDS=np.asarray(loc["extern_deps_ids"], np.int32),
        XDEP_CNT=np.asarray(loc["extern_deps_counts"], np.int32),
        # No static SetupSkip: avoid making the compiler's broadcast False
        # plane contiguous in _readonly_program. Runtime SetupSum uses W.setup_mat.
        SS_MAT=(np.asarray(loc["setup_skip_packed"], np.bool_)
                if any(st.setup_skip_matrix is not None for st in strategies)
                else np.zeros((1, 1, 1), np.bool_)),
        TURNS=rt_policy == "turns",
        MIN_FREE_CASH=float(loc["min_free_cash"]),
        MAX_NEW_STRAT=int(loc["max_new_entries_per_strategy"]),
        F32=bool(loc["ohlcv_source_id"]) and str(loc["ohlcv_source_dtype"]) == "float32",
        ALLOW_WO=bool(loc["allow_working_orders"]), SAME_BAR_EXIT=bool(loc["same_bar_entry_exit"]),
        AMB=_AMBIGUITY[str(loc["runtime_ambiguity_mode"])],
        ALLOW_RULE_ENTRY_BAR=bool(loc["allow_exit_rule_on_entry_bar"]),
        AUDIT=bool(loc["accounting_audit"]),
        STRICT_HELD=loc["_held_close_mode"] == "strict",
        CHECK_HELD=loc["_held_close_mode"] != "off",  # data_validation_mode off skips the check
        EXC=bool(loc["track_excursions"]),  # per-trade MAE/MFE from the bar's range
        # the allocation bases, or SetupSkip's Equity and exposure denominator, from the
        # previous close equity
        ALLOC_PREV=bool(loc["alloc_uses_prev_close_equity"]),
        SS_PREV=bool(loc["setupskip_uses_prev_close_equity"]),
        EXPR_PRIOR=loc["exit_order_expr_timing"] == "prior_bar",
        GATE_BH=gate_bh, HAS_MASKS=masks is not None, DEC_GATE=dec_gate, HAS_DEC=has_dec, DEC=dec, BH_DEC=bh_dec,
        BH_OPEN=np.asarray(loc["same_cadence_hourly"], dtype=np.bool_),
        CLOCK_MANAGED=clock_managed, HAS_EXEC_SRC=has_exec, EXEC_SRC=exec_src,
        TGT_WEEKLY_CLOSE=np.asarray([
            plans is not None and plans[si] is not None and plans[si].bar_size in {"weekly", "1w"}
            for si in range(s)
        ], dtype=np.bool_),
        NC_SCHED=bool(loc["has_scheduled_next_close_entries"]), NC_FREEZE=nc_freeze,
        HAS_NO_SRC=has_no, NO_SRC=no_src, HAS_ENTRY_SRC=has_entry_src, ENTRY_SRC=entry_src,
        OWNER=owner, SCHED_PRICE=sched_price, EXPIRY=expiry, STOP_TIF_DAY=stop_day,
        LIMIT_TIF_DAY=limit_day, DAY_SESSION=day_session,
        # 8b B: an exit attached to this strategy's intrabar entry reads the opening account with its own fill
        IB_OVR=np.asarray([bool(getattr(st_, "attached_levels_read_account", False)) for st_ in strategies],
                          dtype=np.bool_), HAS_PLAN=has_plan, PLAN_HTF=plan_htf,
        OWN_DEC=own_dec,
        INTRADAY_DAILY=np.asarray(loc["intraday_daily_clock"], dtype=np.bool_).copy(),
        COARSE_CLOCK=loc["coarse_strategy_clock"],
        # F2: unclocked intraday Day entry orders and each row's session (zeros: no session change)
        ENTRY_DAY=np.ascontiguousarray(loc["entry_day_rest"], dtype=np.bool_),
        SESSION=(np.ascontiguousarray(loc["entry_day_sessions"], dtype=np.int64)
                 if loc["entry_day_rest"].any() else np.zeros(d, np.int64)),
        HAS_TEST_PLAN=test_plan is not None, TEST_HTF=test_htf, **_categories(loc, s, n),
        **guards,
        **_targets(loc, strategies, s, d, n, cap_mem, scores),
        SS_SETUPSUM=ss_setupsum and realtest,  # only RealTest's allocation reads the mask
        # resolve_market_entry: a market entry without an entry time fills at the close
        POM_CLOSE=loc["price_on_market"] == "close",
        AMO=bool(loc["alloc_minus_orders"]),  # D.4: sizing bases less the working orders
        HAS_PCS=has_pcs, PCS=pcs,  # Coarse period ends map to their first row for close exits.
        # PRS-1: the global directional order-price step (price >= 1 / < 1), before PriceRound
        PRS_GE1=float(loc["price_round_step_ge1"]), PRS_LT1=float(loc["price_round_step_lt1"]),
    ))


def _targets(loc: dict[str, Any], strategies: Any, s: int, d: int, n: int, cap_mem: np.ndarray,
             scores: Any) -> dict[str, Any]:
    """Target mode (position_mode="target"): per strategy the decision time, the planner's
    unit, allocation, static strategy score, MaxPerTurn and name rank; the symbols' name
    order; the target policy and the planner's account constraints (NaN: None) as the loop
    passes them; the lot size. Shapes outside the core's target mode stay on the loop."""
    mask = np.asarray(loc["target_strategy_mask"], dtype=np.bool_)
    out: dict[str, Any] = dict(
        TGT_ON=bool(mask.any()), TGT=mask, TGT_ET=np.zeros(s, np.int64), TGT_UNIT=np.zeros(s, np.int64),
        TGT_SCOPE=np.ones((s, n) if mask.any() else (1, 1), np.bool_),
        TGT_ALLOC=np.zeros(s), TGT_SSCORE=np.zeros(s), TGT_MPT=np.zeros(s, np.int64),
        TGT_NRANK=np.zeros(s, np.int64), TGT_SORD=np.arange(n, dtype=np.int64),
        TGT_SRANK=np.arange(n, dtype=np.int64), TGT_MDW=0.0, TGT_MTV=0.0, TGT_DRB=0.0,
        TGT_CAPS=np.full(6, np.nan),
        TGT_LOT=1.0, TGT_VOL=bool(loc["has_volume_matrix"]),
        TGT_FLAT=np.zeros(s, np.bool_), TGT_FB=np.zeros(s, np.bool_),
        # an account model without shorting closes a short target to flat
        TGT_NOSHORT=(loc.get("account_capabilities") is not None
                     and not loc["account_capabilities"].model.supports_shorting),
    )
    if not mask.any():
        return out
    ts = loc["state"].target_state
    _require(ts is not None and not (ts.lots or ts.prior_targets or ts.working_orders or ts.decisions
                                     or ts.adjustments or ts.fills or ts.episodes or ts.orders),
             "target continuation: core init does not restore FIFO lots, planner maps or audit records")
    names = [str(st.name) for st in strategies]
    symbols = list(loc["target_symbol_names"])
    _require(len(set(names)) == s, "target mode: duplicate strategy names")
    _require(all(isinstance(x, str) for x in symbols) and len(set(symbols)) == n, "target mode: symbol names")
    # features whose per-slot side the core reads as the declared side
    _require(not loc["has_pyramid"], "target mode with pyramiding")
    _require(not loc["has_category_caps"] and int(loc["max_same_cat"]) <= 0, "target mode with category caps")
    _require(not loc["has_futures_margin"], "target mode with futures margin")
    _require(loc["coarse_bindings"] is None, "target mode with coarse bindings")
    pv = loc["point_value"]
    lot = float(loc["qty_lot_size"])
    lot = lot if lot > 0.0 else 1.0
    _require(np.all(np.isfinite(pv)) and np.all(np.asarray(pv) > 0.0) and np.isfinite(lot), "target instruments")
    b2r = np.asarray(scores.bar_to_row, dtype=np.int64)
    for si in np.flatnonzero(mask):
        st = strategies[si]
        name = names[si]
        if st.execution_symbol_mask is not None:
            out["TGT_SCOPE"][si] = st.execution_symbol_mask
        et = str(st.entry_time or "next_open")
        _require(et in ("next_open", "this_close", "next_close"), f"{name}: target entry_time {et}")
        out["TGT_ET"][si] = L.ENTRY_TIME_CODES[et]
        unit = str(st.qty_type).strip().lower()
        _require(unit in L.TU_CODES, f"{name}: target qty_type")
        out["TGT_UNIT"][si] = L.TU_CODES.get(unit, L.TU_SHARES)
        # the compiled rows, else a FlatExpr, else an AST-family formula (both checked with the
        # quantities: one that reads the position or a runtime aggregate stays on the loop)
        out["TGT_FLAT"][si] = st.quantity_matrix is None and st.quantity_ast is not None
        out["TGT_FB"][si] = (st.quantity_matrix is None and st.quantity_ast is None
                             and st.quantity_fallback_ast is not None)
        _require(isinstance(st.quantity_matrix, np.ndarray) or out["TGT_FLAT"][si] or out["TGT_FB"][si],
                 f"{name}: target quantity formula")
        _require(st.strategy_score_ast is None and st.qty_price is None,
                 f"{name}: target StrategyScore formula or qty_price")
        _require(np.array_equal(b2r[si], np.arange(d)), f"{name}: target setup score rows")
        out["TGT_ALLOC"][si] = float(st.allocation)
        out["TGT_SSCORE"][si] = float(st.strategy_score)
        out["TGT_MPT"][si] = int(st.max_per_turn)
    rank = {name: k for k, name in enumerate(sorted(names))}
    out["TGT_NRANK"] = np.asarray([rank[name] for name in names], np.int64)
    order = sorted(range(n), key=lambda j: symbols[j])
    out["TGT_SORD"] = np.asarray(order, np.int64)
    out["TGT_SRANK"][order] = np.arange(n)
    policy = dict(loc["opts"].get("target_policy") or {})
    out["TGT_MDW"] = float(policy.get("min_delta_weight", 0.0))
    out["TGT_MTV"] = float(policy.get("min_trade_value", 0.0))
    out["TGT_DRB"] = float(policy.get("drift_band", 0.0))

    def cap(value: Any) -> float:  # the driver's _finite_cap (None -> NaN)
        return np.nan if value is None or not np.isfinite(float(value)) else float(value)

    out["TGT_CAPS"] = np.asarray([cap(loc["opts"].get("max_symbol_exposure"))] + [
        cap(loc[name]) for name in ("max_long_scalar", "max_short_scalar", "max_gross_scalar", "min_net_scalar",
                                    "max_net_scalar")], np.float64)
    out["TGT_LOT"] = lot
    return out


def _event_realism(loc: dict[str, Any], side: np.ndarray) -> dict[str, Any]:
    """Event realism: blocked fills (halts, LULD, short restrictions) and the extra
    spread, participation and borrow cost; the matrices the loop resolved at setup."""
    on = bool(loc["event_realism"])
    empty = np.zeros((0, 0))

    def matrix(name: str) -> np.ndarray:
        value = loc[name]
        return np.ascontiguousarray(value, dtype=np.float64) if (on and value is not None) else empty

    fields = dict(
        ER=on, ER_FACTOR=float(loc["event_realism_spread_slippage_factor"]),
        ER_PART=float(loc["event_realism_participation_bps"]),
        ER_SPREAD=matrix("event_realism_spread_bps"), ER_HALT=matrix("event_realism_halt_state"),
        ER_LULD=matrix("event_realism_luld_state"), ER_CANSHORT=matrix("event_realism_can_short"),
        ER_BORROW=matrix("event_realism_borrow_fee"), ER_SSR=matrix("event_realism_ssr_active"),
    )
    if on:
        _require(all(fields[k].size for k in ("ER_SPREAD", "ER_HALT", "ER_LULD")), "event_realism inputs")
        _require(not (side < 0).any()
                 or all(fields[k].size for k in ("ER_CANSHORT", "ER_BORROW", "ER_SSR")),
                 "event_realism short inputs")
    return fields


def _rt_price_round(loc: dict[str, Any], strategies: Any, pr_kind: np.ndarray, pr_code: list,
                    steps: Any, d: int, n: int, rows: dict[str, Any]) -> dict[str, Any]:
    """The RealTest PriceRound matrix (rt_price_round_field) for strategies without their own
    PriceRound: the cell's positive step, else zero. Only
    a valid cell counts as an explicit tick for the float32 trigger proofs."""
    matrix = loc["rt_price_round_matrix"]
    s = len(strategies)
    flags = np.zeros(s, np.bool_)
    xcodes = [np.zeros((0, 0), np.int32) for _ in range(s)]
    if matrix is not None:
        arr = np.asarray(matrix, dtype=np.float64)
        _require(arr.shape == (d, n), "rt_price_round matrix shape")
        valid = np.isfinite(arr) & (arr > 0.0)
        eff = np.where(valid, arr, 0.0)

        def codes(values: np.ndarray) -> np.ndarray:
            unique, inverse = np.unique(values, return_inverse=True)
            lut = np.array([steps.code(v) for v in unique], dtype=np.int32)
            return np.ascontiguousarray(lut[inverse].reshape(d, n))

        eff_codes, x_codes = codes(eff), codes(np.where(valid, arr, 0.0))
        for si in range(s):
            if pr_kind[si] == 0:
                pr_kind[si] = 2
                pr_code[si] = eff_codes
                flags[si] = True
                xcodes[si] = x_codes
    return dict(PR_RTX=flags, PR_XCODE=_row_list(xcodes))


def _coarse_timing(record: dict[str, Any], cb: Any, j: int, entry_t: int, exit_t: int, kind: int,
                   entry_close: bool, exit_open: bool) -> None:
    """A coarse symbol's trade names the Daily prices its fills rest on; on a row eligible
    for both, the fill's own class picks the label (NC-10)."""
    k = np.flatnonzero(np.asarray(cb.symbol_indices) == j)
    if k.size == 0:
        return
    k = int(k[0])
    if bool(cb.open_eligible[entry_t, k]) and not (entry_close and bool(cb.close_eligible[entry_t, k])):
        record["entry_timing_basis"] = "known_daily_open"
    elif bool(cb.close_eligible[entry_t, k]):
        record["entry_timing_basis"] = "known_daily_close"
    open_fill = bool(cb.open_eligible[exit_t, k]) and record["raw_exit_price"] == float(cb.open_prices[exit_t, k])
    if kind in (L.KIND_STOP, L.KIND_LIMIT) and bool(cb.range_eligible[exit_t, k]) and not open_fill:  # COARSE-1
        record["exit_timing_basis"] = "modeled_daily_range_first_fine_event"
    elif bool(cb.open_eligible[exit_t, k]) and (exit_open or not bool(cb.close_eligible[exit_t, k])):
        record["exit_timing_basis"] = "known_daily_open"
    elif bool(cb.close_eligible[exit_t, k]):
        record["exit_timing_basis"] = "known_daily_close"


def _coarse_rows(loc: dict[str, Any], o: np.ndarray, h: np.ndarray, l: np.ndarray,
                 c: np.ndarray) -> dict[str, Any]:
    """Coarse execution bindings (Daily-only symbols on a finer source panel): the per-bar
    rows each phase reads, as the loop's price block builds them. Phase open/close are the
    Daily open/close on their eligible rows; px_open/px_close carry the last published mark
    (the Daily open from its row, the Daily close once published at the close; event rows
    show the fine columns' last published close); highs and lows come from the range row.
    Without bindings every row is the raw array itself."""
    valid = np.asarray(loc["valid_close_mask"], dtype=np.bool_)
    cb = loc["coarse_bindings"]
    if cb is None:
        return dict(PHO=o, PHC=c, PXO=o, PXH=h, PXL=l, PXC=c, PXC1=c, XQC=c, OK_OPEN=valid, OK_CLOSE=valid,
                    OK_PERIOD=valid, COARSE=False, COARSE_J=np.zeros(0, np.int64),
                    COARSE_COL=np.zeros(o.shape[1], np.bool_), LAST_DC=np.zeros((1, 1)))
    d, n = o.shape
    cols = np.asarray(cb.symbol_indices, dtype=np.int64)
    fine = np.ones(n, np.bool_)
    fine[cols] = False
    fcols = np.flatnonzero(fine)
    oe, ce, re_ = (np.asarray(x, np.bool_) for x in (cb.open_eligible, cb.close_eligible, cb.range_eligible))
    ok_open, ok_close, ok_period = valid.copy(), valid.copy(), valid.copy()
    ok_open[:, cols] = oe
    ok_close[:, cols] = ce
    ok_period[:, cols] = np.asarray(cb.period_complete, np.bool_)
    pho, phc, pxo, pxh, pxl, pxc = o.copy(), c.copy(), o.copy(), h.copy(), l.copy(), c.copy()
    pho[:, cols] = np.where(oe, cb.open_prices, np.nan)
    phc[:, cols] = np.where(ce, cb.close_prices, np.nan)
    pxh[:, cols] = np.where(re_, cb.high_prices, np.nan)
    pxl[:, cols] = np.where(re_, cb.low_prices, np.nan)
    fm = np.full(n, np.nan)
    cm = np.asarray(cb.initial_marks, np.float64).copy()
    events = np.asarray(cb.event_only_rows, np.bool_)
    # COARSE-7: each Daily-only symbol's last Daily close by row (its initial mark first)
    last_dc = np.full((d, n), np.nan)
    lc = np.asarray(cb.initial_marks, np.float64).copy()
    for t in range(d):
        lc = np.where(ce[t], np.asarray(cb.close_prices[t], np.float64), lc)
        last_dc[t, cols] = lc
    for t in range(d):
        fc = c[t, fcols]
        pub = np.isfinite(fc) & (fc > 0.0)
        fm[fcols[pub]] = fc[pub]
        if events[t]:
            pxo[t, fcols] = fm[fcols]
            pxc[t, fcols] = fm[fcols]
        cm = np.where(oe[t], cb.open_prices[t], cm)
        pxo[t, cols] = cm
        pxc[t, cols] = cm
        cm = np.where(ce[t], cb.close_prices[t], cm)
    pxc1 = pxc.copy()
    pxc1[:, cols] = np.where(ce, cb.close_prices, pxc[:, cols])
    xqc = c.copy()  # next-open exit levels: a coarse symbol qualifies on its published mark
    xqc[:, cols] = pxc1[:, cols]
    return dict(PHO=pho, PHC=phc, PXO=pxo, PXH=pxh, PXL=pxl, PXC=pxc, PXC1=pxc1, XQC=xqc, OK_OPEN=ok_open,
                OK_CLOSE=ok_close, OK_PERIOD=ok_period, COARSE=True, COARSE_J=cols, COARSE_COL=~fine,
                LAST_DC=last_dc)


def _categories(loc: dict[str, Any], s: int, n: int) -> dict[str, Any]:
    """Strategy and StatsGroup category caps, the legacy portfolio MaxSameCat and the
    dollar exposure groups (the loop's allocator inputs)."""
    on = bool(loc["has_category_caps"])
    catv = np.asarray(loc["category_values_packed"], np.float64)
    if on:
        # The allocator truncates and the reservation rounds; they agree on integers,
        # which is all the compiler produces.
        finite = catv[np.isfinite(catv)]
        _require(bool(np.all(finite == np.rint(finite)) and np.all(np.abs(finite) < 2.0 ** 62)),
                 "category values")
        _require(loc["state"].entry_category is not None, "category caps without entry categories")
    msc = int(loc["max_same_cat"])
    cat_ids = np.asarray(loc["cat_ids"], np.int64)
    _require(msc <= 0 or not (cat_ids < 0).any(), "negative symbol category")
    sg_msc = np.asarray(loc["stats_group_max_same_category"], np.int64)
    _require(sg_msc.shape == (np.asarray(loc["stats_group_members"]).shape[0],),
             "stats_group_max_same_category shape")
    eg_n = int(np.asarray(loc["exp_group_members"]).shape[0]) if loc["has_exp_groups"] else 0
    return dict(
        CAT_ON=on, CATV=catv if on else np.zeros((0, 0, 0)),
        CAT_MID=np.asarray(loc["category_matrix_ids"], np.int64),
        CAT_CAP=np.asarray(loc["category_caps"], np.int64), SG_MSC=sg_msc,
        MSC=msc, CAT_IDS=cat_ids, EG_N=eg_n,
        EG_MEM=(np.asarray(loc["exp_group_members"], np.bool_) if eg_n else np.zeros((1, s), np.bool_)),
        EG_CAP=(np.asarray(loc["exp_group_caps"], np.float64) if eg_n else np.full((1, 4), np.inf)),
    )


def _guards(loc: dict[str, Any], s: int, d: int, realtest: bool) -> dict[str, Any]:
    """Stripped SetupSkip NetExp guards: the RealTest allocator enforces them under weight
    caps, full RealTest compatibility or the library data block (the shared predicate
    ``realtest_allocator_enforces_setup_skip_exposure_guards``; the compiler strips them
    only then), against the cap the loop resolves at each candidate's setup row (an
    invalid cell falls back to the scalar option, with a warning)."""
    on = realtest and bool(loc["_setup_skip_exposure_guards_enforced"])
    out: dict[str, Any] = {"GUARD_WJ": -1}  # SSG-9: a portfolio cap names no symbol
    for side, name in (("L", "long"), ("S", "short")):
        guard = np.asarray(loc[f"_has_stripped_max{name}_guard"], np.bool_) & on
        scalar = float(loc[f"max_{name}_scalar"])
        vec = loc[f"max_{name}_vec_rt"]
        if vec is None:
            raw = np.full(d, scalar)
            bad = np.zeros(d, np.bool_)
        else:
            raw = np.asarray(vec, np.float64)
            _require(raw.shape == (d,), f"max{name}netexposure shape")
            bad = ~((raw >= 0.0) & (np.isfinite(raw) | np.isposinf(raw)))
        out.update({f"GUARD_{side}": guard, f"ANY_GUARD_{side}": bool(guard.any()),
                    f"GCAP_{side}": np.where(bad, scalar, raw), f"GBAD_{side}": bad,
                    f"GRAW_{side}": raw})
    return out


def _carry_flows(loc: dict[str, Any], d: int) -> dict[str, Any]:
    """Funding and the financing and balance interest models, as the loop resolved them."""
    fund = loc["funding_rate_mat"]
    fin = loc["financing_interest_policy"]
    bal = loc["balance_interest_policy"]
    for policy, basis in ((fin, "long_notional"), (bal, "borrowed_cash")):
        _require(policy is None or policy.margin_debit_basis == basis, "interest policy basis")
    return dict(
        FUND=fund is not None,
        FUND_M=np.ascontiguousarray(fund, dtype=np.float64) if fund is not None else np.zeros((0, 0)),
        ATTR_FUND=bool(loc["attribute_funding"]),
        FIN=fin is not None, FIN_PPY=float(fin.periods_per_year) if fin else 252.0,
        FIN_LONG=float(fin.margin_debit_rate_annual) if fin else 0.0,
        FIN_SHORT=float(fin.short_borrow_debit_rate_annual) if fin else 0.0,
        BAL=bal is not None, BAL_YEARS=np.ascontiguousarray(loc["balance_interest_years"], dtype=np.float64),
        # prior_close_balance_rates freezes the causal posting rates for both paths.
        BAL_CASH=np.ascontiguousarray(loc["balance_cash_rates"], dtype=np.float64),
        BAL_MARGIN=np.ascontiguousarray(loc["balance_margin_rates"], dtype=np.float64),
        BAL_BORROW=float(bal.short_borrow_debit_rate_annual) if bal else 0.0,
        BAL_PROCEEDS=float(bal.short_proceeds_credit_rate_annual) if bal else 0.0,
        CHARGE=np.ascontiguousarray(loc["test_period_charge_mask"], dtype=np.bool_),
    )


def _side2(loc: dict[str, Any]) -> dict[str, Any]:
    """The accounting audit's side 2 is independent only when the strategies' initial
    capitals cover the account (the loop's check, trackers excluded)."""
    inc = (~np.asarray(loc["tracker_mask"], np.bool_)).astype(np.float64)
    side2_init = float(np.nansum(np.asarray(loc["per_strat_init_arr"], np.float64) * inc))
    init = float(loc["init_capital"])
    return dict(SIDE2_INIT=side2_init,
                INIT_COVERED=abs(side2_init - init) <= 1e-6 * max(1.0, abs(init)))


def _lifecycle(loc: dict[str, Any], s: int, n: int) -> dict[str, Any]:
    """RT source lifecycle: carried marks on wholly missing bars and per-cell settlement rows.
    CARRY_FROM: the first row a symbol's wholly missing bar is valued at its last close
    (0 for every symbol with the lifecycle, else the first gap's or the row after an unknown
    ending, Q5/G4; D never). GAPS (3, k): each gap's first row, symbol and last row, by row (G4).
    STALE (2, k): row and symbol where a held position closes with data_ended, by row (1d)."""
    on = bool(loc["rt_source_lifecycle"])
    rows = loc["compiled_rt_settlement_rows"]
    settle = (np.asarray(rows, dtype=np.int64) if on and isinstance(rows, np.ndarray)
              else np.full((s, n), -1, np.int64))
    _require(settle.shape == (s, n), "settlement rows shape")
    carry_from = np.asarray(loc["carry_from_rows"], dtype=np.int64)
    _require(carry_from.shape == (n,), "carry rows shape")
    gaps = np.ascontiguousarray(loc["data_gap_table"], dtype=np.int64)
    _require(gaps.ndim == 2 and gaps.shape[0] == 3, "data gap table shape")
    stale = np.ascontiguousarray(loc["stale_close_rows"], dtype=np.int64)
    _require(stale.ndim == 2 and stale.shape[0] == 2, "stale close table shape")
    return dict(LIFECYCLE=on, SETTLE=settle, HAS_SETTLE=bool((settle >= 0).any()), CARRY_FROM=carry_from,
                GAPS=gaps, STALE=stale)


def _group_entry_rules(loc: dict[str, Any], s: int, d: int) -> dict[str, Any]:
    """StatsGroup MaxEntries rules in ascending group order, compiled against S.Positions."""
    rules = loc["group_entry_rules"] or {}
    members = np.asarray(loc["stats_group_members"], dtype=np.bool_)
    table = ExprTable({}, d, 0, {}, {}, np.zeros((0, s), np.bool_), s)
    gis, owners, codes_, consts_, mems = [], [], [], [], []
    for gi in sorted(rules):
        code, consts, _ = _compile(rules[gi], table, MODE_GROUP_RULE, f"StatsGroup {gi} MaxEntries")
        _require(not np.isin(code[0::2], (OP_POSSUM, OP_ORDERSUM, OP_EXTERN_SH)).any(),
                 f"StatsGroup {gi} MaxEntries aggregate")
        gis.append(int(gi))
        owners.append(int(np.flatnonzero(members[gi])[0]))
        codes_.append(code)
        consts_.append(consts)
        mems.append(members[gi])
    empty_code = [np.zeros(2, np.int64)]
    return dict(
        GE_N=len(gis), GE_GI=np.asarray(gis or [0], np.int64),
        GE_OWNER=np.asarray(owners or [0], np.int64),
        GE_MEM=np.asarray(mems, np.bool_) if mems else np.zeros((1, s), np.bool_),
        GE_CODE=_row_list(codes_ or empty_code), GE_CONST=_row_list(consts_ or [np.zeros(1)]),
    )


def _group_statistics(loc: dict[str, Any], table: ExprTable, s: int) -> dict[str, Any]:
    """The StatsGroups' own equity statistics and the statistics ring (driver.py rt_group_statistics,
    rt_stat_history): each Extern scope's group when the loop reads that group's statistics (a
    StatsGroup of more than one strategy, not a strategy's name), each group's non-tracker members,
    and the starting values read before the run's start."""
    members = loc["rt_group_members"]
    groups = loc["stats_group_index_by_name"]
    ext_group = []
    for name in table.scope_names:
        g = groups.get(name) if name != "combined" else None
        ext_group.append(int(g) if g is not None and name not in loc["strategy_index_by_name"] and members
                         and loc["rt_group_multi"][int(g)] else -1)
    grp_mem = np.zeros((len(members), s), np.bool_)
    for g, row in enumerate(members):
        grp_mem[g, list(row)] = True
    _require(np.asarray(loc["rt_group_statistics"]).shape == (11, len(members)), "group statistics shape")
    own, account, group = loc["rt_stat_initial"]
    return dict(EXT_GROUP=np.asarray(ext_group or [-1], np.int64), GRP_MEM=grp_mem,
                RT_LAG=bool(loc["rt_stat_lag_on"]), RT_INIT_S=np.array(own, np.float64),
                RT_INIT_A=np.array(account, np.float64), RT_INIT_G=np.array(group, np.float64))


def _compile(ast: Any, table: ExprTable, mode: int, label: str, *, setupsum: bool = False,
             trades: bool = False) -> tuple[np.ndarray, np.ndarray, bool]:
    try:
        return compile_expression(ast, table, mode, setupsum=setupsum, trades=trades)
    except Unsupported as exc:
        _require(False, f"{label} {exc}")
        return np.zeros(2, np.int64), np.zeros(1, np.float64), False


def _append_flat(target: tuple, si: int, flat: Any, ok: set[int], label: str) -> None:
    """Record one strategy's optional FlatExpr (flag and node arrays) for the kernel."""
    flags, ops_list, vals_list, ch_list, mids_list = target
    if flat is not None:
        ops = {int(op) for op in flat.node_ops}
        _require(ops <= ok, f"{label} ops {sorted(ops - ok)}")
        flags[si] = True
        ops_list.append(np.ascontiguousarray(flat.node_ops))
        vals_list.append(np.ascontiguousarray(flat.node_values))
        ch_list.append(np.ascontiguousarray(flat.node_children))
        mids_list.append(np.ascontiguousarray(flat.node_matrix_ids))
    else:
        ops_list.append(np.zeros(0, np.int8))
        vals_list.append(np.zeros(0, np.float64))
        ch_list.append(np.zeros((0, 2), np.int32))
        mids_list.append(np.zeros(0, np.int32))


def _readonly_program(P: Program) -> Program:
    fields = {}
    for name, value in zip(P._fields, P):
        if name in ("MATRIX_STACK", "ROW_MAPS"):
            fields[name] = value
        elif isinstance(value, typed.List):
            fields[name] = value
        else:
            fields[name] = _ro(value)
    return Program(**fields)


_KIND_CODE = {"": L.KIND_NONE, "market": L.KIND_MARKET, "limit": L.KIND_LIMIT,
              "stop": L.KIND_STOP, "eod": L.KIND_EOD, "end_of_data": L.KIND_END,
              "pyramid_trailing_stop": L.KIND_PYR_TRAIL, "rebalance_trim": L.KIND_REBAL_TRIM,
              "exit_drain": L.KIND_EXIT_DRAIN, "data_ended": L.KIND_DATA_END}


def init_state(P: Program, loc: dict[str, Any], *, trade_capacity: int = 0) -> L.State:
    """Copy the loop's state at its current point into the kernel's arrays."""
    state = loc["state"]
    s, n, d = P.S, P.N, P.D
    F = np.zeros((L.NF, s, n))
    I = np.zeros((L.NI, s, n), np.int64)
    pairs_f = (
        (L.F_SHARES, state.shares), (L.F_FILL, state.fill_price),
        (L.F_FILL_EXEC, state.fill_price_exec), (L.F_HI, state.high_since_entry),
        (L.F_LO, state.low_since_entry), (L.F_CHI, state.close_high_since_entry),
        (L.F_CLO, state.close_low_since_entry), (L.F_ENTRY_QTY, state.entry_fill_qty),
        (L.F_P_STOP, state.pend_entry_stop_px), (L.F_P_LIMIT, state.pend_entry_limit_px),
        (L.F_P_EXTRA, state.pend_entry_limit_extra), (L.F_P_SHARES, state.pend_entry_shares),
        (L.F_PX_QPCT, state.pend_next_open_exit_qty_pct),
        (L.F_P_QREF, loc["pending_qty_price_reference"]),
        (L.F_E_COMM, loc["entry_commission_open"]), (L.F_E_ALLOC, loc["entry_allocation_open"]),
        (L.F_E_FRAC_ALLOC, loc["entry_fraction_allocation_open"]),
        (L.F_E_QPX, loc["entry_qty_price_open"]), (L.F_E_RAW, loc["raw_entry_open"]),
        (L.F_LAST_PROFIT, loc["last_trade_profit"]), (L.F_LAST_BARS, loc["last_trade_bars_held"]),
        (L.F_SX_STOP_PX, loc["scheduled_exit_stop_px"]),
        (L.F_SX_LIMIT_PX, loc["scheduled_exit_limit_px"]),
        (L.F_SX_STOP_Q, loc["scheduled_exit_stop_qty_pct"]),
        (L.F_SX_LIMIT_Q, loc["scheduled_exit_limit_qty_pct"]),
        (L.F_TARGET_SH, loc["entry_target_shares"]),
    )
    for index, value in pairs_f:
        F[index] = value
    pairs_i = (
        (L.I_ACTIVE, state.active), (L.I_BARS_HELD, state.bars_held),
        (L.I_ENTRY_BAR, state.entry_bar_idx), (L.I_EXIT_NUM, state.exit_num),
        (L.I_PEND, state.pend_entry), (L.I_PEND_AGE, state.pend_entry_age),
        (L.I_P_EXIT, state.pend_next_open_exits), (L.I_P_PRIO, loc["pend_entry_priority"]),
        (L.I_P_OWNER_EXP, loc["pending_owner_expiry_row"]),
        (L.I_SX_STOP_KEY, loc["scheduled_exit_stop_owner_key"]),
        (L.I_SX_LIMIT_KEY, loc["scheduled_exit_limit_owner_key"]),
        (L.I_REDUCED, loc["entry_was_reduced"]), (L.I_EXITED, state.exited_this_bar),
        (L.I_WAS_ACTIVE, state.was_active_prev_close),
    )
    for index, value in pairs_i:
        I[index] = value
    I[L.I_LAST_TR] = -1
    I[L.I_E_KIND] = np.vectorize(lambda v: _KIND_CODE[str(v or "")], otypes=[np.int64])(
        loc["entry_kind_open"]) if loc["entry_kind_open"].size else 0
    SF = np.zeros((L.NSF, s))
    SF[L.SF_REALIZED] = loc["realized_pnl"]
    SF[L.SF_CUM_COMM] = loc["cum_commission_paid"]
    SF[L.SF_EQ_LIVE] = loc["strat_equity_live"]
    SF[L.SF_RT_STATS:L.SF_RT_STATS+11] = loc['rt_statistics']
    SF[L.SF_EQ_PEAK] = loc["strat_equity_peak"]
    SF[L.SF_PREV_CLOSE_EQ] = loc["prev_close_equity_strat"]
    SF[L.SF_PREV_WIN_PCT] = loc["prev_period_win_pct"]
    SF[L.SF_PREV_LOSS_PCT] = loc["prev_period_loss_pct"]
    SF[L.SF_PREV_WIN_PCT_ALLOC] = loc["prev_period_win_pct_alloc"]
    SF[L.SF_PREV_LOSS_PCT_ALLOC] = loc["prev_period_loss_pct_alloc"]
    SI = np.zeros((L.NSI, s), np.int64)
    SI[L.SI_DD_BARS] = loc["strat_drawdown_bars"]
    SI[L.SI_NEW_ENTRIES] = loc["new_entries_bar_strat"]
    SI[L.SI_LAST_BUDGET_OWNER] = loc["last_strategy_budget_owner"]
    SI[L.SI_PREV_ENTRIES] = loc["prev_period_entries"]
    SI[L.SI_PREV_EXITS] = loc["prev_period_exits"]
    SI[L.SI_PREV_WINS] = loc["prev_period_wins"]
    SI[L.SI_PREV_LOSSES] = loc["prev_period_losses"]
    A = np.zeros(L.NA)
    A[L.A_RT_STATS:L.A_RT_STATS+11] = loc['rt_account_statistics']
    A[L.A_CASH] = state.cash[0]
    A[L.A_PREV_CLOSE_EQ] = loc["prev_close_equity_portfolio"]
    for index, name in ((L.A_LONG_OPEN, "long_val_open"), (L.A_SHORT_OPEN, "short_val_open"),
                        (L.A_CORE_PNL, "core_pnl"), (L.A_NE_OPEN, "net_exp_open"),
                        (L.A_LE_OPEN, "long_exp_open"), (L.A_SE_OPEN, "short_exp_open"),
                        (L.A_GE_OPEN, "gross_exp_open"), (L.A_EQ_OPEN, "eq_open"),
                        (L.A_EQ_MTM, "eq_mtm"), (L.A_EQ_BASE, "eq_base_combined"),
                        (L.A_SS_EQ_MTM, "setupskip_eq_mtm"),
                        (L.A_SS_EQ_BASE, "setupskip_eq_base_combined")):
        A[index] = float(loc.get(name, 0.0) or 0.0)
    if loc.get("eq_base_strat") is not None:
        SF[L.SF_EQ_BASE] = loc["eq_base_strat"]
    if loc.get("setupskip_eq_base_strat") is not None:
        SF[L.SF_SS_EQ_BASE] = loc["setupskip_eq_base_strat"]
    SF[L.SF_CASH] = state.cash_strat if state.cash_strat is not None else np.nan
    SF[L.SF_TRK_CARRY] = loc["tracker_analytic_carry"]
    SF[L.SF_SCORE] = loc["_strat_scores"]
    A[L.A_BUDGET] = np.nan if loc.get("entry_budget_base_combined") is None else loc["entry_budget_base_combined"]
    SF[L.SF_BUDGET] = np.nan if loc.get("entry_budget_base_strat") is None else loc["entry_budget_base_strat"]
    AI = np.zeros(L.NAI, np.int64)
    AI[L.AI_NTRADES] = sum(len(records) for records in state.trades)
    AI[L.AI_NEW_ENTRIES] = loc["new_entries_bar"]
    AI[L.AI_LAST_TEST_OWNER] = loc["last_test_budget_owner"]
    AI[L.AI_ORDER_COUNTER] = loc["order_priority_counter"]
    AI[L.AI_SIDE2_WARNED] = int(bool(loc["_accounting_side2_degraded_warned"]))
    AI[L.AI_BLOCKED] = int(bool(loc["new_exposure_blocked"]))
    AI[L.AI_CAP_WARNED] = int(bool(loc["_cap_ruin_warned"][0]))
    AI[L.AI_LEV_WARNED] = int(bool(loc["_lev_bp_warned"][0]))
    A[L.A_LEDGER_MARK] = float(loc["_account_position_mark_value"])
    A[L.A_EXO] = float(loc["cum_exogenous_carry"])
    totals = state.ledger_component_totals or {}
    for k, name in enumerate(L.LCT_NAMES):
        A[L.A_LCT + k] = float(totals[name]) if name in totals else np.nan
        AI[L.AI_LCT_RANK + k] = list(totals).index(name) if name in totals else -1
    CB = np.zeros((4, max(P.G, 1)))
    if P.G:
        CB[L.CB_POS] = loc["stats_group_cap_position_counts"]
        CB[L.CB_NEW] = loc["stats_group_cap_new_counts"]
        CB[L.CB_LV] = loc["stats_group_cap_long_values"]
        CB[L.CB_SV] = loc["stats_group_cap_short_values"]
    groups = len(loc["group_entry_counts"])
    GE = np.zeros((2, max(groups, 1)))
    GE[L.GE_COUNT, :groups] = loc["group_entry_counts"]
    GE[L.GE_ALLOW, :groups] = loc["group_entry_allowances"]
    if state.entry_category is not None:
        I[L.I_ECAT] = state.entry_category
    I[L.I_LAT] = state.latent_entry
    I[L.I_LAT_AGE] = state.latent_entry_age
    I[L.I_LAT_SIG] = state.latent_signal_bar
    F[L.F_LAT_SH] = state.latent_entry_shares
    F[L.F_LAT_QREF] = state.latent_entry_qref
    I[L.I_PYR_LVL] = state.pyramid_level
    F[L.F_XDRAIN] = state.pend_exit_drain
    F[L.F_PYR_BEST] = state.pyramid_best_px
    F[L.F_ROLL_ACC] = loc["roll_accrued_open"]
    F[L.F_FUND_ACC] = loc["funding_accrued_open"]
    F[L.F_P_UNFILLED] = state.pend_entry_unfilled_qty
    if state.trade_mae is not None:
        F[L.F_MAE] = state.trade_mae
        F[L.F_MFE] = state.trade_mfe
    if state.maintenance_exit_pending is not None:
        I[L.I_MX_PEND] = state.maintenance_exit_pending
        I[L.I_MX_ATT] = state.maintenance_exit_attempts
    AI[L.AI_MX_TERM] = L.MX_TERM_NAMES.index(state.maintenance_terminal_status)
    AI[L.AI_MX_ANY] = int(I[L.I_MX_PEND].any())
    AI[L.AI_LIQ_WARNED] = int(bool(loc["_liq_warned"][0]))
    beta_counts = state.beta_constraint_counts or {}
    AI[L.AI_BETA_CON] = int(beta_counts.get("constrained_order_count", 0))
    AI[L.AI_BETA_MISS] = int(beta_counts.get("missing_beta_block_count", 0))
    counts = np.asarray(loc["cat_counts"], np.int64)
    CC = np.zeros(max(len(counts), 1), np.int64)
    CC[: len(counts)] = counts
    EG = np.zeros((2, max(P.EG_N, 1)))
    if P.EG_N:
        EG[0] = loc["exp_group_long_val"]
        EG[1] = loc["exp_group_short_val"]
    capacity = max(trade_capacity, 8 * s * n + 64)
    # a resumed run: the closed trades so far, in exit order, each slot linked to its last
    TR = np.zeros((int(AI[L.AI_NTRADES]) + capacity, L.NTR))
    _load_trades(state.trades, I, TR)
    HANDLED = np.zeros((3, s, n), np.bool_)
    for name, si, j in loc["stats_group_cap_handled"]:
        HANDLED[("main", "reentry", "release").index(name), si, j] = True
    ZM = np.zeros((3, s, n) if P.CAP_ON and P.QF_FLAG.any() else (0, 0, 0), np.bool_)
    if ZM.size:
        for phase, si, j in loc["stats_group_cap_zero_materialization"]:
            ZM[("main", "reentry", "release").index(phase), si, j] = True
    marks = loc["last_observed_close_marks"]
    # target mode: no dict key yet (prior targets, working orders, lots), an empty lot pool
    for plane in (L.I_TPRIOR_SEQ, L.I_TWORK_SEQ, L.I_LOT_SEQ, L.I_LOT_HEAD, L.I_LOT_TAIL):
        I[plane] = -1
    AI[L.AI_LOT_FREE] = -1
    pvc = loc["previous_valuation_close_prices"]
    logs = capacity if P.TGT_ON else 1
    tv_tr = np.zeros((TR.shape[0], 3)) if loc["has_trade_values"] or loc["has_trade_reason"] else np.empty((0, 3))
    if tv_tr.size:
        records = sorted(((int(r["exit_date"]), si, r) for si, rs in enumerate(state.trades) for r in rs), key=lambda item: item[0])
        for k, (_, _, record) in enumerate(records):
            tv_tr[k] = [record.get("reason_code", 0), record.get("value_in", 0), record.get("value_out", 0)]
    recording = loc["rts_output_capture"].get("result_recording", {})
    refusals = typed.List.empty_list(types.Tuple((types.int64, types.int64, types.int64,
                                                  types.int64, types.unicode_type, types.int64)))
    return L.State(
        PI=np.array(recording.get("position_income", np.empty((0, 2))), copy=True),
        PP=np.array(recording.get("position_profit", np.empty((0, 0, 2))), copy=True),
        FLOW=np.array(recording.get("external_flows", np.empty(0)), copy=True),
        SYM_BASE=np.array(recording.get("symbol_baseline", np.empty(0)), copy=True),
        SYM_INCOME=np.array(recording.get("symbol_income", np.empty(0)), copy=True),
        SYM_PROFIT=np.array(recording.get("symbol_profit", np.empty((0, 0))), copy=True),
        RF=refusals,
        DIV_REPORT=np.array(loc["rts_output_capture"].get("dividends", np.empty((0, 0))), copy=True),
        FCM=np.array(loc["futures_margin_units"], copy=True), FCH=np.array(loc["futures_margin_history"], copy=True),
        FCF=np.array(loc["free_cash_history"], copy=True), IH=np.array(loc["interest_history"], copy=True),
        RINV=np.array(loc["rt_investment"], copy=True),
        GRS=np.array(loc["rt_group_statistics"], np.float64, copy=True),
        RTH=np.array(loc["rt_stat_history"], np.float64, copy=True),
        RTHA=np.array(loc["rt_account_history"], np.float64, copy=True),
        RTHG=np.array(loc["rt_group_history"], np.float64, copy=True),
        RTHR=np.array(loc["rt_stat_history_rows"], np.int64, copy=True),
        PXS=np.array(state.prev_exit_stop, copy=True) if state.prev_exit_stop is not None else np.empty((0, 0)),
        PXL=np.array(state.prev_exit_limit, copy=True) if state.prev_exit_limit is not None else np.empty((0, 0)),
        PXS_ROW=np.array(state.prev_exit_stop_row, copy=True) if state.prev_exit_stop_row is not None else np.empty((0, 0), np.int64),
        PXL_ROW=np.array(state.prev_exit_limit_row, copy=True) if state.prev_exit_limit_row is not None else np.empty((0, 0), np.int64),
        TV_IN=np.array(loc["entry_trade_value_open"], copy=True), TV_TR=tv_tr,
        TV_REASON=np.array(loc["last_trade_reason"], copy=True),
        F=F, I=I, SF=SF, SI=SI, A=A, AI=AI, CB=CB, GE=GE, CC=CC, EG=EG,
        OF=np.array(loc["owner_fee_carry"], np.float64, copy=True),
        DVA=np.array(loc["dividend_accrued_open"], np.float64, copy=True),
        BN=np.array(loc["stats_group_cap_new_values"], np.float64, copy=True),
        BS=np.asarray([loc["stats_group_cap_session"]], np.int64) if P.BND_NEW else np.empty(0, np.int64),
        BY=np.array(loc["stats_group_cap_symbol_values"], np.float64, copy=True),
        BC=np.array(loc["stats_group_cap_category_values"], np.float64, copy=True),
        BF=np.array(loc["stats_group_cap_free_cash"], np.float64, copy=True), ZM=ZM,
        DVT=_dividend_trade_log(state.trades, TR.shape[0]) if P.DIV else np.empty((0, 1)),
        MK=(np.array(marks, dtype=np.float64, copy=True) if marks is not None else np.full(n, np.nan)),
        X_ANY=np.asarray(state.exited_any_this_bar, np.int64).copy(),
        EQ=np.array(state.equity_curves, dtype=np.float64, copy=True),
        NET=np.array(state.strategy_net_equity_curves, dtype=np.float64, copy=True),
        EXP=np.array(state.exposure_notional, dtype=np.float64, copy=True),
        TR=TR, WN=np.zeros((capacity, L.NW)), HANDLED=HANDLED,
        LG=np.zeros((capacity if P.LEDGER else 1, L.NLG)),
        MD=_empty_decisions(P.D), MA=np.zeros((capacity if P.MX_LOG else 1, L.NMA)),
        NCH=(np.stack([np.array(loc["next_close_equity_base_history"], dtype=np.float64, copy=True),
                       np.array(loc["next_close_cash_base_history"], dtype=np.float64, copy=True)])
             if P.NC_SCHED else np.full((2, 1, 1), np.nan)),
        BX=np.full((d if P.BETA else 1, 3), np.nan),
        PVC=(np.array(pvc, dtype=np.float64, copy=True) if pvc is not None else np.full(n, np.nan)),
        TD=np.zeros((max(logs // 8, 1), L.NTD)), TA=np.zeros((logs, L.NTA)), TF=np.zeros((logs, L.NTF)),
        TE=np.zeros((logs, L.NEP)), TS=np.zeros((max(logs // 8, 1), 1)), LOT=np.zeros((logs, L.NLT)),
    )


def _dividend_trade_log(trades: Any, capacity: int) -> np.ndarray:
    out = np.zeros((capacity, 1), dtype=np.float64)
    records = sorted(((int(r["exit_date"]), si, r) for si, rs in enumerate(trades) for r in rs), key=lambda item: item[0])
    for k, (_, _, record) in enumerate(records):
        out[k, 0] = record.get("dividends", 0.0)
    return out


def _load_trades(trades: Any, I: np.ndarray, TR: np.ndarray) -> None:
    """Write the loop's trade records into the kernel's trade log (the fields the kernel
    reads back) and link each slot to its last trade."""
    records = sorted(((int(r["exit_date"]), si, r) for si, rs in enumerate(trades) for r in rs),
                     key=lambda item: item[0])  # stable: each strategy keeps its own order
    for k, (_, si, r) in enumerate(records):
        row = TR[k]
        row[L.TR_SI], row[L.TR_ENTRY], row[L.TR_EXIT], row[L.TR_J] = si, r["entry_date"], r["exit_date"], r["symbol_idx"]
        for col, key in ((L.TR_ENTRY_PX, "entry_price"), (L.TR_EXIT_PX, "exit_price"),
                         (L.TR_RAW_ENTRY, "raw_entry_price"), (L.TR_RAW_EXIT, "raw_exit_price"),
                         (L.TR_SHARES, "shares"), (L.TR_SIDE, "side"), (L.TR_QTY_IN, "qty_in"),
                         (L.TR_QTY_OUT, "qty_out"), (L.TR_COMM, "commission"),
                         (L.TR_ENTRY_COMM, "entry_commission"), (L.TR_EXIT_COMM, "exit_commission"),
                         (L.TR_PNL, "pnl"), (L.TR_NET_PCT, "net_pct"), (L.TR_BARS, "bars"),
                         (L.TR_BASIS, "allocation_basis"), (L.TR_PV, "point_value")):
            row[col] = r[key]
        row[L.TR_ENTRY_KIND] = L.KIND_NAMES.index(r["entry_kind"])
        row[L.TR_EXIT_KIND] = L.KIND_NAMES.index(r["exit_kind"])
        row[L.TR_PARTIAL] = float(r["partial"])
        row[L.TR_HAS_FRACTION] = float("fraction" in r)
        row[L.TR_FRACTION] = r.get("fraction", np.nan)
        row[L.TR_REDUCED] = float(bool(r.get("reduced")))
        row[L.TR_TARGET_SH] = r.get("target_shares", np.nan)
        row[L.TR_ROLL] = r.get("roll_cost", 0.0)
        row[L.TR_FUND] = r.get("funding_accrual", 0.0)
        row[L.TR_MAE] = r.get("mae", np.nan)
        row[L.TR_MFE] = r.get("mfe", np.nan)
        I[L.I_LAST_TR, si, int(r["symbol_idx"])] = k


def _empty_decisions(d: int) -> np.ndarray:
    md = np.full((d, L.NMD), np.nan)
    md[:, L.MD_STATUS] = -1.0
    return md


def grow(St: L.State) -> L.State:
    """Double the logs and the lot pool (the kernel stops before a bar that could overflow)."""
    grown = {}
    for name in L.LOGS:
        old = getattr(St, name)
        new = np.zeros((2 * old.shape[0], old.shape[1]))
        new[: old.shape[0]] = old
        grown[name] = new
    St.AI[L.AI_STATUS] = L.ST_OK
    return St._replace(**grown)


def make_scratch(P: Program) -> Scratch:
    s, n = P.S, P.N
    sn = s * n
    return Scratch(
        marks=np.zeros(sn), longs=np.zeros(sn), shorts=np.zeros(sn), row=np.zeros(max(n, s)),
        rel=np.zeros((s, n), np.bool_), nxt=np.zeros(n, np.bool_), act=np.zeros(n, np.int64),
        open_pos=np.zeros(s, np.int64), open_pend=np.zeros(s, np.int64),
        eqs=np.zeros(s), pnls=np.zeros(s), cand=np.zeros((s, n), np.int64),
        cand_len=np.zeros(s, np.int64), cursor=np.zeros(s, np.int64), cscore=np.zeros(n),
        tmp=np.zeros(n, np.int64), sched=np.zeros((s, n), np.bool_), sched_sh=np.zeros((s, n)),
        sched_prio=np.zeros((s, n), np.int64), order=np.zeros((sn, 2), np.int64),
        po=np.zeros((s, n), np.bool_), pcat=np.zeros((s, n), np.bool_), slots=np.zeros(s, np.int64), sched_cnt=np.zeros(s, np.int64),
        taken=np.zeros(n, np.bool_), sgc=np.zeros((max(P.GS, 1), n), np.int64),
        cpx=np.zeros((s, n)), p_stop=np.zeros(sn), p_limit=np.zeros(sn), p_frozen=np.zeros(sn),
        p_has=np.zeros(sn, np.bool_), p_px=np.zeros(sn), p_kind=np.zeros(sn, np.int64),
        p_cls=np.zeros(sn, np.int64), q_src=np.zeros(2 * sn, np.int64),
        q_si=np.zeros(2 * sn, np.int64), q_j=np.zeros(2 * sn, np.int64), q_px=np.zeros(2 * sn),
        q_kind=np.zeros(2 * sn, np.int64), q_cls=np.zeros(2 * sn, np.int64),
        q_prio=np.zeros(2 * sn, np.int64), q_idx=np.zeros(2 * sn, np.int64), q_score=np.zeros(2 * sn),
        acnt=np.zeros(s), al=np.zeros(s), as_=np.zeros(s), pcnt=np.zeros(s), pval=np.zeros(s),
        buf_l=np.zeros(n), buf_s=np.zeros(n),
        vopen=np.zeros(n), vclose=np.zeros(n), carried=np.zeros(n, np.bool_),
        dc_n=np.zeros(3, np.int64), dc_si=np.zeros((3, sn), np.int64),
        dc_j=np.zeros((3, sn), np.int64), dc_prio=np.zeros((3, sn), np.int64),
        dc_sh=np.zeros((3, sn)), dc_union=np.zeros((s, n), np.bool_),
        p_key=np.zeros(sn), p_perm=np.zeros(sn, np.int64),
        al_sig=np.zeros((s, 1, n), np.bool_), al_score=np.zeros((s, 1, n)),
        al_skip=np.zeros((s, 1, n), np.bool_), al_univ=np.zeros((1, n), np.bool_),
        al_act=np.zeros((s, n), np.bool_), al_pend=np.zeros((s, n), np.bool_),
        al_exit=np.zeros((s, n), np.bool_), al_wap=np.zeros((s, n), np.bool_),
        al_pcnt=np.zeros(s, np.int64), al_ms=np.zeros(s, np.int64), al_trk=np.array(P.TRK, dtype=np.bool_),
        al_catv=np.zeros((s, 1, n) if P.CAT_ON else (0, 0, 0), np.int64),
        al_catc=np.array(P.CAT_CAP, np.int64), al_ecat=np.zeros((s, n), np.int64),
        al_gcat=np.array(P.SG_MSC, np.int64), ss_snap=np.zeros(8),
        tmp2=np.zeros((sn, 2), np.int64), xgs=np.zeros((s, n), np.int64), cnt=np.zeros((2, s), np.int64),
        dc_cnt=np.zeros((3, 2, s), np.int64), dc_cash=np.zeros(s), rt_sig=np.zeros((s, n), np.bool_),
        rt_score=np.zeros((s, n)), xbuf=np.zeros(max(sn, 1)), ss_outer=np.where(np.arange(16) == 14, np.nan, 0.0), ss_stack=np.zeros(256),  # 14: V_CAND_SH
        symq=np.zeros(n), symq_p=np.zeros(n), symbuf=np.zeros(max(s, 1)), ss_item=np.zeros(28),
        maxsetups=np.zeros(s, np.int64), p_drop=np.zeros(sn, np.bool_),
        cc=np.zeros((2, max(len(P.CAT_IDS) and int(P.CAT_IDS.max()) + 1, 1)), np.int64),
        egl=np.zeros(max(P.EG_N, 1)), egs=np.zeros(max(P.EG_N, 1)), lvrun=np.full(2, np.nan),
        pyr_eq=np.zeros(s), pyr_lv=np.zeros(s), ivals=np.zeros(4), icomp=np.zeros(4, np.int64),
        xcons=np.zeros(n), vcons=np.zeros(n), mx=np.zeros(sn), ft_cell=np.zeros((sn, 2), np.int64), ft_key=np.zeros(sn),
        sord=np.arange(s, dtype=np.int64), snap=np.zeros(7), bw=np.zeros((4, max(n, s, 1))), win=np.zeros(max(P.D, 1)),
        maxpos=np.zeros(s, np.int64), oo_own=np.zeros(s), pvn=np.zeros(s),
        pyr_xn=np.zeros((s, n) if P.PYR else (1, 1), np.int64),  # PYR-6: the bar's opening exit counts
        setup_mat=np.zeros((s, n) if P.SS_SETUPSUM else (1, 1), np.bool_),
        # the ThisClose release pass: dead orders, their shares, its candidate cells, on
        tc_dead=np.zeros((s, n) if P.DEFER else (1, 1), np.bool_),
        tc_sh=np.zeros((s, n) if P.DEFER else (1, 1)),
        tc_cand=np.zeros((s, n) if P.DEFER else (1, 1), np.bool_), tc_on=np.zeros(1, np.int64),
        tc_dropped=np.zeros(1, np.int64),  # E3: an entry order was dropped at creation this bar (zero shares, or it can neither fill nor rest)
        tc_bounded=np.zeros((3, s, n) if P.DEFER and (P.BND_SYM or P.BND_CAT or P.BND_CASH) else (0, 0, 0)),
        # Queued ThisClose admissions before the post-allocation QtyRound pass: shares, notional, cash.
        tc_reserved=np.zeros((3, s, n) if P.DEFER else (0, 0, 0)),
        al_detail=np.zeros((s, n, 2) if P.REFUSED else (0, 0, 2), np.int64),
        ref_cap=typed.List([""]), ref_owner=np.full(1, -1, np.int64),
        occ=np.zeros((s, n), np.int64), occ_n=np.zeros(s, np.int64), sp_pos=np.zeros(sn, np.int64),
        sp_c=np.zeros(sn, np.int64), sp_k=np.zeros(sn, np.int64), sp_pl=np.zeros(sn, np.int64), sp_ps=np.zeros(sn, np.int64),
        # Wave S: the bar's resting intrabar orders: stop, limit, stop ExitQty, limit ExitQty and the bar they
        # were set on, each when its order exists (_ib_levels); [0] of ib_at: the bar whose opening levels are set
        ib_lv=np.zeros((5, s, n)),
        ib_at=np.full(1, -1, np.int64),
        vexp=np.zeros(n),
        # A3: [0] buying-power long offset (open less decision-close), [1] early-exit equity delta, [2 + si] the
        # strategy's entry commissions of the bar (a separate account's capital budget)
        a3=np.zeros(2 + s),
        qnf=np.zeros((s, n), np.bool_),  # A3c: the cell's latest entry sizing read a NaN or infinite Quantity
        sched_reduced=np.zeros((s, n), np.bool_),
        **_target_scratch(P),
    )


def _target_scratch(P: Program) -> dict[str, np.ndarray]:
    """Target mode's per-boundary scratch (one element each without target strategies)."""
    s, n = (P.S, P.N) if P.TGT_ON else (1, 1)
    k = s * n
    f, i, b = np.float64, np.int64, np.bool_
    return dict(
        tvol=np.zeros(n), tg_due=np.zeros(s, i), tg_b=np.zeros(s, i), tg_inb=np.zeros(s, b), tg_px=np.zeros(n),
        tg_ref=np.zeros(n), tg_real=np.zeros(n), tg_eqs=np.zeros(max(P.S, 1)), tg_pnls=np.zeros(max(P.S, 1)),
        tg_alloc=np.zeros(s), tg_unit=np.zeros(s, i), tg_ss=np.zeros(s), tg_mpt=np.zeros(s, i),
        tg_nr=np.zeros(s, i), tg_raw=np.zeros((s, n)), tg_elig=np.zeros((s, n), b), tg_setup=np.zeros((s, n)),
        tg_pos=np.zeros((s, n)), tg_wk=np.zeros((s, n)), tg_won=np.zeros((s, n), b), tg_mq=np.zeros((3, n)),
        tg_mon=np.zeros((3, n), b), tg_mord=np.zeros((3, n), i), tg_mn=np.zeros(3, i),
        tg_cf=np.zeros((k, L.NCF)), tg_ci=np.zeros((k, L.NCI), i), tg_perm=np.zeros(k, i),
        tg_ptmp=np.zeros(k, i), tg_buf=np.zeros(max(n, s) + 1), tg_gcnt=np.zeros(n, i),
        tg_goff=np.zeros(n + 1, i), tg_gidx=np.zeros(k, i), tg_gord=np.zeros(n, i), tg_forced=np.zeros(n, b),
        tg_adm=np.zeros(s, i), tg_resid=np.zeros(5), tg_met=np.zeros((2, 4)), tg_planned=np.zeros((s, n), b),
        tg_ea=np.zeros((k, 4), i), tg_ef=np.zeros((k, 4), f), tg_wseq=np.zeros(k, i), tg_wkey=np.zeros((k, 2), i),
        tg_eon=np.zeros(n, b), tg_eord=np.zeros(n, i), tg_enet=np.zeros(n), tg_ex=np.zeros(n),
        tg_ecomm=np.zeros(n), tg_ebasis=np.zeros(n), tg_ereason=np.zeros(n, i), tg_ehead=np.zeros(n, i),
        tg_etail=np.zeros(n, i), tg_ecnt=np.zeros(n, i), tg_pq=np.zeros(n), tg_xon=np.zeros(n, b),
        tg_xord=np.zeros(n, i), tg_xq=np.zeros(n), tg_xc=np.zeros(n), tg_vl=np.zeros(n), tg_vs=np.zeros(n),
        tg_tfr=np.zeros(5), tg_cb=np.zeros((4, max(P.G, 1))), tg_caps=np.zeros(6),
        tg_held=np.zeros(n, b),
        # Target-Prior-Close-1: the previous close's book (signed shares, account cash, each strategy's cash), taken at
        # bar start; a NextOpen or NextClose decision sizes from it
        tg_snap_sh=np.zeros((s, n)), tg_snap_cash=np.zeros(1), tg_snap_sc=np.zeros(s),
    )


def trades(P: Program, St: L.State, loc: dict[str, Any], first: int = 0) -> list[list[dict[str, Any]]]:
    """Rebuild the loop's trade dicts (same keys, same order) from row ``first`` on."""
    portfolio = loc["portfolio"]
    starts = getattr(portfolio, "execution_bar_starts", None)
    ends = getattr(portfolio, "execution_bar_ends", None)
    out: list[list[dict[str, Any]]] = [[] for _ in range(P.S)]
    for trade_index, row in enumerate(St.TR[first: int(St.AI[L.AI_NTRADES])], start=first):
        si = int(row[L.TR_SI])
        entry_t = int(row[L.TR_ENTRY])
        exit_t = int(row[L.TR_EXIT])
        record = {
            "entry_date": entry_t, "exit_date": exit_t, "symbol_idx": int(row[L.TR_J]),
            "entry_price": float(row[L.TR_ENTRY_PX]), "exit_price": float(row[L.TR_EXIT_PX]),
            "raw_entry_price": float(row[L.TR_RAW_ENTRY]), "raw_exit_price": float(row[L.TR_RAW_EXIT]),
            "shares": float(row[L.TR_SHARES]), "side": int(row[L.TR_SIDE]),
            "qty_in": float(row[L.TR_QTY_IN]), "qty_out": float(row[L.TR_QTY_OUT]),
            "entry_kind": L.KIND_NAMES[int(row[L.TR_ENTRY_KIND])],
            "exit_kind": L.KIND_NAMES[int(row[L.TR_EXIT_KIND])],
            "commission": float(row[L.TR_COMM]), "entry_commission": float(row[L.TR_ENTRY_COMM]),
            "exit_commission": float(row[L.TR_EXIT_COMM]), "pnl": float(row[L.TR_PNL]),
            "net_pct": float(row[L.TR_NET_PCT]), "bars": float(row[L.TR_BARS]),
            "allocation_basis": float(row[L.TR_BASIS]), "partial": bool(row[L.TR_PARTIAL]),
            "point_value": float(row[L.TR_PV]),
        }
        if P.COARSE:
            exit_kind = int(row[L.TR_EXIT_KIND])
            _coarse_timing(record, loc["coarse_bindings"], int(row[L.TR_J]), entry_t, exit_t, exit_kind,
                           P.ENTRY_TIME[si] in (L.ET_THIS_CLOSE, L.ET_NEXT_CLOSE),
                           bool(row[L.TR_OPEN_PHASE] or exit_kind == L.KIND_MAINT
                                or (exit_kind == L.KIND_MARKET and P.XRULE_T[si] == L.ET_NEXT_OPEN)))
        if P.HAS_EXEC_SRC[si] and entry_t >= 0:
            if (P.ENTRY_TIME[si] in (L.ET_THIS_CLOSE, L.ET_NEXT_CLOSE) and ends is not None
                    and entry_t < len(ends)):
                record["entry_timestamp"] = ends[entry_t]
            elif starts is not None and entry_t < len(starts):
                record["entry_timestamp"] = starts[entry_t]
            exit_kind = int(row[L.TR_EXIT_KIND])
            if (row[L.TR_OPEN_PHASE] or exit_kind == L.KIND_MAINT
                    or (exit_kind == L.KIND_MARKET and P.XRULE_T[si] == L.ET_NEXT_OPEN)) \
                    and starts is not None and exit_t < len(starts):
                record["exit_timestamp"] = starts[exit_t]
            elif ends is not None and exit_t < len(ends):
                record["exit_timestamp"] = ends[exit_t]
        if P.DIV:
            record["dividends"] = float(St.DVT[trade_index, 0])
        if P.ATTR_FUND:
            record["funding_accrual"] = float(row[L.TR_FUND])
            record["pnl_incl_funding"] = float(row[L.TR_PNL] + row[L.TR_FUND])
        if P.ATTR_ROLL:
            record["roll_cost"] = float(row[L.TR_ROLL])
            authored = bool(P.ROLL_FORMULA.size and P.ROLL_FORMULA[si])
            record["pnl_incl_roll"] = float(row[L.TR_PNL] if authored else row[L.TR_PNL] + row[L.TR_ROLL])
            if authored:
                record["roll_costs"] = -float(row[L.TR_ROLL])
        if row[L.TR_HAS_FRACTION]:
            record["fraction"] = float(row[L.TR_FRACTION])
        if P.TRK[si]:
            record["tracker"] = True
        if row[L.TR_REDUCED]:
            record["reduced"] = True
            record["target_shares"] = float(row[L.TR_TARGET_SH])
            record["actual_shares"] = float(row[L.TR_SHARES])
        if P.EXC:
            record["mae"] = float(row[L.TR_MAE])
            record["mfe"] = float(row[L.TR_MFE])
        if St.TV_IN.size:
            record["value_in"] = float(St.TV_TR[trade_index, 1])
            record["value_out"] = float(St.TV_TR[trade_index, 2])
        if loc["has_trade_reason"]:
            record["reason_code"] = int(St.TV_TR[trade_index, 0])
        out[si].append(record)
    return out


# handler code -> (handler, fallback, expression attribute or literal, exception, message kind)
_COST_HANDLERS = {
    L.H_STRAT_SCORE: ("strategy_score_eval", "fallback_to_zero_strategy_score", "attr:strategy_score",
                      "NonFiniteResult", "value"),
    L.H_SLIP_EXPR: ("slippage_eval", "fallback_to_default_slippage_path", "attr:slippage",
                    "NonFiniteResult", "value"),
    L.H_COMM_EXPR: ("commission_formula_eval", "fallback_to_scalar_commission", "commission",
                    "NonFiniteResult", "value"),
    L.H_COMM_SUM_EXPR: ("commission_formula_eval", "treat_term_as_zero",
                        "commission lifetime Sum", "NonFiniteResult", "value"),
    L.H_COMM_SUM_ROWS: ("commission_formula_eval", "sum_available_rows",
                        "commission lifetime Sum", "MissingStrategyRows", "rows"),
    L.H_ENTRY_SKIP: ("entry_skip_eval", "skip_entry_fail_closed", "attr:entry_skip",
                     "NonFiniteResult", "value"),
    L.H_MAX_SETUPS: ("max_setups_eval", "fallback_to_default_max_setups", "attr:max_setups",
                     "NonFiniteResult", "value"),
    L.H_QTY_EXPR: ("quantity_eval", "fallback_to_zero_quantity", "attr:quantity_expr",
                   "NonFiniteResult", "value"),
    L.H_QTY_FINAL: ("qty_final_eval", "fallback_to_zero_qty", "attr:qty_final",
                    "NonFiniteResult", "value"),
    L.H_SETUP_SKIP: ("setup_skip_eval", "skip_entry_fail_closed", "attr:setup_skip",
                     "NonFiniteResult", "value"),
    L.H_EXIT_QTY: ("exit_qty_eval", "fallback_to_full_exit_qty", "attr:exit_qty",
                   "NonFiniteResult", "value"),
    L.H_EXIT_STOP_QTY: ("exit_qty_eval", "fallback_to_full_exit_qty", "attr:exit_stop_qty",
                        "NonFiniteResult", "value"),
    L.H_EXIT_LIMIT_QTY: ("exit_qty_eval", "fallback_to_full_exit_qty", "attr:exit_limit_qty",
                         "NonFiniteResult", "value"),
}
_GUARD_HANDLERS = {L.H_GUARD_CAP_LONG: "maxlongnetexposure", L.H_GUARD_CAP_SHORT: "maxshortnetexposure"}

_HANDLERS = {
    L.H_EXIT_STOP_LEVEL: ("exit_stop_level", "skip_exit_order", "exit_stop"),
    L.H_EXIT_LIMIT_LEVEL: ("exit_limit_level", "skip_exit_order", "exit_limit"),
    L.H_EXIT_STOP_EXPR: ("exit_stop_level", "skip_exit_order", "exit_stop"),
    L.H_EXIT_LIMIT_EXPR: ("exit_limit_level", "skip_exit_order", "exit_limit"),
    L.H_EXIT_RULE_EVAL: ("exit_rule_eval", "fallback_to_no_exit", "exit_rule"),
    L.H_HELD_CLOSE: ("held_position_nonfinite_close", "equity_falls_back_to_cash", None),
}


LEV_BP_MESSAGE = ("enable_leverage: non-positive buying power (equity<=0 or fully levered); blocking "
                  "new long entries until it recovers.")
SIDE2_DEGRADED_MESSAGE = (
    "accounting_audit side2 degraded: independent init+realized+unrealized "
    "reconstruction requires full per-strategy init coverage; "
    "cash+marks identity still runs."
)


def maintenance_decisions(P: Program, St: L.State) -> list[Any]:
    """Rebuild the MaintenanceDecisions the loop appends, one per bar with a decision."""
    out = []
    k = 0
    for t in np.flatnonzero(St.MD[:, L.MD_STATUS] >= 0):
        equity, requirement, status, count = St.MD[t]
        deficit = max(0.0, requirement - equity)
        status = L.MD_STATUS_NAMES[int(status)]
        actions = tuple(
            MaintenanceReductionAction(int(si), int(j), float(qty), float(qty) * P.MX_FM * P.MX_MF, 0.0)
            for si, j, qty in St.MA[k: k + int(count)])
        k += int(count)
        reasons = (("negative_equity",) if equity < 0.0 else ()) + (
            ("maintenance_deficit",) if deficit > 0.0 else ()) + (
            ("no_restoring_action",) if status == "unrestorable" else ())
        out.append(MaintenanceDecision(
            status=status, observed_at=int(t), equity=float(equity), requirement=float(requirement),
            deficit=deficit, ordering_policy="none" if P.MX_MODE == 0 else "relief_per_cost_desc",
            proposed_actions=actions,
            reason_codes=reasons))
    return out


def ledger_events(P: Program, St: L.State, loc: dict[str, Any]) -> list[Any]:
    """The account ledger events the loop would have appended since the core began, with
    the loop's sequence numbers, owners and timestamps."""
    from photontest.engine.driver_accounting import AccountLedgerEvent, ledger_source_text

    first = int(loc["_account_event_sequence"])
    out = []
    for k, row in enumerate(St.LG[: int(St.AI[L.AI_NLEDGER])]):
        bar, comp = int(row[L.LG_BAR]), L.LEDGER_COMPONENTS[int(row[L.LG_COMP])]
        si, j = int(row[L.LG_SI]), int(row[L.LG_J])
        owner = "portfolio" if si < 0 else (f"strategy:{si}" if j < 0 else f"strategy:{si}:symbol:{j}")
        source = ""
        if comp == "roll_cost" and loc["roll_event_id_matrix"] is not None:
            source = ledger_source_text(loc["roll_event_id_matrix"][bar, j])
        out.append(AccountLedgerEvent(
            transition_id=(f"bar:{bar}:seq:{first + k + 1}:owner:{owner}:component:{comp}"
                           + (f":source:{source}" if source else "")),
            observed_at=loc["_account_event_time"](bar), component=comp,
            cash_delta=float(row[L.LG_CASH]), pnl_delta=float(row[L.LG_PNL]),
            position_mark_delta=float(row[L.LG_MARK]),
            cash_bucket="segregated_short_proceeds" if comp == "short_proceeds_interest_credit" else "free_cash",
        ))
    return out


def warnings(P: Program, St: L.State, loc: dict[str, Any]) -> list[dict[str, Any]]:
    """Rebuild the runtime-warning payloads the loop appends to state.runtime_warnings."""
    strategies = loc["portfolio"].strategies
    names = loc["runtime_strategy_names"]
    symbols = loc["runtime_symbols"]
    out = []
    for row in St.WN[: int(St.AI[L.AI_NWARN])]:
        si, j = int(row[L.W_SI]), int(row[L.W_J])
        value = float(row[L.W_VALUE])
        bar = int(row[L.W_BAR])
        code = int(row[L.W_HANDLER])
        if code == L.H_SIDE2_DEGRADED:
            out.append({"python_warning": SIDE2_DEGRADED_MESSAGE})
            continue
        if code == L.H_CAP_RUIN:
            out.append({"python_warning": "capital_sizing_equity_nonpositive"})
            continue
        if code == L.H_LEV_BP:
            out.append({"python_warning": LEV_BP_MESSAGE})
            continue
        if code == L.H_DATA_GAP:  # G4
            out.append(data_gap_warning(symbols[j] if 0 <= j < len(symbols) else f"SYM{j}", bar, int(value),
                                        getattr(loc["portfolio"], "bar_dates", None)))
            continue
        if code == L.H_TGT_PRICE:
            drow = St.TD[int(value)]
            held = St.TS[int(drow[L.TD_H0]): int(drow[L.TD_H0]) + int(drow[L.TD_HN]), 0]
            out.append({
                "stage": "runtime", "handler": "target_reference_price", "strategy": None, "symbol": None,
                "bar": bar, "expression": None, "exception_type": "MissingReferencePrice",
                "fallback_action": "hold_symbols",
                "message": "no finite positive reference price; held " + ", ".join(
                    str(loc["target_symbol_names"][int(j)]) for j in held),
            })
            continue
        if code == L.H_TGT_PLAN:
            drow = St.TD[int(value)]
            es, ej = int(drow[L.TD_ES]), int(drow[L.TD_EJ])
            out.append({
                "stage": "runtime", "handler": "target_plan",
                "strategy": names[si] if 0 <= si < len(names) else None, "symbol": None,
                "bar": bar, "expression": None, "exception_type": "TargetPlanningError",
                "fallback_action": "skip_target_boundary",
                "message": f"{L.TB_NAMES[int(drow[L.TD_BND])]} boundary: " + _TGE_MESSAGES[int(drow[L.TD_ERR])](
                    str(strategies[es].name) if es >= 0 else None, list(loc["target_symbol_names"]), ej),
            })
            continue
        if code == L.H_MAINT:
            contracts = float(St.A[L.A_LIQ_CONTRACTS])
            requirement = contracts * P.MX_FM * P.MX_MF
            mode = loc["_maint_action_mode"].replace("_", "-")
            out.append({
                "stage": "runtime", "handler": "futures_margin_maintenance", "strategy": None,
                "symbol": None, "bar": bar, "expression": "futures_margin",
                "exception_type": "LiquidationRisk", "fallback_action": "liquidation_risk_warning",
                "message": f"equity {value:.2f} < maintenance margin {requirement:.2f} "
                           f"({contracts:.0f} contracts); liquidation risk ({mode}).",
            })
            continue
        if code in _GUARD_HANDLERS:
            name = _GUARD_HANDLERS[code]
            out.append({
                "stage": "runtime", "handler": "exposure_cap_value", "strategy": None,
                "symbol": symbols[0] if j == 0 else None, "bar": bar, "expression": name,
                "exception_type": "InvalidExposureCap",
                "fallback_action": "fallback_to_scalar_exposure_cap",
                "message": f"{name}[{bar}] resolved to invalid exposure cap ({value!r})",
            })
            continue
        if code in _COST_HANDLERS:
            handler, fallback, expr, exception, kind = _COST_HANDLERS[code]
            if expr.startswith("attr:"):
                attr = expr[5:]
                if code in (L.H_EXIT_STOP_QTY, L.H_EXIT_LIMIT_QTY) and getattr(
                    strategies[si], f"{attr}_ast", None
                ) is None:
                    attr = "exit_qty"
                expr = runtime_expression_text(strategies[si], attr)
            out.append({
                "stage": "runtime", "handler": handler,
                "strategy": names[si] if 0 <= si < len(names) else None,
                "symbol": (symbols[j] if 0 <= j < len(symbols)
                           else None if code == L.H_SETUP_SKIP else f"SYM{j}"),
                "bar": bar,
                "expression": str(expr) if expr not in (None, "") else None,
                "exception_type": exception, "fallback_action": fallback,
                "message": (f"expression evaluated to non-finite value ({value!r})" if kind == "value"
                            else "fewer completed strategy formula rows than expected"),
            })
            continue
        handler, fallback, attr = _HANDLERS[code]
        exception = "NonFiniteResult"
        expression = runtime_expression_text(strategies[si], attr) if attr else None
        if int(row[L.W_HANDLER]) in (L.H_EXIT_RULE_EVAL, L.H_EXIT_STOP_EXPR, L.H_EXIT_LIMIT_EXPR):
            message = f"expression evaluated to non-finite value ({value!r})"
        elif handler == "held_position_nonfinite_close":
            exception = "NonFiniteCloseViolation"
            message = (
                f"held position (strategy {si}, symbol index {j}) has a "
                f"non-finite/<=0 close ({value!r}) on its mark bar {bar}; its "
                f"mark cannot be valued and must not silently vanish from equity"
            )
        else:
            message = f"precomputed exit level is non-finite ({value!r})"
        out.append({
            "stage": "runtime", "handler": handler,
            "strategy": names[si] if 0 <= si < len(names) else None,
            "symbol": symbols[j] if 0 <= j < len(symbols) else f"SYM{j}",
            "bar": bar,
            "expression": str(expression) if expression not in (None, "") else None,
            "exception_type": exception, "fallback_action": fallback,
            "message": message,
        })
    return out


def _order_record(name: str, symbol: str, boundary: str, bar: int, adjustment_id: str, row: list) -> dict[str, Any]:
    """``_order_for_adjustment(request, adjustment).to_dict()`` for a planned adjustment row (a list of its TA
    values), plus its decision id and bar: the same keys, values and order, built directly (no order object)."""
    projected, delta = row[L.TA_PROJ], row[L.TA_APP]
    target = projected + delta
    if projected != 0 and target * projected >= 0 and abs(target) < abs(projected) or target == 0:
        side, intent = ("long" if projected > 0 else "short"), "exit_rule"
    else:
        side, intent = ("long" if delta > 0 else "short"), "entry"
    leg = _economic_leg(projected, target)
    session = str(bar)
    digest = hashlib.sha256(
        f"backtest:{name}:{symbol}:{intent}:{boundary}:{session}:target:{leg}".encode()).hexdigest()[:12]
    return {
        "intent_key": f"{name}:{symbol}:{intent}:{digest}", "symbol": symbol, "strategy_name": name, "side": side,
        "quantity": require_finite_number(abs(delta), "quantity", positive=True), "price_type": "market",
        "limit_price": None, "stop_price": None, "intent": intent, "execution_boundary": boundary,
        "session_id": session, "parent_intent_key": None, "setup_score": None, "bars_held": 0, "fill_price": None,
        "metadata": {"target_adjustment_id": adjustment_id, "target_projected_quantity": projected,
                     "target_quantity": row[L.TA_TGT], "target_approved_delta": delta,
                     "target_close_quantity": row[L.TA_CLOSE], "target_open_quantity": row[L.TA_OPEN],
                     "target_economic_leg": leg},
        "decision_id": f"bar:{bar}:{boundary}", "bar_index": bar,
    }


# planner error code -> message(strategy name, symbol names, symbol or metric index)
_TGE_MESSAGES = {
    L.TGE_NET_BOUNDS: lambda name, sym, j: "min_net_exposure cannot exceed max_net_exposure",
    L.TGE_TARGET: lambda name, sym, j: f"{name}/{sym[j]}: target must be finite, zero, or NaN",
    L.TGE_PRICE: lambda name, sym, j: f"{sym[j]}: price must be finite and positive",
    L.TGE_ALLOC: lambda name, sym, j: f"{name}: allocation must be finite and positive",
    L.TGE_SYMCAP: lambda name, sym, j: "max_symbol_exposure must be finite and nonnegative",
    L.TGE_CAP: lambda name, sym, j: f"max_{('long', 'short', 'gross')[j]}_exposure must be finite and nonnegative",
    L.TGE_REDUCTION: lambda name, sym, j: f"{sym[j]}: account cap could not preserve required reduction legs",
    L.TGE_SNAPSHOT: lambda name, sym, j: f"{sym[j]}: price is required for the account constraint snapshot",
    L.TGE_EQUITY: lambda name, sym, j: "target planning requires positive finite account equity",
}
_BOUND_NAMES = ("max_gross_exposure", "max_long_exposure", "max_short_exposure", "max_net_exposure",
                "min_net_exposure")


def target_records(P: Program, St: L.State, loc: dict[str, Any]) -> None:
    """Rebuild the loop's TargetState (empty when the core began) from the kernel's planes
    and logs: sides, lots, prior targets and working orders in their dict orders, then the
    decisions, adjustments with their contexts, orders, fills and episodes, with the loop's
    ids, hashes and messages. The log rows are read as Python lists (one ``tolist`` per row):
    numpy scalar reads per field would dominate a long run."""
    import json

    from photontest.engine.target_state import TargetLot, TargetTradeEpisode
    from photontest.engine.types import RT_GROUP_CAP_FIELDS
    from photontest.target_planning import TargetAdjustment, _stable_id

    ts = loc["state"].target_state
    strategies = loc["portfolio"].strategies
    names = [str(st.name) for st in strategies]
    symbols = list(loc["target_symbol_names"])
    policy = loc["opts"].get("target_policy")
    pv = loc["point_value"]
    point_values = ([float(x) for x in pv] if isinstance(pv, np.ndarray) else [float(pv)] * len(symbols))
    units = [str(st.qty_type) for st in strategies]
    I, F = St.I, St.F
    ts.sides[...] = np.where(P.TGT[:, None], I[L.I_TSIDE], 0).astype(ts.sides.dtype)

    def keys(plane: int) -> list[tuple[int, int]]:
        cells = np.argwhere(I[plane] >= 0)
        return [(int(si), int(j)) for si, j in sorted(cells.tolist(), key=lambda c: I[plane, c[0], c[1]])]

    ts.lots.clear()
    for si, j in keys(L.I_LOT_SEQ):
        lots, k = [], int(I[L.I_LOT_HEAD, si, j])
        while k >= 0:
            row = St.LOT[k]
            lots.append(TargetLot(side=int(row[L.LT_SIDE]), quantity=float(row[L.LT_Q]),
                                  formula_price=float(row[L.LT_FPX]), execution_price=float(row[L.LT_XPX]),
                                  opened_bar=int(row[L.LT_BAR]), entry_commission=float(row[L.LT_COMM]),
                                  dividends=float(row[L.LT_DIV])))
            k = int(row[L.LT_NEXT])
        ts.lots[(si, j)] = lots
    ts.prior_targets.clear()
    ts.prior_targets.update({key: float(F[L.F_TPRIOR][key]) for key in keys(L.I_TPRIOR_SEQ)})
    ts.working_orders.clear()
    ts.working_orders.update({key: float(F[L.F_TWORK][key]) for key in keys(L.I_TWORK_SEQ)})

    TD = St.TD[: int(St.AI[L.AI_NTD])].tolist()
    TS = St.TS[:, 0].tolist()
    TA = St.TA[: int(St.AI[L.AI_NTA])]
    # each decision's bar, boundary and id, read by its adjustments and fills
    bars = [int(row[L.TD_BAR]) for row in TD]
    boundaries = [L.TB_NAMES[int(row[L.TD_BND])] for row in TD]
    decision_ids = [f"bar:{bar}:{boundary}" for bar, boundary in zip(bars, boundaries)]

    decisions = []
    for k, row in enumerate(TD):
        bar, boundary = bars[k], boundaries[k]
        due = [int(x) for x in TS[int(row[L.TD_S0]): int(row[L.TD_S0]) + int(row[L.TD_SN])]]
        record: dict[str, Any] = {
            "decision_id": decision_ids[k], "bar_index": bar, "execution_boundary": boundary,
            "strategy_count": len(due), "strategy_names": [names[si] for si in due],
        }
        if row[L.TD_STATUS]:
            es, ej = int(row[L.TD_ES]), int(row[L.TD_EJ])
            equity = int(row[L.TD_ERR]) == L.TGE_EQUITY  # TGT-6: the loop's ValueError record
            record.update(status="error", error_type="ValueError" if equity else "TargetPlanningError",
                          error=_TGE_MESSAGES[int(row[L.TD_ERR])](names[es] if es >= 0 else None, symbols, ej),
                          adjustment_count=0, order_count=0)
        else:
            diagnostics: dict[str, Any] = {"adjustment_count": int(row[L.TD_NADJ]),
                                           "order_count": int(row[L.TD_NORD])}
            residuals = {_BOUND_NAMES[b]: float(row[L.TD_R0 + b]) for b in range(5)
                         if row[L.TD_R0 + b] == row[L.TD_R0 + b]}
            if residuals:
                diagnostics["infeasible_reasons"] = ("infeasible_raw_exposure_bounds",)
                diagnostics["raw_exposure_residuals"] = residuals
            held = TS[int(row[L.TD_H0]): int(row[L.TD_H0]) + int(row[L.TD_HN])]
            if len(held):
                diagnostics["unpriced_symbols"] = tuple(symbols[int(j)] for j in held)
            record.update(adjustment_count=int(row[L.TD_NADJ]), order_count=int(row[L.TD_NORD]),
                          universe_count=len(symbols), suppression_count=int(row[L.TD_NSUP]), error_count=0,
                          status="planned", capital=float(row[L.TD_CAP]))
            decisions.append((record, diagnostics, int(row[L.TD_A0])))
            continue
        decisions.append((record, None, -1))

    # Each planned adjustment's id: target_planning._stable_id of its owner, decision, strategy, symbol, projected
    # and target, with the same JSON text (sorted keys, compact, float reprs) written directly.
    quoted_names = [json.dumps(name) for name in names]
    quoted_symbols = [json.dumps(symbol) for symbol in symbols]
    quoted_decisions = [json.dumps(decision) for decision in decision_ids]
    ids = []
    for dec, si, j, projected, target in zip(*(TA[:, c].tolist() for c in (L.TA_DEC, L.TA_SI, L.TA_J, L.TA_PROJ,
                                                                          L.TA_TGT))):
        dec, si, j = int(dec), int(si), int(j)
        if projected - projected != 0.0 or target - target != 0.0:  # not finite: _stable_id raises its error
            ids.append(_stable_id({"owner": "backtest", "decision": decision_ids[dec], "strategy": names[si],
                                   "symbol": symbols[j], "projected": projected, "target": target}))
            continue
        text = (f'{{"decision":{quoted_decisions[dec]},"owner":"backtest","projected":{projected!r},'
                f'"strategy":{quoted_names[si]},"symbol":{quoted_symbols[j]},"target":{target!r}}}')
        ids.append(hashlib.sha256(text.encode()).hexdigest()[:20])

    ts.decisions.clear()
    ts.orders.clear()
    for record, diagnostics, a0 in decisions:
        if diagnostics is not None:
            items = TA[a0: a0 + diagnostics["adjustment_count"]].tolist()
            record["target_set_hash"] = hashlib.sha256(json.dumps(
                [(names[int(row[L.TA_SI])], symbols[int(row[L.TA_J])], row[L.TA_TGT], row[L.TA_APP]) for row in items],
                separators=(",", ":")).encode()).hexdigest()[:20]
            record["diagnostics"] = diagnostics
            for k, row in enumerate(items, a0):
                if row[L.TA_APP] != 0:
                    ts.orders.append(_order_record(names[int(row[L.TA_SI])], symbols[int(row[L.TA_J])],
                                                   record["execution_boundary"], record["bar_index"], ids[k], row))
        ts.decisions.append(record)

    ts.adjustments.clear()
    ts.adjustment_context.clear()
    for k, row in enumerate(TA):
        if not row[L.TA_EXEC]:
            continue
        row = row.tolist()
        dec, si, j = int(row[L.TA_DEC]), int(row[L.TA_SI]), int(row[L.TA_J])
        projected, target, requested = row[L.TA_PROJ], row[L.TA_TGT], row[L.TA_REQ]
        approved, reason = row[L.TA_APP], L.R_NAMES[int(row[L.TA_REASON])]
        if row[L.TA_EREASON] or row[L.TA_EAPP] != approved:
            effective = TargetAdjustment(
                adjustment_id=ids[k], strategy_name=names[si], symbol=symbols[j], projected_quantity=projected,
                target_quantity=target, requested_delta=requested, approved_delta=row[L.TA_EAPP],
                close_quantity=row[L.TA_ECLOSE], open_quantity=0.0,
                reason=(reason if not row[L.TA_EREASON] else
                        "account_model:short_exposure" if int(row[L.TA_EREASON]) == L.R_NO_SHORT
                        else f"stats_group_cap:{RT_GROUP_CAP_FIELDS[int(row[L.TA_EREASON]) - 1]}"))
        else:
            effective = TargetAdjustment(
                adjustment_id=ids[k], strategy_name=names[si], symbol=symbols[j], projected_quantity=projected,
                target_quantity=target, requested_delta=requested, approved_delta=approved,
                close_quantity=row[L.TA_CLOSE], open_quantity=row[L.TA_OPEN], reason=reason)
        ts.adjustments.append(effective)
        capital = TD[dec][L.TD_CAP]
        after = projected + effective.approved_delta
        context: dict[str, Any] = {
            "decision_id": decision_ids[dec], "bar_index": bars[dec], "execution_boundary": boundaries[dec],
            "reference_price": row[L.TA_REF], "execution_price": row[L.TA_RAWPX], "point_value": point_values[j],
            "target_unit": units[si], "raw_target": row[L.TA_RAWT], "normalized_target_quantity": target,
            "allocation_basis": row[L.TA_ALLOC] or capital, "account_equity": capital,
            "actual_quantity": row[L.TA_ACT], "owned_working_remainder": row[L.TA_WORK],
            "constrained_target_quantity": after, "raw_delta": requested, "rounded_delta": approved,
            "status": ("suppressed" if effective.approved_delta == 0.0 and requested != 0.0 else "approved"),
            "policy": dict(policy or {}), "internal_quantity_before": row[L.TA_ACT],
            "internal_quantity_after": after, "broker_net_quantity_before": row[L.TA_BROKER],
            "broker_net_quantity_after": row[L.TA_BAFTER],
            "classification": (
                "suppressed" if effective.approved_delta == 0.0
                else "flatten" if effective.target_quantity == 0.0
                else "reverse" if effective.projected_quantity * effective.target_quantity < 0.0
                else "reduce" if abs(effective.target_quantity) < abs(effective.projected_quantity)
                else "increase"),
        }
        if row[L.TA_XR]:
            context["status"] = "constrained"
            context["execution_reason"] = L.XR_NAMES[int(row[L.TA_XR])]
        ts.adjustment_context[effective.adjustment_id] = context

    ts.fills.clear()
    for row in St.TF[: int(St.AI[L.AI_NTF])]:
        row = row.tolist()
        kind, bar, si, j = int(row[L.TF_KIND]), int(row[L.TF_BAR]), int(row[L.TF_SI]), int(row[L.TF_J])
        if kind == L.TFK_LIQ:
            exit_kind = L.KIND_NAMES[int(row[L.TF_XKIND])]
            ts.fills.append({
                "adjustment_id": None, "decision_id": f"liquidation:{bar}:{exit_kind}", "strategy_index": si,
                "strategy_name": names[si], "symbol_index": j, "symbol": str(symbols[j]), "bar_index": bar,
                "execution_boundary": exit_kind, "signed_quantity": row[L.TF_Q],
                "formula_price": row[L.TF_FPX], "execution_price": row[L.TF_XPX],
                "commission": row[L.TF_COMM], "point_value": point_values[j],
                "requested_quantity": row[L.TF_REQ], "remaining_quantity": 0.0,
                "closed_quantity": row[L.TF_CLOSED], "opened_quantity": row[L.TF_OPENED],
                "realized_pnl": row[L.TF_REAL],
            })
            continue
        dec = int(row[L.TF_DEC])
        boundary = boundaries[dec]
        decision = f"bar:{bar}:{boundary}"
        if kind == L.TFK_EXT:
            ts.fills.append({
                "adjustment_id": None, "decision_id": decision, "strategy_index": None,
                "strategy_name": "_broker_net", "symbol_index": j, "symbol": str(symbols[j]), "bar_index": bar,
                "execution_boundary": boundary, "signed_quantity": row[L.TF_Q],
                "external_signed_quantity": row[L.TF_Q], "formula_price": row[L.TF_FPX],
                "execution_price": row[L.TF_XPX], "commission": row[L.TF_COMM],
                "point_value": point_values[j], "record_type": "target_external_fill",
                "component_count": int(row[L.TF_NCOMP]),
            })
            continue
        adj = int(row[L.TF_ADJ])
        ts.fills.append({
            "adjustment_id": ids[adj] if adj >= 0 else f"working:{si}:{j}:{bar}",
            "decision_id": decision, "strategy_index": si, "strategy_name": names[si], "symbol_index": j,
            "symbol": str(symbols[j]), "bar_index": bar, "execution_boundary": boundary,
            "signed_quantity": row[L.TF_Q], "formula_price": row[L.TF_FPX],
            "execution_price": row[L.TF_XPX], "commission": row[L.TF_COMM], "point_value": point_values[j],
            "requested_quantity": row[L.TF_REQ], "remaining_quantity": row[L.TF_REM],
            "closed_quantity": row[L.TF_CLOSED], "opened_quantity": row[L.TF_OPENED],
            "realized_pnl": row[L.TF_REAL], "record_type": "target_attribution_fill",
            "external_signed_quantity": 0.0,
        })

    ts.episodes.clear()
    for row in St.TE[: int(St.AI[L.AI_NTE])]:
        row = row.tolist()
        ts.episodes.append(TargetTradeEpisode(
            strategy_index=int(row[L.EP_SI]), symbol_index=int(row[L.EP_J]), side=int(row[L.EP_SIDE]),
            quantity=row[L.EP_Q], entry_execution_price=row[L.EP_EPX], exit_execution_price=row[L.EP_XPX],
            opened_bar=int(row[L.EP_OBAR]), closed_bar=int(row[L.EP_CBAR]), gross_pnl=row[L.EP_GROSS],
            entry_commission=row[L.EP_ECOMM], exit_commission=row[L.EP_XCOMM], dividends=row[L.EP_DIV]))
