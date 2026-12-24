"""Subset-A bar kernel (plan section 12). The Python loop is the specification.

``run_bars(P, St, W, t0, t1)`` runs bars ``t0 <= t < t1`` of ``run_simulation``
for a subset-A program ``P`` (``program.Program``), mutating the carried state
``St`` (``layout.State``) in place with scratch ``W``. It returns a status code
(``layout.ST_*``); on anything but ``ST_OK`` the bar reached is in
``St.AI[AI_STATUS_BAR]``. Phase order, operation order and summation order
follow ``driver.py``; comments cite the loop phase names of SEMANTICS.md.
"""
from __future__ import annotations

import numpy as np
from numba import njit
from numba.extending import register_jitable

from photontest.engine.allocator import bounded_group_cap_headroom, cap_breached_above, cap_breached_below
from photontest.engine.driver_fill_math import ORDER_TICK_TOLERANCE, route_slippage_slot
from photontest.step_rounding import drop_dust, part_lots, round_to_step
register_jitable(route_slippage_slot)

from photontest.engine.target_execution import (
    symbol_point_value, point_value_term, point_value_is_vector, scaled_target_increase, target_fill_fits,
    target_fill_equity, target_value_cap_reason, target_net_floor_breached)

register_jitable(scaled_target_increase)
register_jitable(target_fill_fits)
register_jitable(target_fill_equity)
register_jitable(target_value_cap_reason)
register_jitable(target_net_floor_breached)

from photontest.engine.core.layout import (
    A_IB_NE, A_IB_LE, A_IB_SE, A_IB_GE,
    SF_RT_STATS, A_RT_STATS, I_LAST_TR, F_MAE, F_MFE, F_MAE_PREV, F_MFE_PREV, TR_MAE, TR_MFE, A_SS_EQ_BASE, SF_SS_EQ_BASE, A_LIQ_CONTRACTS, AI_LIQ_WARNED, AI_MX_ANY, AI_MX_TERM, AI_NMA, H_MAINT, I_MX_ATT, I_MX_PEND, KIND_MAINT,
    MA_J, MA_QTY, MA_SI, MD_ACTIONS, MD_EQ, MD_NACT, MD_REQ, MD_SATISFIED, MD_STATUS, MD_UNRESTORABLE,
    MD_WARN, MX_TERM_MAX_ATTEMPTS, MX_TERM_UNRESTORABLE,
    A_CASH, A_CORE_PNL, A_CTX_EQ, A_CTX_GE, A_CTX_LE, A_CTX_NE, A_CTX_SE, A_EQ_BASE,
    A_EQ_MTM, A_EQ_OPEN, A_GE_OPEN, A_LE_OPEN, A_LONG_OPEN, A_NE_OPEN, A_PREV_CLOSE_EQ,
    A_SE_OPEN, A_SHORT_OPEN, A_SS_EQ_MTM, H_COMM_EXPR, H_COMM_SUM_EXPR, H_COMM_SUM_ROWS,
    GE_ALLOW, GE_COUNT, SEL_SEQUENTIAL, SEL_TURNS, H_ENTRY_SKIP, H_MAX_SETUPS, H_SLIP_EXPR, SM_FIXED, SM_SQRT, VG_PASS, VG_POSITIVE,
    AI_EQ_ZERO, AI_LAST_TEST_OWNER, AI_NEW_ENTRIES, AI_ORDER_COUNTER, AI_SIDE2_WARNED, H_SIDE2_DEGRADED, AI_NTRADES, AI_NWARN, AI_STATUS, AI_STATUS_BAR,
    AI_STATUS_DETAIL, AI_BLOCKED, AI_CAP_WARNED, AI_LEV_WARNED, H_LEV_BP, A_BUDGET, SF_CASH, H_SETUP_SKIP, U_SETUP_SKIP_BATCH, SI_PREV_ENTRIES, SI_PREV_EXITS, SI_PREV_WINS, SI_PREV_LOSSES, SF_PREV_WIN_PCT, SF_PREV_LOSS_PCT, SF_PREV_WIN_PCT_ALLOC, SF_PREV_LOSS_PCT_ALLOC, QT_FRACTION, QT_MONEY, QT_PERCENT, QT_SHARES, A_LEDGER_MARK, AI_NLEDGER, LEDGER_FEE, LEDGER_MARK, LEDGER_PNL, LEDGER_PRINCIPAL, LG_BAR, LG_CASH, LG_COMP, LG_J, LG_MARK, LG_PNL, LG_SI, H_CAP_RUIN, H_GUARD_CAP_LONG, H_GUARD_CAP_SHORT, H_QTY_EXPR, H_QTY_FINAL, SF_BUDGET, AMB_NEITHER, AMB_STOP, AMB_TARGET, CB_LV, CB_NEW, CB_POS, CB_SV,
    CLS_CLOSE, CLS_INTRADAY, CLS_OPEN, ET_INTRADAY, ET_NEXT_CLOSE, ET_NEXT_OPEN, ET_NONE,
    ET_THIS_CLOSE, F_CHI, F_CHI_PREV, F_CLO, F_CLO_PREV, F_E_ALLOC, F_E_FRAC_ALLOC, F_E_COMM, F_E_QPX,
    F_E_RAW, F_E_OPX, F_ENTRY_QTY, F_FILL, F_FILL_EXEC, F_HI, F_HI_PREV, F_LAST_BARS,
    F_LAST_PROFIT, F_LO, F_LO_PREV, F_P_EXTRA, F_P_LIMIT, F_P_QREF, F_P_SHARES,
    F_P_STOP, F_PX_QPCT, F_SHARES, F_SX_LIMIT_PX, F_SX_LIMIT_Q, F_SX_STOP_PX,
    F_SX_STOP_Q, F_TARGET_SH, H_EXIT_LIMIT_EXPR, H_EXIT_LIMIT_LEVEL, H_EXIT_RULE_EVAL,
    H_EXIT_STOP_EXPR, H_EXIT_STOP_LEVEL, H_HELD_CLOSE, H_DATA_GAP, H_EXIT_QTY,
    I_ACTIVE, I_BARS_HELD, I_BH_PREV, I_E_KIND, I_ENTRY_BAR, I_EXIT_NUM, I_EXITED,
    I_P_EXIT, I_P_OWNER_EXP, I_P_PRIO, I_PEND, I_PEND_AGE, I_PEND_WAS, I_REDUCED,
    I_SX_LIMIT_KEY, I_SX_STOP_KEY, I_WAS_ACTIVE, I_ECAT, I_LAT, I_LAT_AGE, I_LAT_SIG, F_LAT_SH, F_LAT_QREF, I_PYR_LVL, F_PYR_BEST, KIND_PYR_TRAIL, KIND_REBAL_TRIM, KIND_EXIT_DRAIN, F_XDRAIN, F_P_UNFILLED, F_ROLL_ACC, SF_TRK_CARRY, A_EXO, LEDGER_ROLL, TR_ROLL, F_FUND_ACC, TR_FUND, A_LCT, AI_LCT_RANK, LEDGER_FUNDING, LEDGER_CASH_CREDIT, LEDGER_MARGIN_DEBIT, LEDGER_SHORT_BORROW, LEDGER_SHORT_PROCEEDS, LEDGER_DIV, LEDGER_EXT_FLOW, LEDGER_EXT_FEE, EG_L, EG_S, KIND_END, KIND_DATA_END, KIND_EOD, KIND_LIMIT,
    KIND_MARKET, KIND_NONE, KIND_STOP, NTR, NW, SF_CUM_COMM, SF_CUR_LOSS_PCT,
    SF_CUR_LOSS_PCT_ALLOC, SF_CUR_WIN_PCT, SF_CUR_WIN_PCT_ALLOC, SF_EQ_BASE, SF_EQ_LIVE,
    SF_EQ_PEAK, SF_PNL_OPEN, SF_PREV_CLOSE_EQ, SF_PREV_LOSS_PCT, SF_PREV_LOSS_PCT_ALLOC,
    SF_PREV_WIN_PCT, SF_PREV_WIN_PCT_ALLOC, SF_REALIZED, SI_CUR_ENTRIES, SI_CUR_EXITS,
    SI_CUR_LOSSES, SI_CUR_WINS, SI_DD_BARS, SI_LAST_BUDGET_OWNER, SI_NEW_ENTRIES,
    SI_PREV_ENTRIES, SI_PREV_EXITS, SI_PREV_LOSSES, SI_PREV_WINS, ST_AUDIT, ST_GROW,
    ST_NONFINITE_CLOSE, ST_OK, ST_UNSUPPORTED, ST_VALUE_ERROR, TR_BARS, TR_BASIS,
    TR_COMM, TR_ENTRY, TR_ENTRY_COMM, TR_ENTRY_KIND, TR_ENTRY_PX, TR_EXIT,
    TR_EXIT_COMM, TR_EXIT_KIND, TR_EXIT_PX, TR_FRACTION, TR_HAS_FRACTION, TR_J,
    TR_NET_PCT, TR_OPEN_PHASE, TR_PARTIAL, TR_PNL, TR_PV, TR_QTY_IN, TR_QTY_OUT,
    TR_RAW_ENTRY, TR_RAW_EXIT, TR_REDUCED, TR_SHARES, TR_SI, TR_SIDE, TR_TARGET_SH,
    U_NAN_SHARES, U_NC_SOURCE, U_WARN_FULL, W_BAR, W_HANDLER, W_J, W_SI, W_VALUE,
    SF_SCORE, H_STRAT_SCORE, AI_BETA_CON, AI_BETA_MISS, U_BETA_ZERO_EQ, BX_NET, BX_GROSS, BX_UNKNOWN,
)
from photontest.engine.core.layout import (
    AI_LOT_FREE, AI_LOT_LIVE, AI_LOT_TOP, AI_NTA, AI_NTADJ, AI_NTD, AI_NTE, AI_NTF, AI_NTORD, AI_NTS, AI_TSEQ,
    CF_CLOSE, CF_FAPP, CF_OPEN, CF_PROJ, CF_REQ, CF_TGT, CI_J, CI_REASON, CI_S, EP_CBAR, EP_ECOMM, EP_EPX,
    EP_DIV, EP_GROSS, EP_J, EP_OBAR, EP_Q, EP_SI, EP_SIDE, EP_XCOMM, EP_XPX, F_TPRIOR, F_TWORK, I_LOT_HEAD, I_LOT_N,
    I_LOT_SEQ, I_LOT_TAIL, I_TPRIOR_SEQ, I_TSIDE, I_TWORK_SEQ, LT_DIV, LT_BAR, LT_COMM, LT_FPX, LT_NEXT, LT_Q, LT_SIDE,
    LT_XPX, R_PLANNED, TB_NEXT_CLOSE, TA_ACT, TA_ALLOC, TA_APP, TA_BAFTER, TA_BROKER, TA_CLOSE, TA_DEC, TA_EAPP, TA_ECLOSE,
    TA_EOPEN, TA_EREASON, TA_EXEC, TA_J, TA_OPEN, TA_PROJ, TA_RAWPX, TA_RAWT, TA_REASON, TA_REF, TA_REQ, TA_SI,
    TA_TGT, TA_WORK, TA_XR, TB_NEXT_OPEN, TB_THIS_CLOSE, TD_A0, TD_BAR, TD_BND, TD_CAP, TD_EJ, TD_ERR, TD_ES,
    TD_NADJ, TD_NORD, TD_NSUP, TD_R0, TD_S0, TD_SN, TD_STATUS, TD_TRK, TF_ADJ, TF_BAR, TF_CLOSED, TF_COMM,
    TF_DEC, TF_FPX, TF_J, TF_KIND, TF_NCOMP, TF_OPENED, TF_Q, TF_REAL, TF_REM, TF_REQ, TF_SI, TF_XKIND, TF_XPX,
    TFK_ATTR, TFK_EXT, TFK_LIQ, TGE_EQUITY, TGE_NONE, TGE_UNSUP, U_PRICED_OUT, U_TARGET_LOTS, U_TARGET_PLAN, TD_H0, TD_HN, H_TGT_PRICE, H_TGT_PLAN, R_NO_SHORT,
)
from photontest.engine.core.target_plan import _eligibility, map_get, map_set, plan, pysum_map, settled_target
from photontest.engine.core.exprs import (
    OS_SCHED, OS_WORKING, OS_WORKING_OTHER, V_BARS_HELD, V_CAND_SH, V_CASH, V_EQUITY, V_FILL_PRICE, V_GROSSEXP,
    V_LONGEXP, V_NETEXP, V_ORDER_SRC, V_PENDCOUNT, V_POS_SHARES, V_POSCOUNT, V_SHORTEXP, entry_formula_bar,
    eq_base as _eq_base, eval_setup_skip, ss_eq_base, run as run_expr, strat_cash as _strat_cash,
    _scope_mark, split_r as _split_r,
)
from photontest.engine.core.layout import NATIVE_EXIT_REASON, NATIVE_ENTRY_SKIP_REASON
from photontest.engine.codes import (REJ_CAPACITY, REJ_MAX_SAME_SYMBOL, REJ_MAX_SAME_CATEGORY,
    REJ_EXTERN, REJ_SETUP_SKIP, REJ_OPPOSITE_HELD, REJ_SAME_BAR_REENTRY, REJ_HELD_PREV_CLOSE)
from photontest.engine.types import RT_BOUNDED_GROUP_CAP_FIELDS, RT_GROUP_CAP_FIELDS
from photontest.engine.core.numerics import (
    npsum_sparse,
    advance_realtest_statistics, flow_free_profit,
    apply_cost_bps, f32_bits, f64_bits, npsum, pymax, pymin, round_nearest,
)
from photontest.engine.allocator import (
    allocate_entries_global, allocate_entries_sequential, allocate_entries_turns,
)
from photontest.engine.exits import eval_flatexpr_scalar

NAN = np.nan
INF = np.inf


# ---------------------------------------------------------------------------
# Small readers
# ---------------------------------------------------------------------------


@njit(cache=True)
def _row_value(has, rows_list, b2r, si, t, j):
    """Compiled per-strategy row (ndarray or ScheduledRows): NaN when absent."""
    if not has[si]:
        return NAN
    r = b2r[si, t]
    if r < 0:
        return NAN
    return float(rows_list[si][r, j])


@njit(cache=True)
def _sig_bit(P, si, t, j):
    return (P.SIG[si, t, j >> 3] & (1 << (7 - (j & 7)))) != 0


@njit(cache=True)
def _signal(P, W, si, t, j):
    """The entry signal at (t, j): this bar's runtime setup value, else the compiled bit
    (a DailySetup gate is folded into both)."""
    if P.RTE[si]:
        return W.rt_sig[si, j]
    return _sig_bit(P, si, t, j)


@njit(cache=True)
def _sig_sparse(P, si):
    """A strategy whose every candidate has its compiled signal bit set: a static setup, or a
    runtime setup behind a static gate (whose clear-bit cells the runtime pass sets False).
    Its candidate scans visit only the set bits, in the dense scan's ascending symbol order."""
    return (not P.RTE[si]) or P.GATED[si]


@njit(cache=True)
def _reentry_ok(P, St, si, j):
    """The re-entry guard: a tracker re-enters only its own exited cells; a real
    strategy any symbol a real strategy exited this bar."""
    if P.TRK[si]:
        return St.I[I_EXITED, si, j] != 0
    return St.X_ANY[j] != 0


@njit(cache=True)
def _real_reentry_due(P, St, reentry):
    """A tracker re-entry pass also allocates real strategies only after a real exit
    this bar, the one trigger of the pass without trackers."""
    if not (reentry and P.HAS_TRK):
        return False
    for j in range(P.N):
        if St.X_ANY[j] != 0:
            return True
    return False


@njit(cache=True)
def _reentry_fillable(P, si, t, j):
    """Wave Q1: whether the re-entry pass can still use this entry (the loop's
    _reentry_fillable_mask): an execution at the close, or a price order that can rest. An
    opening or intrabar fill came before the exit that made the pass due."""
    et = P.ENTRY_TIME[si]
    if et == ET_THIS_CLOSE or et == ET_NEXT_CLOSE:
        return True
    stop, limit, zero_market = _entry_rows(P, si, t, j)
    if np.isfinite(stop) or np.isfinite(limit):
        return P.ALLOW_WO and (et == ET_NONE or et == ET_INTRADAY)
    if P.HAS_PRICE_ORDER[si] and not zero_market:
        return False
    return P.POM_CLOSE and et == ET_NONE


@njit(cache=True)
def _cand(P, St, W, si, t, j, reentry, real_due):
    """An allocation candidate. With a tracker present a tracker's re-entry candidates
    are its own exited cells; a real strategy keeps every signal when ``real_due``,
    as without trackers (the fill guard still limits it to exited symbols)."""
    if W.tc_on[0] != 0:  # the ThisClose release pass: its own cells only
        return W.tc_cand[si, j]
    if not _signal(P, W, si, t, j):
        return False
    if reentry and not _reentry_fillable(P, si, t, j):
        return False
    if not (reentry and P.HAS_TRK):
        return True
    if P.TRK[si]:
        return St.I[I_EXITED, si, j] != 0
    return real_due


@njit(cache=True)
def _score(P, W, si, t, j):
    if P.RTS[si]:
        return W.rt_score[si, j]
    r = P.SCORE_B2R[si, t]
    if r < 0:
        return -INF
    return float(P.SCORE_ROWS[si][r, j])


@njit(cache=True)
def _decision_due(P, si, row, j):
    if not P.HAS_DEC[si]:
        return True
    return P.DEC[si][row, j]


@njit(cache=True)
def _fail(St, t, status, detail):
    St.AI[AI_STATUS] = status
    St.AI[AI_STATUS_BAR] = t
    St.AI[AI_STATUS_DETAIL] = detail
    return status


@njit(cache=True)
def _pr_code(P, si, t, j, px):
    """Index of the PriceRound step in P.PR_TAB for (bar, symbol) and price px; -1 means no
    rounding. Kind 3 is RealTest's default TickSize: 0.01 at or above 1, 0.0001 below (D1)."""
    kind = P.PR_KIND[si]
    if kind == 0:
        return np.int64(-1)
    if kind == 1:
        return P.PR_SCODE[si]
    if kind == 3:
        return P.PR_DEF_HI if abs(px) >= 1.0 else P.PR_DEF_LO
    return np.int64(P.PR_CODE[si][t, j])


@njit(cache=True)
def _rt_round(P, St, t, si, j, px):
    """_round_realtest_trade_price with the strategy's PriceRound step at (t, j); a nonzero price
    never rounds to 0 (D1)."""
    c = _pr_code(P, si, t, j, px)
    if c < 0:
        return px
    r = round_nearest(px, P.PR_TAB[c], P.PR_TAB_SINT[c], P.PR_TAB_E[c])
    if r == 0.0 and px != 0.0:
        return px
    return r


@njit(cache=True)
def _ostep(P, px, side, is_stop):
    """round_order_price: the global directional step (stop against the side, limit in its
    favour); identity without a step."""
    step = P.PRS_GE1 if px >= 1.0 else P.PRS_LT1
    if step <= 0.0:
        return px
    q = px / step
    nearest = np.rint(q)
    if abs(q - nearest) <= ORDER_TICK_TOLERANCE * pymax(1.0, abs(q)):
        q = nearest
    if side > 0:
        return np.ceil(q) * step if is_stop else np.floor(q) * step
    return np.floor(q) * step if is_stop else np.ceil(q) * step


@njit(cache=True)
def _olevel(P, St, t, si, j, px, side, is_stop):
    """_round_order_level (PRS-1): the global step, then PriceRound."""
    return _rt_round(P, St, t, si, j, _ostep(P, px, side, is_stop))


@njit(cache=True)
def _warn(St, handler, si, j, t, value):
    k = St.AI[AI_NWARN]
    if k >= St.WN.shape[0]:  # the per-bar reserve ran out: leave the run to the loop
        _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_WARN_FULL))
        return False
    St.WN[k, W_HANDLER] = handler
    St.WN[k, W_SI] = si
    St.WN[k, W_J] = j
    St.WN[k, W_BAR] = t
    St.WN[k, W_VALUE] = value
    St.AI[AI_NWARN] = k + 1
    return True


# ---------------------------------------------------------------------------
# Valuation (driver_accounting.PositionValueSums and driver valuation helpers)
# ---------------------------------------------------------------------------


@njit(cache=True)
def _eside(P, St, i, j):
    """effective_side: a target slot's own side (0 when flat), else the strategy's side."""
    if P.TGT[i]:
        return float(St.I[I_TSIDE, i, j])
    return float(P.SIDE[i])


@njit(cache=True, inline="always")
def _pv(P, j):
    return symbol_point_value((P.PV, P.PV_BY_SYMBOL), j)


@njit(cache=True)
def _tgt_fill_marks_row(P, St, W, px, parts, i, m_n):
    """_fill_marks for a target strategy's row: each cell at the slot's own side."""
    pv = P.PV
    for j in range(P.N):
        m = (float(St.I[I_TSIDE, i, j]) * St.F[F_SHARES, i, j]) * float(px[j])
        if m != m:
            m = 0.0
        W.marks[m_n] = point_value_term(m, P.PV_BY_SYMBOL, j)
        if parts:
            v = m * _pv(P, j)
            W.longs[m_n] = v if v > 0.0 else 0.0
            W.shorts[m_n] = v if v < 0.0 else 0.0
        m_n += 1
    return m_n


@njit(cache=True)
def _fill_marks(P, St, W, px, parts, fixed, order_price=True):
    """Marks (and with ``parts`` the long/short position values) of the account's
    cells at the effective sides (``fixed``: the strategies' declared sides, the loop's
    first P15 long/short). Trackers are outside the account (E.4): every sum runs over
    the real rows only, compacted in row order as the loop's tracker-free arrays, so it
    groups as in the run without trackers. Returns (mark sum, cell count)."""
    F = St.F
    I = St.I
    S = P.S
    N = P.N
    pv = P.PV
    m_n = 0
    for i in range(S):
        if P.TRK[i]:
            continue
        if P.TGT[i] and not fixed:
            m_n = _tgt_fill_marks_row(P, St, W, px, parts, i, m_n)
            continue
        sd = float(P.SIDE[i])
        for j in range(N):
            m = (sd * F[F_SHARES, i, j]) * float(px[j])
            if m != m:
                m = 0.0
            W.marks[m_n] = point_value_term(m, P.PV_BY_SYMBOL, j)
            if parts:
                v = m * _pv(P, j)
                W.longs[m_n] = v if v > 0.0 else 0.0
                W.shorts[m_n] = v if v < 0.0 else 0.0
            m_n += 1
    ms = npsum(W.marks, m_n)
    if parts and order_price and P.ANY_ORDER_PRICE:
        cur = St.A[A_CASH] + ms * pv
        base = 0
        for i in range(S):
            if P.TRK[i]:
                continue
            row = base
            base += N
            if not P.ORDER_PRICE[i]:
                continue
            sd = float(P.SIDE[i])
            for j in range(N):
                if I[I_ACTIVE, i, j] == 0:
                    continue
                qp = F[F_E_QPX, i, j]
                al = F[F_E_ALLOC, i, j]
                if np.isfinite(qp) and qp > 0.0 and np.isfinite(al) and al > 0.0:
                    v = ((((sd * F[F_SHARES, i, j]) * qp) * _pv(P, j)) / al) * cur
                    W.longs[row + j] = v if v > 0.0 else 0.0
                    W.shorts[row + j] = v if v < 0.0 else 0.0
    return ms, m_n


@njit(cache=True)
def _mark_sums(P, St, W, px, parts, fixed, order_price=True):
    """The sums of _fill_marks's buffers: (marks, longs, shorts; 0.0 without ``parts``). With finite
    point values and no target rows only cells with a non-zero share count are visited: a zero
    count marks a signed zero (a NaN mark is stored 0.0) and adds 0.0 to both sides, and
    npsum_sparse keeps NumPy's pairwise tree over the dense positions, so the sums equal npsum of
    the dense buffers bit for bit."""
    if not P.PV_FINITE or P.TGT_ON:
        ms, n = _fill_marks(P, St, W, px, parts, fixed, order_price)
        if parts:
            return ms, npsum(W.longs, n), npsum(W.shorts, n)
        return ms, 0.0, 0.0
    F = St.F
    I = St.I
    N = P.N
    k = 0
    nm = 0
    nc = 0
    for i in range(P.S):
        if P.TRK[i]:
            continue
        sd = float(P.SIDE[i])
        for j in range(N):
            sh = F[F_SHARES, i, j]
            if sh == 0.0:
                k += 1
                continue
            m = (sd * sh) * float(px[j])
            if m != m:
                m = 0.0
            mark = point_value_term(m, P.PV_BY_SYMBOL, j)
            if mark != 0.0:
                W.sp_pos[nm] = k
                W.marks[nm] = mark
                nm += 1
            if parts:
                W.sp_c[nc] = i * N + j
                W.sp_k[nc] = k
                nc += 1
            k += 1
    ms = npsum_sparse(W.sp_pos, W.marks, nm, k)
    if not parts:
        return ms, 0.0, 0.0
    cur = St.A[A_CASH] + ms * P.PV
    nl = 0
    ns = 0
    for q in range(nc):
        c = W.sp_c[q]
        i = c // N
        j = c - i * N
        sd = float(P.SIDE[i])
        sh = F[F_SHARES, i, j]
        m = (sd * sh) * float(px[j])
        if m != m:
            m = 0.0
        v = m * _pv(P, j)
        if order_price and P.ANY_ORDER_PRICE and P.ORDER_PRICE[i] and I[I_ACTIVE, i, j] != 0:
            qp = F[F_E_QPX, i, j]
            al = F[F_E_ALLOC, i, j]
            if np.isfinite(qp) and qp > 0.0 and np.isfinite(al) and al > 0.0:
                v = ((((sd * sh) * qp) * _pv(P, j)) / al) * cur
        if v > 0.0:
            W.sp_pl[nl] = W.sp_k[q]
            W.longs[nl] = v
            nl += 1
        elif v < 0.0:
            W.sp_ps[ns] = W.sp_k[q]
            W.shorts[ns] = v
            ns += 1
    return ms, npsum_sparse(W.sp_pl, W.longs, nl, k), npsum_sparse(W.sp_ps, W.shorts, ns, k)


@njit(cache=True)
def _account_equity(P, St, W, px):
    ms, _, _ = _mark_sums(P, St, W, px, np.bool_(False), np.bool_(False))
    return St.A[A_CASH] + ms * P.PV


@njit(cache=True)
def _ledger(P, St, t, comp, cash, pnl, mark, si, j):
    """account_ledger_audit: one account event (the rows the loop's _record_account_event
    appends; the handoff turns them into AccountLedgerEvent)."""
    if P.PNL:
        if comp == LEDGER_EXT_FLOW:
            St.FLOW[t] += cash
        elif pnl != 0.0 and si >= 0 and j >= 0:
            if not (P.TGT[si] and (comp == LEDGER_FEE or comp == LEDGER_PNL)):
                side_index = 0 if _eside(P, St, si, j) > 0 else 1
                St.PI[si, side_index] += pnl
                if not P.TRK[si]:
                    St.SYM_INCOME[j] += pnl
    if not P.LEDGER:
        return
    k = St.AI[AI_NLEDGER]
    if k >= St.LG.shape[0]:  # the per-bar reserve ran out: leave the run to the loop
        _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_WARN_FULL))
        return
    St.LG[k, LG_BAR] = t
    St.LG[k, LG_COMP] = comp
    St.LG[k, LG_CASH] = cash
    St.LG[k, LG_PNL] = pnl
    St.LG[k, LG_MARK] = mark
    St.LG[k, LG_SI] = si
    St.LG[k, LG_J] = j
    St.AI[AI_NLEDGER] = k + 1


@njit(cache=True)
def _refuse(P, St, t, si, j, code, cap, owner=-2):
    """Compact report input, in decision order; owner -2 strategy, -1 account, >=0 group."""
    if P.REFUSED:
        St.RF.append((np.int64(t), np.int64(si), np.int64(j), np.int64(code), cap, np.int64(owner)))


@njit(cache=True)
def _fill_refuse(P, St, t, si, j, reason):
    account = reason in ("capital_sizing_equity_nonpositive", "maintenance_exposure_gate",
        "zero_volume", "volume_exhausted", "max_symbol_exposure", "exposure_cap",
        "max_invested", "max_long_invested", "max_short_invested", "min_free_cash",
        "max_new_entries", "max_same_cat", "exposure_group_cap", "leverage_buying_power_exhausted",
        "cash_exhausted")
    code = (REJ_CAPACITY if account or reason == "max_new_entries_per_strategy" else
            REJ_SAME_BAR_REENTRY if reason == "reentry_guard_blocked" else
            REJ_EXTERN if reason in ("not_in_universe", "out_of_universe_at_fill") else REJ_SETUP_SKIP)
    owner = -1 if account else -2
    if reason == "min_free_cash" and not P.SHARED:
        owner = -2
    _refuse(P, St, t, si, j, code, reason, owner)


@njit(cache=True)
def _zero_size_refuse(P, St, W, t, si, j, label):
    """A zero-share entry refusal (``label``). After a NaN or infinite Quantity (A3c, W.qnf) it is qty_nonfinite and
    always recorded: the result's nonfinite_quantity counts it even without include_refused_entries."""
    if W.qnf[si, j]:
        St.RF.append((np.int64(t), np.int64(si), np.int64(j), np.int64(REJ_SETUP_SKIP), "qty_nonfinite",
                      np.int64(-2)))
    elif label == "zero_sizing":
        _refuse(P, St, t, si, j, REJ_SETUP_SKIP, label)
    else:
        _fill_refuse(P, St, t, si, j, label)


@njit(cache=True)
def _eff_cap(P, v):
    """Capital sizing: the fixed capital, or the reference times the factor."""
    return P.CAP_FIXED if np.isfinite(P.CAP_FIXED) else v * P.CAP_FACTOR


@njit(cache=True)
def _eff_cap_strat(P, W, src, out):
    """Per-strategy capital: each reference times the factor, or the fixed capital
    shared in proportion to the references (zeros when their total is not positive).
    Real strategies share it over the real references only, as without trackers; a
    tracker keeps its share of the whole total. ``out`` may be ``src``."""
    if np.isfinite(P.CAP_FIXED):
        total = npsum(src, P.S)
        real_total = total
        if P.HAS_TRK:
            m = 0
            for i in range(P.S):
                if not P.TRK[i]:
                    W.row[m] = src[i]
                    m += 1
            real_total = npsum(W.row, m)
        for i in range(P.S):
            tot = total if P.TRK[i] else real_total
            out[i] = (P.CAP_FIXED * src[i]) / tot if tot > 0.0 else 0.0
    else:
        for i in range(P.S):
            out[i] = src[i] * P.CAP_FACTOR


@njit(cache=True)
def _cap_budget(P, St, W, si):
    """_active_entry_budget: the effective capital (times the leverage multiple) less the
    open long value (the RealTest allocator's running value under leverage); with separate
    accounts the strategy's capital less its own long marks at the open valuation prices and its
    entry commissions of the bar (W.a3[2 + si])."""
    if P.ALLOW_NEG_CASH:
        return INF
    # W.lvrun: the caller's committed long value and budget base, NaN when not given
    base = W.lvrun[1]
    if base != base:
        base = St.A[A_BUDGET] if P.SHARED else St.SF[SF_BUDGET, si]
    # A3: buying power keeps the open marks (W.a3[0]: the held longs' open less decision-close value)
    if W.lvrun[0] == W.lvrun[0]:
        return pymax(0.0, base * P.LEV_MULT - (W.lvrun[0] + W.a3[0]))
    if P.SHARED:
        return pymax(0.0, base * P.LEV_MULT - (St.A[A_LONG_OPEN] + W.a3[0]))
    for j in range(P.N):
        v = ((float(P.SIDE[si]) * St.F[F_SHARES, si, j]) * float(W.vopen[j])) * _pv(P, j)
        W.row[j] = v if v > 0.0 else 0.0
    return pymax(0.0, base * P.LEV_MULT - (npsum(W.row, P.N) + W.a3[2 + si]))


@njit(cache=True)
def _blocked(P, St, si):
    """new_exposure_blocked (capital sizing with equity at or below zero) or the maintenance
    gate (schedule mode: an exit queued or a terminal status); trackers are exempt."""
    return (St.AI[AI_BLOCKED] != 0 or (P.MX_SCHED and (St.AI[AI_MX_TERM] != 0 or St.AI[AI_MX_ANY] != 0))) \
        and not P.TRK[si]


@njit(cache=True)
def _opened_at_close(St, t, si, j):
    """The position's entry filled at this bar's close (only such a fill starts the closes since the entry at once): the
    bar's path came before it, so it touches none of its levels and is no high, low or excursion of it."""
    return St.I[I_ENTRY_BAR, si, j] == t and np.isfinite(St.F[F_CHI, si, j])


@njit(cache=True)
def _excursions(P, St, t):
    """track_excursions: each open trade's worst and best move from its execution fill to
    the bar's low/high, as a signed fraction (Python min/max: a NaN never replaces)."""
    F = St.F
    for si in range(P.S):
        side = float(P.SIDE[si])
        for j in range(P.N):
            if St.I[I_ACTIVE, si, j] == 0 or _opened_at_close(St, t, si, j):
                continue
            entry = F[F_FILL_EXEC, si, j]
            if entry <= 0.0:
                continue
            worst = P.PXL[t, j] if side > 0 else P.PXH[t, j]
            best = P.PXH[t, j] if side > 0 else P.PXL[t, j]
            pw = (worst / entry - 1.0) * side
            pb = (best / entry - 1.0) * side
            if pw < F[F_MAE, si, j]:
                F[F_MAE, si, j] = pw
            if pb > F[F_MFE, si, j]:
                F[F_MFE, si, j] = pb


@njit(cache=True)
def _mx_any(P, St):
    """AI_MX_ANY = any cell with a maintenance exit queued."""
    for si in range(P.S):
        for j in range(P.N):
            if St.I[I_MX_PEND, si, j] != 0:
                St.AI[AI_MX_ANY] = 1
                return
    St.AI[AI_MX_ANY] = 0


@njit(cache=True)
def _maint_exits(P, St, W, t):
    """Schedule mode, bar start: close the cells queued at the previous close at this bar's
    open, row-major. A cell whose open is not eligible waits without counting an attempt
    (G3: also past the symbol's last bar, which the engine cannot know is the last); a cell that reaches the attempt limit is given up on its own (MM-2), and the terminal
    status is set only when no queued cell is left."""
    if St.AI[AI_MX_TERM] != 0:
        return
    gave_up = False
    for si in range(P.S):
        for j in range(P.N):
            if St.I[I_MX_PEND, si, j] == 0:
                continue
            if St.I[I_ACTIVE, si, j] == 0:
                St.I[I_MX_PEND, si, j] = 0
                St.I[I_MX_ATT, si, j] = 0
                continue
            if not P.OK_OPEN[t, j]:  # waits (G3: past the symbol's data too, it may resume)
                continue
            attempts = St.I[I_MX_ATT, si, j]
            if attempts >= P.MX_MAX:
                St.I[I_MX_PEND, si, j] = 0
                gave_up = True
                continue
            St.I[I_MX_ATT, si, j] = attempts + 1
            _close(P, St, W, t, si, j, float(P.PHO[t, j]), np.int64(KIND_MAINT), np.bool_(True), 1.0,
                   np.bool_(False))
            if St.AI[AI_STATUS] != ST_OK:
                return
            if St.I[I_ACTIVE, si, j] == 0:
                St.I[I_MX_PEND, si, j] = 0
                St.I[I_MX_ATT, si, j] = 0
            elif St.I[I_MX_ATT, si, j] >= P.MX_MAX:
                St.I[I_MX_PEND, si, j] = 0
                gave_up = True
    _mx_any(P, St)
    if gave_up and St.AI[AI_MX_ANY] == 0:
        St.AI[AI_MX_TERM] = MX_TERM_MAX_ATTEMPTS


@njit(cache=True)
def _mx_futures(P, j):
    """DRV2-05: with mixed point values only futures (point value not 1) post margin."""
    return not point_value_is_vector(P.PV_BY_SYMBOL) or point_value_term(1.0, P.PV_BY_SYMBOL, j) != 1.0


@njit(cache=True)
def _maint_check(P, St, W, t, eq):
    """End of bar: the maintenance requirement (contracts x margin x fraction, trackers
    excluded) against the close equity. Every mode records the decision (MM-10); propose/schedule add the
    reductions, taken largest relief first (ties in (strategy, symbol) order, MM-6) until
    their relief covers the deficit; schedule queues them for the next open and wipes
    every pending and latent entry of the real book. An unrestorable breach queues every held cell (MM-1),
    or with nothing held sets the terminal status; a satisfied check clears it. One
    warning per run on the first breach with contracts held."""
    F = St.F
    I = St.I
    m = 0
    for si in range(P.S):
        if P.TRK[si]:
            continue
        for j in range(P.N):
            if I[I_ACTIVE, si, j] != 0 and _mx_futures(P, j):
                W.mx[m] = abs(F[F_SHARES, si, j])
                m += 1
    contracts = npsum(W.mx, m)
    req = contracts * P.MX_FM * P.MX_MF
    if not (np.isfinite(eq) and np.isfinite(req)) or req < 0.0:
        _fail(St, t, np.int64(ST_VALUE_ERROR), np.int64(0))  # evaluate_maintenance raises
        return
    deficit = req - eq
    if deficit < 0.0:
        deficit = 0.0
    k0 = St.AI[AI_NMA]
    nact = 0
    nc = 0
    if deficit <= 0.0:
        status = MD_SATISFIED
    elif P.MX_MODE == 0:
        status = MD_WARN
    else:
        for k in range(m):  # every candidate is validated before any is taken
            q = W.mx[k]
            r = q * P.MX_FM * P.MX_MF
            if q > 0.0 and not (np.isfinite(q) and np.isfinite(r) and r > 0.0):
                _fail(St, t, np.int64(ST_VALUE_ERROR), np.int64(0))
                return
        for si in range(P.S):
            if P.TRK[si]:
                continue
            for j in range(P.N):
                if I[I_ACTIVE, si, j] == 0 or not _mx_futures(P, j):
                    continue
                q = abs(F[F_SHARES, si, j])
                if not q > 0.0:
                    continue
                W.ft_cell[nc, 0] = si
                W.ft_cell[nc, 1] = j
                W.ft_key[nc] = -(q * P.MX_FM * P.MX_MF)
                nc += 1
        perm = np.argsort(W.ft_key[:nc], kind="mergesort")
        acc = 0.0
        tol = 1e-12 * req  # MM-14: rounding between the two sums
        for k in range(nc):
            si = W.ft_cell[perm[k], 0]
            j = W.ft_cell[perm[k], 1]
            q = abs(F[F_SHARES, si, j])
            St.MA[k0 + nact, MA_SI] = si
            St.MA[k0 + nact, MA_J] = j
            St.MA[k0 + nact, MA_QTY] = q
            nact += 1
            acc += q * P.MX_FM * P.MX_MF
            if acc >= deficit - tol:
                break
        if acc < deficit - tol:
            nact = 0
            status = MD_UNRESTORABLE
        else:
            status = MD_ACTIONS
    if P.MX_LOG:
        St.MD[t, MD_EQ] = eq
        St.MD[t, MD_REQ] = req
        St.MD[t, MD_STATUS] = status
        St.MD[t, MD_NACT] = nact
        St.AI[AI_NMA] = k0 + nact
    if P.MX_SCHED:
        if status == MD_SATISFIED:
            St.AI[AI_MX_TERM] = 0
        if status == MD_ACTIONS or (status == MD_UNRESTORABLE and nc > 0):
            for si in range(P.S):
                if P.TRK[si]:  # trackers keep their orders
                    continue
                for j in range(P.N):
                    I[I_PEND, si, j] = 0
                    I[I_PEND_AGE, si, j] = 0
                    F[F_P_SHARES, si, j] = 0.0
                    F[F_P_UNFILLED, si, j] = 0.0
                    I[I_LAT, si, j] = 0
                    I[I_LAT_AGE, si, j] = 0
                    F[F_LAT_SH, si, j] = 0.0
                    F[F_LAT_QREF, si, j] = NAN
            if status == MD_ACTIONS:
                for k in range(nact):
                    I[I_MX_PEND, int(St.MA[k0 + k, MA_SI]), int(St.MA[k0 + k, MA_J])] = 1
            else:  # unrestorable: every held cell
                for k in range(nc):
                    I[I_MX_PEND, W.ft_cell[k, 0], W.ft_cell[k, 1]] = 1
            St.AI[AI_MX_ANY] = 1
        elif status == MD_UNRESTORABLE:
            St.AI[AI_MX_TERM] = MX_TERM_UNRESTORABLE
    if contracts > 0.0 and status != MD_SATISFIED and St.AI[AI_LIQ_WARNED] == 0:
        _warn(St, np.int64(H_MAINT), -1, -1, t, eq)
        St.A[A_LIQ_CONTRACTS] = contracts
        St.AI[AI_LIQ_WARNED] = 1


@njit(cache=True)
def _ruin_check(P, St, t, eq):
    """Capital sizing blocks new exposure while the account equity is not positive,
    with a one-shot Python warning."""
    blocked = eq <= 0.0
    St.AI[AI_BLOCKED] = 1 if blocked else 0
    if blocked and St.AI[AI_CAP_WARNED] == 0:
        _warn(St, np.int64(H_CAP_RUIN), -1, -1, t, 0.0)
        St.AI[AI_CAP_WARNED] = 1


@njit(cache=True)
def _lev_budget(P, St, W, warn):
    """Leverage: buying power left, the open equity (cash when not finite) times the
    multiple less the long exposure (the RealTest allocator's running value when set);
    the sizing clip warns once when it is gone."""
    eq = St.A[A_EQ_OPEN] if np.isfinite(St.A[A_EQ_OPEN]) else St.A[A_CASH]
    lv = W.lvrun[0] if W.lvrun[0] == W.lvrun[0] else St.A[A_LONG_OPEN]
    b = pymax(0.0, eq * P.MAXLEV - (lv + W.a3[0]))  # A3: buying power at the open marks
    if warn and b <= 0.0 and St.AI[AI_LEV_WARNED] == 0:
        _warn(St, np.int64(H_LEV_BP), -1, -1, 0, 0.0)
        St.AI[AI_LEV_WARNED] = 1
    return b


@njit(cache=True)
def _lev_clip(P, St, W, si, j, sh, ex, row):
    """_leverage_clip_frozen: frozen long shares re-clipped to the capital budget or the
    buying power left; a cut size is floored to the quantity grid of ``row`` (the order's
    grid row), as the cash clip is."""
    if not (P.CAP or P.LEV) or P.SIDE[si] <= 0 or P.TRK[si] or not (np.isfinite(ex) and ex > 0.0):
        return sh
    budget = _cap_budget(P, St, W, si) if P.CAP else _lev_budget(P, St, W, np.bool_(False))
    cut = drop_dust(pymin(sh, budget / (ex * _pv(P, j))), sh)
    if cut < sh:
        step = _qty_step(P, si, row, j)
        if step > 0.0:
            cut = round_to_step(cut, step)
        if P.QMIN > 0.0 and cut < P.QMIN:
            cut = 0.0
    return cut


@njit(cache=True)
def _cash_clip(P, St, row, si, j, sh, ex):
    """_cash_clip_frozen: a frozen long fill cut to the account's cash at the fill price
    (floored to the quantity step of ``row``, the order's grid row) when free cash may not go negative."""
    if (P.ALLOW_NEG_CASH or P.CAP or P.LEV or P.SIDE[si] <= 0 or P.TRK[si]
            or not (np.isfinite(ex) and ex > 0.0)):
        return sh
    cap = pymax(0.0, St.A[A_CASH]) / (ex * _pv(P, j))
    if sh <= cap:
        return sh
    step = _qty_step(P, si, row, j)
    cut = round_to_step(cap, step) if step > 0.0 else drop_dust(cap, sh)
    if P.QMIN > 0.0 and cut < P.QMIN:
        return 0.0
    return cut


@njit(cache=True)
def _reclip_frozen(P, St, W, si, j, sh, ex, row):
    """_reclip_frozen_at_impact: a frozen order repriced with its size keeps that size, clipped again
    (budget only) to the buying power or the cash at the new price, floored to the quantity grid of
    ``row`` (the order's grid row)."""
    return _cash_clip(P, St, row, si, j, _lev_clip(P, St, W, si, j, sh, ex, row), ex)


@njit(cache=True)
def _long_short(P, St, W, px, fixed):
    """The decision-time caps' long/short values: quantity x mark, whatever QtyPrice says (A3)."""
    _, lv, sv = _mark_sums(P, St, W, px, np.bool_(True), fixed, np.bool_(False))
    return lv, sv


@njit(cache=True)
def _exposure_context(P, St, W, px):
    ms, lv, sv = _mark_sums(P, St, W, px, np.bool_(True), np.bool_(False))
    eq = St.A[A_CASH] + ms * P.PV
    if not np.isfinite(eq):
        eq = St.A[A_CASH]
    es = eq if eq != 0.0 else 1.0
    ne, le, se, ge = (lv + sv) / es, lv / es, sv / es, (lv - sv) / es
    if P.CAP:  # _effective_exposure_context: ratios of the effective capital
        eq = _eff_cap(P, eq)
        scale = es / (eq if eq != 0.0 else 1.0)
        ne, le, se, ge = ne * scale, le * scale, se * scale, ge * scale
    St.A[A_CTX_EQ] = eq
    St.A[A_CTX_NE] = ne
    St.A[A_CTX_LE] = le
    St.A[A_CTX_SE] = se
    St.A[A_CTX_GE] = ge


@njit(cache=True)
def _strategy_equity(P, St, W, px, out_eq, out_pnl):
    F = St.F
    I = St.I
    N = P.N
    for i in range(P.S):
        any_active = False
        for j in range(N):
            if I[I_ACTIVE, i, j] != 0:
                any_active = True
                break
        tg = P.TGT[i]
        if not any_active:
            un = 0.0
        elif tg:  # a target strategy's cells at their own sides
            for j in range(N):
                v = ((float(px[j]) - F[F_FILL_EXEC, i, j]) * F[F_SHARES, i, j]) * float(I[I_TSIDE, i, j])
                W.row[j] = 0.0 if v != v else point_value_term(v, P.PV_BY_SYMBOL, j)
            un = npsum(W.row, N) * P.PV
        elif P.PV_FINITE:
            # As _mark_sums: a zero (or NaN) share count adds a signed zero (NaN is stored 0.0), so
            # only non-zero terms are summed, at their dense positions (W.tmp), bit for bit.
            sd = float(P.SIDE[i])
            m = 0
            for j in range(N):
                sh = F[F_SHARES, i, j]
                if sh == 0.0:
                    continue
                v = ((float(px[j]) - F[F_FILL_EXEC, i, j]) * sh) * sd
                if v != v:
                    continue
                v = point_value_term(v, P.PV_BY_SYMBOL, j)
                if v != 0.0:
                    W.tmp[m] = j
                    W.row[m] = v
                    m += 1
            un = npsum_sparse(W.tmp, W.row, m, N) * P.PV
        else:
            sd = float(P.SIDE[i])
            for j in range(N):
                v = ((float(px[j]) - F[F_FILL_EXEC, i, j]) * F[F_SHARES, i, j]) * sd
                W.row[j] = 0.0 if v != v else point_value_term(v, P.PV_BY_SYMBOL, j)
            un = npsum(W.row, N) * P.PV
        pnl = St.SF[SF_REALIZED, i] + un
        if P.OF and not P.TRK[i]:
            pnl += St.OF[i]
        if P.TRK[i]:
            # a tracker's curve is net: analytic carry, then commissions
            pnl = (pnl + St.SF[SF_TRK_CARRY, i]) - St.SF[SF_CUM_COMM, i]
        elif not P.SHARED:
            # a separate account: its cash bucket plus its marks
            sd = float(P.SIDE[i])
            for j in range(N):
                v = ((float(I[I_TSIDE, i, j]) if tg else sd) * F[F_SHARES, i, j]) * float(px[j])
                W.row[j] = 0.0 if v != v else point_value_term(v, P.PV_BY_SYMBOL, j)
            eq = St.SF[SF_CASH, i] + npsum(W.row, N) * P.PV
            out_eq[i] = eq
            out_pnl[i] = eq - P.INIT[i]
            continue
        out_pnl[i] = pnl
        out_eq[i] = P.INIT[i] + pnl


# ---------------------------------------------------------------------------
# Prices, costs, sizing
# ---------------------------------------------------------------------------


@njit(cache=True)
def _count(I, plane, si, N):
    """np.count_nonzero(state.<plane>[si])."""
    c = 0
    for j in range(N):
        if I[plane, si, j] != 0:
            c += 1
    return c


@njit(cache=True)
def _sl_kind(kind):
    """IsStopLimitFill of a fill kind (E9): 1 for a stop, limit or pyramid trailing stop order, else 0
    (driver.py _STOP_LIMIT_FILL_KINDS)."""
    return 1.0 if kind == KIND_STOP or kind == KIND_LIMIT or kind == KIND_PYR_TRAIL else 0.0


@njit(cache=True)
def _slippage_value(P, St, t, si, j, is_entry, bh, fill_ctx, route=-1, sh_ctx=0.0, sl=0.0):
    """The strategy's slippage formula with the loop's arguments (formula bar -1: data at t)."""
    F = St.F
    if is_entry:
        hi = NAN
        lo = NAN
        chi = NAN
        clo = NAN
        psh = 0.0
        ie = 0.0
    else:
        hi = F[F_HI, si, j]
        lo = F[F_LO, si, j]
        chi = F[F_CHI, si, j]
        clo = F[F_CLO, si, j]
        psh = abs(F[F_SHARES, si, j])
        ie = 1.0
    k = si * 4 + route
    ops = P.RT_SLIP_OPS[k] if route >= 0 else P.SLIP_OPS[si]
    vals = P.RT_SLIP_VALS[k] if route >= 0 else P.SLIP_VALS[si]
    ch = P.RT_SLIP_CH[k] if route >= 0 else P.SLIP_CH[si]
    mids = P.RT_SLIP_MIDS[k] if route >= 0 else P.SLIP_MIDS[si]
    eval_bar = t
    if route >= 0 and (is_entry and P.ENTRY_TIME[si] != ET_THIS_CLOSE or not is_entry and (route == 0 or P.ENTRY_TIME[si] == ET_NEXT_CLOSE)):
        eval_bar = max(0, t - 1)
    fill_shares = abs(sh_ctx) if route >= 0 else 0.0
    return eval_flatexpr_scalar(
        ops, vals, ch, mids,
        eval_bar, j, bh, fill_ctx, P.MATRIX_STACK,
        St.A[A_NE_OPEN], St.A[A_LE_OPEN], St.A[A_SE_OPEN], St.A[A_GE_OPEN],
        _count(St.I, I_ACTIVE, si, P.N), _count(St.I, I_PEND, si, P.N),
        St.A[A_EQ_BASE], _strat_cash(P, St, si), St.A[A_CORE_PNL],
        ie, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        hi, lo, chi, clo, psh, -1,
        fill_shares=fill_shares, row_maps=P.ROW_MAPS, stop_limit_fill=sl,
    )


@njit(cache=True)
def _er_value(P, St, t, m, j):
    """A consulted event-realism input; a non-finite one stops the run (the loop raises)."""
    v = m[t, j]
    if not np.isfinite(v):
        _fail(St, t, np.int64(ST_VALUE_ERROR), np.int64(0))
        return 0.0
    return v


@njit(cache=True)
def _er_no_volume(P, t, j):
    """EVT-1: with the participation cost on, a zero or NaN volume bar takes no fill (the fill bar's
    own volume: whether it traded at all, not a size)."""
    if P.ER_PART > 0.0:
        v = P.VOLG[t, j]
        return not (np.isfinite(v) and v > 0.0)
    return False


@njit(cache=True)
def _er_blocked(P, St, t, j, side, is_entry):
    """event_realism_fill_block_reason, short-circuit in the loop's order."""
    return _er_state_blocked(P, St, t, j, side, is_entry) or _er_no_volume(P, t, j)


@njit(cache=True)
def _er_state_blocked(P, St, t, j, side, is_entry):
    """The halt, LULD and short-sale reasons of event_realism_fill_block_reason."""
    if _er_value(P, St, t, P.ER_HALT, j) != 0.0 or St.AI[AI_STATUS] != ST_OK:
        return True
    if _er_value(P, St, t, P.ER_LULD, j) != 0.0 or St.AI[AI_STATUS] != ST_OK:
        return True
    if is_entry and side < 0:
        if _er_value(P, St, t, P.ER_CANSHORT, j) == 0.0 or St.AI[AI_STATUS] != ST_OK:
            return True
        if _er_value(P, St, t, P.ER_SSR, j) != 0.0 or St.AI[AI_STATUS] != ST_OK:
            return True
    return False


@njit(cache=True)
def _er_refuse(P, St, t, si, j):
    if not P.REFUSED:
        return
    reason = "zero_volume"
    if P.ER_HALT[t, j] != 0.0:
        reason = "halt_state_active"
    elif P.ER_LULD[t, j] != 0.0:
        reason = "luld_state_active"
    elif P.SIDE[si] < 0:
        if P.ER_CANSHORT[t, j] == 0.0:
            reason = "cannot_short"
        elif P.ER_SSR[t, j] != 0.0:
            reason = "ssr_active"
    _fill_refuse(P, St, t, si, j, reason)


@njit(cache=True)
def _er_bps(P, St, t, j, side, is_entry, sh_ctx):
    """event_realism_extra_cost_bps, in the loop's float order."""
    s = pymax(0.0, _er_value(P, St, t, P.ER_SPREAD, j))
    x = 0.0
    if s > 0.0 and P.ER_FACTOR > 0.0:
        x += s * P.ER_FACTOR
    if P.ER_PART > 0.0 and sh_ctx > 0.0:
        v = P.VOL[t, j]
        if np.isfinite(v) and v > 0.0:  # EVT-1: forced closes and target fills pay none at zero volume
            x += P.ER_PART * (abs(sh_ctx) / v)
    if is_entry and side < 0:
        x += pymax(0.0, _er_value(P, St, t, P.ER_BORROW, j))
    return x


@njit(cache=True)
def _forced_kind(kind):
    """A forced close at a close or carried mark: end of test, known end of data, or data ended (1d)."""
    return kind == KIND_EOD or kind == KIND_END or kind == KIND_DATA_END


@njit(cache=True)
def _exec_price(P, St, t, si, j, raw, side, is_entry, kind, bh, fill_ctx, sh_ctx, route=-1, opx=NAN):
    """_compute_fill_price: slippage formula or fill-type bps, slippage model, fee, PriceRound."""
    if not np.isfinite(raw):
        return raw
    if P.FAST_COST[si]:
        return apply_cost_bps(raw, side, is_entry, P.COST_BPS)
    have = False
    px = raw
    # -2 selects native generic slippage for target reductions and close-qualified levels.
    if route == -1 and not _forced_kind(kind):
        route = 3 if kind == KIND_STOP or kind == KIND_PYR_TRAIL else 2 if kind == KIND_LIMIT else (
            1 if is_entry and (P.ENTRY_TIME[si] == ET_THIS_CLOSE or P.ENTRY_TIME[si] == ET_NEXT_CLOSE) else 0)
    authored = P.RT_SLIP and route >= 0 and P.RT_SLIP_FLAG[si * 4 + route]
    if authored or P.SLIP_AST[si]:
        cost_context = raw  # FillPrice is this fill's raw price on entries and exits (as RealTest)
        cost_route = -1
        if authored:
            # F1: a latent order's own price (opx), frozen at its signal bar
            cost_context = raw
            if is_entry:
                # a stop fill reads the raw price it executes at: its level when touched, the open when the bar
                # gaps through it (a stop-limit's limit only caps the fill)
                cost_context = raw if kind == KIND_STOP else opx
                if not np.isfinite(cost_context) and St.I[I_PEND, si, j] != 0:
                    # a resting order fills at its own stored level; today's EntryLimit belongs to no live order
                    cost_context = St.F[F_P_LIMIT, si, j]
                    if not np.isfinite(cost_context):
                        cost_context = St.F[F_P_STOP, si, j]
                if not np.isfinite(cost_context):
                    cost_context = _anchor(P, St, t, si, j, raw)
            cost_route = route
        v = _slippage_value(P, St, t, si, j, is_entry, bh, cost_context, cost_route, sh_ctx, _sl_kind(kind))
        if authored and not np.isfinite(v):
            v = 0.0
        if np.isfinite(v):
            have = True
            if authored or P.SLIP_PRICE[si]:
                px = raw + (float(side) * v) * (1.0 if is_entry else -1.0)
            else:
                px = apply_cost_bps(raw, side, is_entry, v)
        else:
            _warn(St, np.int64(H_SLIP_EXPR), si, j, t, v)
    if have:
        pass
    elif (kind == KIND_STOP or kind == KIND_PYR_TRAIL) and P.STOP_SLIP > 0:  # PYR-10
        px = apply_cost_bps(raw, side, is_entry, P.STOP_SLIP)
    elif kind == KIND_LIMIT and P.LIMIT_SLIP > 0:
        px = apply_cost_bps(raw, side, is_entry, P.LIMIT_SLIP)
    elif (kind == KIND_MARKET or kind == KIND_MAINT) and P.OPEN_SLIP > 0:
        px = apply_cost_bps(raw, side, is_entry, P.OPEN_SLIP)
    elif _forced_kind(kind) and P.CLOSE_SLIP > 0:
        px = apply_cost_bps(raw, side, is_entry, P.CLOSE_SLIP)
    else:
        px = apply_cost_bps(raw, side, is_entry, P.SLIP_BPS)
    # EVT-2: a forced close on a row without event state reads no event-realism cost
    if P.ER and not (_forced_kind(kind) and not (np.isfinite(P.ER_HALT[t, j]) and np.isfinite(P.ER_LULD[t, j]))):
        eb = _er_bps(P, St, t, j, side, is_entry, sh_ctx)
        if eb > 0.0:
            px = apply_cost_bps(px, side, is_entry, eb)
    if P.SLIP_MODEL == SM_FIXED:
        if P.SLIP_MODEL_BPS > 0.0:
            px = apply_cost_bps(px, side, is_entry, P.SLIP_MODEL_BPS)
    elif P.SLIP_MODEL == SM_SQRT:
        if P.SLIP_MODEL_COEF > 0.0 and sh_ctx != 0.0:
            vol = P.VOL[t, j]
            if np.isfinite(vol) and vol > 0.0:
                b = (P.SLIP_MODEL_COEF * np.sqrt(abs(sh_ctx) / vol)) * 1e4
                if b > 0.0:
                    px = apply_cost_bps(px, side, is_entry, b)
    if not P.FEE_COMMISSION:
        px = apply_cost_bps(px, side, is_entry, P.FEE_BPS)
    px = _rt_round(P, St, t, si, j, px)
    if P.FR_ON[si]:  # np.round: to the nearest step, ties to even
        px = np.rint(px / P.FILL_ROUND) * P.FILL_ROUND
    route_slip = P.RT_SLIP and (P.RT_SLIP_FLAG[si * 4] or P.RT_SLIP_FLAG[si * 4 + 1]
                                or P.RT_SLIP_FLAG[si * 4 + 2] or P.RT_SLIP_FLAG[si * 4 + 3])
    # a route formula can price at or below zero before sizing too (the loop refuses that estimate)
    if (((P.ER or P.SLIP_MODEL == SM_SQRT) and sh_ctx != 0.0 or route_slip) and raw > 0.0 and px <= 0.0
            and St.AI[AI_STATUS] == ST_OK):
        _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_PRICED_OUT))  # the loop refuses the fill and warns
    return px


@njit(cache=True)
def _eligible_row(P, si, j, r):
    """A completed strategy formula row for the commission lifetime Sum."""
    if P.BH_DEC[si]:
        return P.DEC[si][r, j]
    prev = int(P.ORD[r - 1, j]) if r > 0 else 0
    return int(P.ORD[r, j]) - prev > 0


@njit(cache=True)
def _fill_commission(P, St, t, si, j, sh, px, exiting, bh, fbar, sl=0.0, warn_nonfinite=True,
                     entry_principal_delta=0.0, opens_position=False):
    """_commission_for: the scalar rate + fixed, or the strategy's commission formula
    (with its lifetime Sum over the last BarsHeld completed rows on exits). ``sl`` is the fill's
    IsStopLimitFill (_sl_kind); the cap estimates pass 0 (the loop refuses the name with them)."""
    if not P.FEE_COMMISSION:
        return 0.0
    rate = P.EXIT_RATE[si] if exiting else P.ENTRY_RATE[si]
    scalar = ((abs(sh) * px) * _pv(P, j)) * (rate / 1e4) + P.FIXED[si]  # bps of the traded value (D12)
    if P.RT_COST:
        scalar = round_nearest(scalar, 0.01, 1, 2)
    if not P.COMM_AST[si]:
        return scalar
    if not exiting:
        fbar = entry_formula_bar(P, si, t, t, j)
    b = bh if exiting else 0
    psh = abs(St.F[F_SHARES, si, j]) if exiting else 0.0
    # Match the driver's formula-bar units for exit position values.
    split_factor = _split_r(P, t, fbar, j) if exiting else 1.0
    fsh = abs(sh)
    fval = abs((sh * px) * _pv(P, j))
    sd = float(P.SIDE[si])
    pc = _count(St.I, I_ACTIVE, si, P.N) + int(opens_position)
    pdc = _count(St.I, I_PEND, si, P.N)
    acct = St.A[A_CASH] + entry_principal_delta  # the Equity these formulas read
    cash = _strat_cash(P, St, si) + entry_principal_delta
    ie = 1.0 if exiting else 0.0
    life = 0.0
    if P.COMM_SUM[si] and b > 0:
        first = fbar + 1
        found = 0
        r = fbar
        while r >= 0:
            if _eligible_row(P, si, j, r):
                found += 1
                first = r
                if found == b:
                    break
            r -= 1
        if found < b:  # D9: the Sum covers the rows that exist (a missing row is a zero term)
            _warn(St, np.int64(H_COMM_SUM_ROWS), si, j, t, NAN)
        bad = 0.0
        nbad = 0
        for r in range(first, fbar + 1):
            if not _eligible_row(P, si, j, r):
                continue
            row_split_factor = _split_r(P, t, r, j)
            term = eval_flatexpr_scalar(
                P.CSUM_OPS[si], P.CSUM_VALS[si], P.CSUM_CH[si], P.CSUM_MIDS[si],
                r, j, b, px * row_split_factor, P.MATRIX_STACK, 0.0, 0.0, 0.0, 0.0, pc, pdc, acct, cash,
                St.A[A_CORE_PNL], ie, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                NAN, NAN, NAN, NAN, psh / row_split_factor, r,
                fill_shares=fsh, fill_value=fval, position_side=sd, row_maps=P.ROW_MAPS, stop_limit_fill=sl,
            )
            if not np.isfinite(term):  # D9: an unavailable term is the Sum's neutral 0
                if nbad == 0:
                    bad = term
                nbad += 1
                continue
            life += term
        if nbad > 0:
            _warn(St, np.int64(H_COMM_SUM_EXPR), si, j, t, bad)
    v = eval_flatexpr_scalar(
        P.COMM_OPS[si], P.COMM_VALS[si], P.COMM_CH[si], P.COMM_MIDS[si],
        fbar, j, b, px * split_factor, P.MATRIX_STACK, 0.0, 0.0, 0.0, 0.0, pc, pdc, acct, cash,
        St.A[A_CORE_PNL], ie, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        NAN, NAN, NAN, NAN, psh / split_factor, fbar,
        fill_shares=fsh, fill_value=fval, position_side=sd,
        commission_lifetime_sum=life, row_maps=P.ROW_MAPS, stop_limit_fill=sl,
    )
    if not np.isfinite(v):
        if warn_nonfinite:
            _warn(St, np.int64(H_COMM_EXPR), si, j, t, v)
        return scalar
    return round_nearest(v, 0.01, 1, 2) if P.RT_COST else v


@njit(cache=True)
def _volume_ok(P, t, si, j):
    """_bar_has_executable_volume (a coarse symbol reads its Daily bar's volume)."""
    gate = P.VOLGATE[si]
    if gate == VG_PASS:
        return True
    vol = P.VOLG[t, j]
    if gate == VG_POSITIVE:
        return np.isfinite(vol) and vol > 0.0
    if not np.isfinite(vol) or vol < 0.0:
        return False
    if vol > 0.0:
        return True
    o = P.O[t, j]
    h = P.H[t, j]
    lo = P.L[t, j]
    c = P.C[t, j]
    if not (np.isfinite(o) and np.isfinite(h) and np.isfinite(lo) and np.isfinite(c)):
        return False
    return not (o == h and h == lo and lo == c)


@njit(cache=True)
def _calc_shares(P, si, j, q, price, eq_base, cash):
    """calc_shares: Shares as given (whatever the price's sign); Money, Percent (of the
    equity base) and Fraction (of the cash) as dollars over the contract notional."""
    if not np.isfinite(price):
        return 0.0
    kind = P.QTY_TYPE[si]
    if kind != QT_PERCENT and kind != QT_MONEY and kind != QT_FRACTION:
        return pymax(0.0, q)
    if price <= 0.0:
        return 0.0
    if kind == QT_PERCENT:
        return pymax(0.0, eq_base * q) / (price * _pv(P, j))
    if kind == QT_MONEY:
        return pymax(0.0, q) / (price * _pv(P, j))
    if kind == QT_FRACTION:
        return pymax(0.0, cash * q) / (price * _pv(P, j))
    return pymax(0.0, q)


@njit(cache=True)
def _qty_step(P, si, t, j):
    if P.LOT > 0.0:
        return P.LOT
    if P.QR_DECLARED[si]:
        if P.QR_HAS_ROWS[si]:
            v = _row_value(P.QR_HAS_ROWS, P.QR_ROWS, P.QR_B2R, si, t, j)
            return v if np.isfinite(v) else 0.0
        return P.QR_STEP[si]
    return P.QRS


@njit(cache=True)
def _sizing_snapshot(P, St, W, t, si, sb, on):
    """FF-6: the strategy snapshot (W.snap) a Quantity or QtyFinal formula reads at its
    formula bar ``sb`` (-1: this bar), as the loop's memo returns it (outside the bars: the
    live equity and drawdown); zeros when the formula does not read it."""
    if not on:
        for k in range(7):
            W.snap[k] = 0.0
        return
    be = sb if sb >= 0 else t
    if 0 <= be < P.D:
        _strat_snapshot(P, St, W, si, be, t)
        return
    peak = St.SF[SF_EQ_PEAK, si]
    W.snap[0] = 0.0
    W.snap[1] = 0.0
    W.snap[2] = 0.0
    W.snap[3] = St.SF[SF_EQ_LIVE, si]
    W.snap[4] = 0.0 if peak <= 0.0 else 1.0 - St.SF[SF_EQ_LIVE, si] / peak
    W.snap[5] = 0.0
    W.snap[6] = float(St.SI[SI_DD_BARS, si])


@njit(cache=True)
def _account_at(P, St, W, bar, t):
    """AccountEquity (f7a, RealTest Combined(S.Equity) in a formula): the cash plus every
    real cell at the formula bar's valuation close (``t`` outside the bars; Q5/G4: a carried
    mark as the scoped reads take it), a cell without a finite mark at its fill price; the
    loop's _account_equity_value."""
    b = bar if 0 <= bar < P.D else t
    marks = 0.0
    for i in range(P.S):
        if P.TRK[i]:
            continue
        for j in range(P.N):
            if St.I[I_ACTIVE, i, j] == 0:
                continue
            r_ = _split_r(P, t, b, j)  # 8b C: the position in the formula row's units
            px = _scope_mark(P, St, W, t, b, j)
            if not np.isfinite(px):
                px = St.F[F_FILL_EXEC, i, j] * r_
            v = (_eside(P, St, i, j) * (St.F[F_SHARES, i, j] / r_)) * px
            if np.isfinite(v):
                marks += point_value_term(v, P.PV_BY_SYMBOL, j)
    return St.A[A_CASH] + marks * P.PV


@njit(cache=True)
def _own_account(P, St, W, t, si, bar, flag):
    """(OwnEquity, AccountEquity) of a formula with snapshot flag ``flag`` (bit 2: it reads
    AccountEquity), W.snap holding the strategy snapshot at ``bar``: RealTest's S.Equity is
    the snapshot's equity net of the strategy's commission, with its carry (the shared
    snapshot is gross), from its own start (the loop's _own_equity_value)."""
    if not flag:
        return 0.0, 0.0
    own = W.snap[3]
    if P.SHARED and not P.TRK[si]:
        own = own - St.SF[SF_CUM_COMM, si]
        if si != P.SOLE:
            # D1 (543): its carry as it stands; the sole owner's is in the account postings
            own = own + St.SF[SF_TRK_CARRY, si]
    if si == P.SOLE:
        # 1f: the sole owner's S.Equity is the account's money, its postings as they stand
        own = own + St.A[A_EXO] - (St.OF[si] if P.OF else 0.0)
    own = own + P.ALLOC_OFF[si]
    acct = _account_at(P, St, W, bar, t) if flag & 2 else 0.0
    return own, acct


@njit(cache=True)
def _quantity(P, St, W, t, si, j, pc, pdc, bar, fbar, eq, cash):
    """The entry quantity: the matrix row or the scalar, else the runtime formula at
    ``bar`` (data bar ``fbar``, -1 for ``bar``) with the P15 exposures, sizing bases and
    the given position and pending counts (negative: the strategy's live counts). A
    non-finite FlatExpr value warns; the caller treats it as no quantity."""
    kind = P.QTY_KIND[si]
    if kind == 0:
        if P.HAS_QTY_ROWS[si]:
            return _row_value(P.HAS_QTY_ROWS, P.QTY_ROWS, P.QTY_B2R, si, t, j)
        return P.QTY[si]
    if pc < 0:
        pc = _count(St.I, I_ACTIVE, si, P.N)
    if pdc < 0:
        pdc = _count(St.I, I_PEND, si, P.N)
    if kind == 1:
        _sizing_snapshot(P, St, W, t, si, fbar if fbar >= 0 else bar, P.QSNAP[si, 0])
        own, acct = _own_account(P, St, W, t, si, fbar if fbar >= 0 else bar, P.QSNAP[si, 0])
        fsh = 0.0
        if St.I[I_ACTIVE, si, j] != 0:
            fsh = abs(St.F[F_SHARES, si, j]) / _split_r(P, t, fbar if fbar >= 0 else bar, j)  # 8b C
        v = eval_flatexpr_scalar(
            P.QTY_OPS[si], P.QTY_VALS[si], P.QTY_CH[si], P.QTY_MIDS[si],
            bar, j, 0, 0.0, P.MATRIX_STACK,
            St.A[A_NE_OPEN], St.A[A_LE_OPEN], St.A[A_SE_OPEN], St.A[A_GE_OPEN],
            pc, pdc, eq, cash, St.A[A_CORE_PNL],
            0.0, W.snap[3], W.snap[4], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            NAN, NAN, NAN, NAN, 0.0, fbar, row_maps=P.ROW_MAPS,
            strategy_m2m=W.snap[0], strategy_mae=W.snap[1], strategy_mfe=W.snap[2],
            strategy_drawdown_dlr=W.snap[5], strategy_drawdown_bars=W.snap[6],
            fill_shares=fsh, position_side=float(P.SIDE[si]),
            strategy_bars_per_year=P.BPY[si], strategy_bars_per_quarter=P.BPQ[si],
            strategy_bars_per_month=P.BPM[si], strategy_bars_per_week=P.BPW[si],
            strategy_entries=float(St.SI[SI_PREV_ENTRIES, si]), strategy_exits=float(St.SI[SI_PREV_EXITS, si]),
            strategy_wins=float(St.SI[SI_PREV_WINS, si]), strategy_losses=float(St.SI[SI_PREV_LOSSES, si]),
            strategy_win_pct=St.SF[SF_PREV_WIN_PCT, si], strategy_loss_pct=St.SF[SF_PREV_LOSS_PCT, si],
            strategy_win_pct_alloc=St.SF[SF_PREV_WIN_PCT_ALLOC, si],
            strategy_loss_pct_alloc=St.SF[SF_PREV_LOSS_PCT_ALLOC, si],
            own_equity=own, account_equity=acct,
        )
        if not np.isfinite(v):
            _warn(St, np.int64(H_QTY_EXPR), si, j, t, v)
        return v
    o = W.ss_outer
    o[V_NETEXP] = St.A[A_NE_OPEN]
    o[V_LONGEXP] = St.A[A_LE_OPEN]
    o[V_SHORTEXP] = St.A[A_SE_OPEN]
    o[V_GROSSEXP] = St.A[A_GE_OPEN]
    o[V_POSCOUNT] = float(pc)
    o[V_PENDCOUNT] = float(pdc)
    o[V_EQUITY] = eq
    o[V_CASH] = cash
    o[V_BARS_HELD] = 0.0
    o[V_FILL_PRICE] = 0.0
    o[V_ORDER_SRC] = OS_WORKING_OTHER  # RES-5: the working orders without the one sized
    v = run_expr(P, St, W, P.QTY_CODE[si], P.QTY_CONST[si], si, j, bar, t)
    o[V_ORDER_SRC] = OS_SCHED
    return v


@njit(cache=True)
def _qty_final(P, St, W, t, si, j, sh, pc, pdc, clamp_px, row, cash):
    """_qty_final_eq at the strategy's live equity base."""
    return _qty_final_eq(P, St, W, t, si, j, sh, pc, pdc, clamp_px, row, cash, _eq_base(P, St, si))


@njit(cache=True)
def _qf_nc_bases(P, St, t, si, j, cash):
    """NC-4: QtyFinal's (equity, cash) for a scheduled NextClose is its decision row's frozen
    base, like Quantity; else the live equity base and ``cash``."""
    if P.NC_FREEZE[si]:
        eq1, cash1, src, ok = _nc_bases(P, St, t, si, j)
        if src >= 0:
            return eq1, cash1
    return _eq_base(P, St, si), cash


@njit(cache=True)
def _qty_final_eq(P, St, W, t, si, j, sh, pc, pdc, clamp_px, row, cash, eq):
    """_apply_qty_final_with_context: QtyFinal replaces positive shares with its value
    (formula at the decision bar of ``row``; counts negative: live) in QtyType units,
    converted like Quantity at ``clamp_px`` (SB-8), floored to the rounding step of
    ``row``; a long is then clamped to the cash (or the capital budget) at ``clamp_px``
    and floored again. Non-finite warns and gives 0, as does <= 0.
    ``cash``: the Cash the formula reads (live, or for deferred ThisClose fills the cash
    before the bar's fills); a long's clamp without capital sizing is
    the smaller of it and the live cash (FTC-2)."""
    if not P.QF_FLAG[si] or sh <= 0.0:
        return sh
    fb = entry_formula_bar(P, si, t, row, j)
    if pc < 0:
        pc = _count(St.I, I_ACTIVE, si, P.N)
    if pdc < 0:
        pdc = _count(St.I, I_PEND, si, P.N)
    _sizing_snapshot(P, St, W, t, si, fb, P.QSNAP[si, 1])
    own, acct = _own_account(P, St, W, t, si, fb, P.QSNAP[si, 1])
    fsh = abs(sh)
    v = eval_flatexpr_scalar(
        P.QF_OPS[si], P.QF_VALS[si], P.QF_CH[si], P.QF_MIDS[si],
        fb, j, 0, 0.0, P.MATRIX_STACK,
        St.A[A_NE_OPEN], St.A[A_LE_OPEN], St.A[A_SE_OPEN], St.A[A_GE_OPEN],
        pc, pdc, eq, cash, St.A[A_CORE_PNL],
        0.0, W.snap[3], W.snap[4], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        NAN, NAN, NAN, NAN, 0.0, fb, row_maps=P.ROW_MAPS,
        strategy_m2m=W.snap[0], strategy_mae=W.snap[1], strategy_mfe=W.snap[2],
        strategy_drawdown_dlr=W.snap[5], strategy_drawdown_bars=W.snap[6],
        fill_shares=fsh, position_side=float(P.SIDE[si]),
        strategy_bars_per_year=P.BPY[si], strategy_bars_per_quarter=P.BPQ[si],
        strategy_bars_per_month=P.BPM[si], strategy_bars_per_week=P.BPW[si],
        strategy_entries=float(St.SI[SI_PREV_ENTRIES, si]), strategy_exits=float(St.SI[SI_PREV_EXITS, si]),
        strategy_wins=float(St.SI[SI_PREV_WINS, si]), strategy_losses=float(St.SI[SI_PREV_LOSSES, si]),
        strategy_win_pct=St.SF[SF_PREV_WIN_PCT, si], strategy_loss_pct=St.SF[SF_PREV_LOSS_PCT, si],
        strategy_win_pct_alloc=St.SF[SF_PREV_WIN_PCT_ALLOC, si],
        strategy_loss_pct_alloc=St.SF[SF_PREV_LOSS_PCT_ALLOC, si],
        own_equity=own, account_equity=acct,
    )
    if not np.isfinite(v):
        _warn(St, np.int64(H_QTY_FINAL), si, j, t, v)
        return 0.0
    if not (v > 0.0):
        return 0.0
    sh = v
    if P.QTY_TYPE[si] != QT_SHARES:  # SB-8: QtyType units, at the clamp (order) price
        sh = _calc_shares(P, si, j, v, clamp_px, eq, cash)
    step = _qty_step(P, si, row, j)
    for rounds in range(2):
        if rounds == 1:
            if not (P.SIDE[si] > 0 and np.isfinite(clamp_px) and clamp_px > 0.0):
                break
            # the entry sizing budget: none for trackers or with allow_negative_free_cash
            if P.TRK[si]:
                budget = INF
            elif P.CAP:
                budget = _cap_budget(P, St, W, si)
            elif P.LEV:
                budget = _lev_budget(P, St, W, np.bool_(False))
            elif P.ALLOW_NEG_CASH:
                budget = INF
            elif P.SHARED:  # FTC-2: never above the live cash (``cash`` may be an earlier one)
                budget = pymin(cash, _strat_cash(P, St, si))
            else:  # CASH-9: a sleeve's clamp is the account's cash (RealTest)
                budget = St.A[A_CASH]
            sh = drop_dust(pymin(sh, budget / (clamp_px * _pv(P, j))), sh)
        if step > 0.0:
            q = sh / step
            if not np.isfinite(q):  # math.floor raises
                _fail(St, t, np.int64(ST_VALUE_ERROR), np.int64(0))
                return 0.0
            sh = round_to_step(sh, step)
    return sh


@njit(cache=True, inline="always")
def _runtime_setup_cell(P, St, W, t, si, j, lag):
    """One cell of the runtime pass (below)."""
    fb = t - lag
    if P.HAS_ENTRY_SRC[si]:
        fb = P.ENTRY_SRC[si][t, j]
    if t - lag < 0 or fb < 0:
        W.rt_sig[si, j] = False
        W.rt_score[si, j] = -INF
        return
    if P.RTE[si]:
        if P.GATED[si] and not _sig_bit(P, si, t, j):
            W.rt_sig[si, j] = False
        else:
            v = run_expr(P, St, W, P.RTE_CODE[si], P.RTE_CONST[si], si, j, fb, t)
            W.rt_sig[si, j] = np.isfinite(v) and v != 0.0
        if P.ANY_DS and P.DS_FLAG[si] and not P.DS_MAT[si][t, j]:  # DailySetup
            W.rt_sig[si, j] = False
    if P.RTS[si]:
        v = run_expr(P, St, W, P.RTS_CODE[si], P.RTS_CONST[si], si, j, fb, t)
        W.rt_score[si, j] = v if np.isfinite(v) else -INF


@njit(cache=True)
def _runtime_setups(P, St, W, t):
    """The loop's per-bar runtime pass: each runtime entry setup and setup score is
    evaluated for every symbol at its formula bar (the entry source row, else t - 1 when the
    entry context is shifted, else t). A setup counts only when finite and non-zero, behind
    any static gate; a non-finite score becomes -inf. OrderSum counts the working orders (RES-5)."""
    o = W.ss_outer
    o[V_ORDER_SRC] = OS_WORKING
    for si in range(P.S):
        if not (P.RTE[si] or P.RTS[si]):
            continue
        o[V_EQUITY] = _eq_base(P, St, si)  # @combined Equity and Cash inside Extern
        o[V_CASH] = _strat_cash(P, St, si)
        lag = 1 if P.ENTRY_SHIFTED[si] else 0
        if P.RTE[si] and P.GATED[si] and not P.RTS[si]:
            # a clear bit is False (one row fill, as the dense pass wrote it; SetupSum reads
            # W.rt_sig directly); only the set bits are evaluated
            W.rt_sig[si, :] = False
            for b in range(P.SIG.shape[2]):
                byte = P.SIG[si, t, b]
                if byte == 0:
                    continue
                for bit in range(8):
                    if not (byte >> (7 - bit)) & 1:
                        continue
                    j = b * 8 + bit
                    _runtime_setup_cell(P, St, W, t, si, j, lag)
            continue
        for j in range(P.N):
            _runtime_setup_cell(P, St, W, t, si, j, lag)
    o[V_ORDER_SRC] = OS_SCHED


@njit(cache=True)
def _pass_counts(P, St, W):
    """The PosCount / PendingCount a fill pass gives runtime quantities (W.cnt): the
    strategy's own counts (SB-3, RealTest S.Positions)."""
    for si in range(P.S):
        W.cnt[0, si] = _count(St.I, I_ACTIVE, si, P.N)
        W.cnt[1, si] = _count(St.I, I_PEND, si, P.N)


@njit(cache=True)
def _nc_bases(P, St, t, si, j):
    """_scheduled_next_close_quantity_context: the decision row's recorded sizing bases
    (eq, cash, source row, ok); a source without its history stops the kernel (the loop
    raises)."""
    src = P.EXEC_SRC[si][t, j]
    if src < 0:
        return 0.0, 0.0, np.int64(-1), True
    if src < P.START:  # NC-3: decided before the start: no order (the caller drops it)
        return 0.0, 0.0, np.int64(-1), False
    eq = St.NCH[0, src, si]
    cash = St.NCH[1, src, si]
    if src >= t or not (np.isfinite(eq) and np.isfinite(cash)):
        _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_NC_SOURCE))
        return 0.0, 0.0, np.int64(-1), False
    return eq, cash, np.int64(src), True


@njit(cache=True)
def _size_entry(P, St, W, t, si, j, order_px, exec_px, pc, pdc, nc):
    """_compute_entry_shares (non-frozen path). ``pc``/``pdc``: the counts a runtime
    quantity reads (negative: the strategy's live counts); ``nc``: a scheduled NextClose
    sizes from its decision row's recorded equity and cash."""
    W.qnf[si, j] = False
    eq_base = _eq_base(P, St, si)
    cash = _strat_cash(P, St, si)
    qb = t if P.QTY_FILL_BAR else entry_formula_bar(P, si, t, t, j)
    if nc and P.NC_FREEZE[si]:  # before the block check: the loop builds the context first
        eq1, cash1, src, ok = _nc_bases(P, St, t, si, j)
        if not ok:
            return 0.0
        if src >= 0:
            eq_base = eq1
            cash = cash1
            qb = t if P.QTY_FILL_BAR else src
    if _blocked(P, St, si):
        return 0.0
    q = _quantity(P, St, W, t, si, j, pc, pdc, qb, qb, eq_base, cash)
    if not np.isfinite(q):
        W.qnf[si, j] = True
        q = 0.0
    sh = _calc_shares(P, si, j, q, order_px, eq_base, cash)  # sized at the order price (native)
    return _size_tail(P, St, W, si, j, sh, exec_px, t)


@njit(cache=True)
def _size_tail(P, St, W, si, j, sh, exec_px, qr_row, frozen=False):
    """The shared tail of _compute_entry_shares: cash clip, QtyRound at row ``qr_row``
    (with the ceil/round budget fallback) and QtyMin. Frozen shares (``frozen``) start here
    and never round up past their own size."""
    if _blocked(P, St, si):
        return 0.0
    sized = sh
    if P.TRK[si]:
        budget = INF
    elif P.CAP:
        budget = _cap_budget(P, St, W, si)
    elif P.LEV:  # replaces the cash budget even when free cash may go negative
        budget = _lev_budget(P, St, W, np.bool_(True))
    elif P.ALLOW_NEG_CASH:
        budget = INF
    else:  # CASH-9: the account's cash, also for a separate-account sleeve (RealTest)
        budget = St.A[A_CASH]
    notional = exec_px * _pv(P, j)
    side = P.SIDE[si]
    if side > 0 and np.isfinite(exec_px) and exec_px > 0.0 and np.isfinite(budget):
        sh = drop_dust(pymin(sh, budget / notional), sh)  # a cash leftover's float artifact is no trade
    step = _qty_step(P, si, qr_row, j)
    mode = 0 if P.QR_DECLARED[si] else P.QR_MODE
    pre = sh
    if step > 0.0:
        if mode == 1 or mode == 2:
            if mode == 1:
                sh = round_to_step(pre, step, True)
            else:
                sh = round_to_step(pre, step, 2)
            if (side > 0 and np.isfinite(exec_px) and exec_px > 0.0 and np.isfinite(budget)
                    and sh * notional > budget):
                sh = round_to_step(pre, step)
        else:
            sh = round_to_step(pre, step)
        if frozen and sh > sized:
            sh = round_to_step(pre, step)
    if P.QMIN > 0.0 and sh < P.QMIN:
        sh = 0.0
    return sh


@njit(cache=True)
def _entry_rows(P, si, t, j):
    """The entry stop and limit at (t, j) and whether the order is a market order: an exact
    0 leg is absent, and a stop/limit order with only 0 legs is a market order (native
    c_limit0_*, c_stop0_*, c_stoplimit_*0_long; the loop's _entry_order_price)."""
    stop = _row_value(P.HAS_STOP_ROWS, P.STOP_ROWS, P.STOP_B2R, si, t, j)
    limit = _row_value(P.HAS_LIMIT_ROWS, P.LIMIT_ROWS, P.LIMIT_B2R, si, t, j)
    if P.SPLIT_CUM.shape[0]:
        # 8b C: set at the decision bar, in its units; the order rests in this bar's
        r_ = _split_r(P, t, entry_formula_bar(P, si, t, t, j), j)
        if stop != 0.0:
            stop = stop / r_
        if limit != 0.0:
            limit = limit / r_
    market = False
    if stop == 0.0 or limit == 0.0:
        if stop == 0.0:
            stop = NAN
        if limit == 0.0:
            limit = NAN
        market = not (np.isfinite(stop) or np.isfinite(limit))
    return stop, limit, market


@njit(cache=True)
def _lx_row(P, si, t, j):
    """An entry limit's extra move at (t, j); 8b C: set at the decision bar, in its units (the loop's
    _limit_extra_price)."""
    extra = _row_value(P.HAS_LX_ROWS, P.LX_ROWS, P.LX_B2R, si, t, j)
    if P.SPLIT_CUM.shape[0] and np.isfinite(extra):
        extra = extra / _split_r(P, t, entry_formula_bar(P, si, t, t, j), j)
    return extra


@njit(cache=True)
def _anchor(P, St, t, si, j, fallback):
    """_scheduled_order_price_anchor: each level takes the global step, then PriceRound."""
    stop, limit, _ = _entry_rows(P, si, t, j)
    if np.isfinite(stop):
        stop = _olevel(P, St, t, si, j, stop, P.SIDE[si], np.bool_(True))
    if np.isfinite(limit):
        limit = _olevel(P, St, t, si, j, limit, P.SIDE[si], np.bool_(False))
    order_bar = -1
    if P.HAS_ENTRY_SRC[si]:
        order_bar = P.ENTRY_SRC[si][t, j]
    else:
        mode = P.ENTRY_TIME[si]
        if mode == ET_THIS_CLOSE:
            order_bar = t
        elif mode == ET_NEXT_OPEN or mode == ET_NEXT_CLOSE or mode == ET_INTRADAY:
            order_bar = t - 1  # placed before the open: the prior close (RealTest OrderPrice)
        elif mode == ET_NONE and P.ENTRY_SHIFTED[si]:
            order_bar = t - 1  # D11: no EntryTime, set up on the prior bar: sent at its close (as NextOpen)
    order_px = NAN
    if order_bar >= 0 and order_bar < P.D:
        order_px = float(P.C[order_bar, j]) / _split_r(P, t, order_bar, j)  # 8b C: in this bar's units
    if np.isfinite(limit):
        return limit
    if np.isfinite(stop):
        return stop
    if np.isfinite(order_px) and order_px > 0.0:
        return order_px
    return fallback


# ---------------------------------------------------------------------------
# Entry trigger resolution (driver_entry_semantics.resolve_stop_limit_entry)
# ---------------------------------------------------------------------------


@njit(cache=True)
def _equiv(P, t, j, is_stop, field, market, trigger, ctrig, raw, expl_step, s_int, e):
    """float32 source-equivalence proof (driver_fill_math token authority)."""
    if f64_bits(trigger) != f64_bits(ctrig):
        return False
    if field == 0:
        cm = float(P.PXO[t, j])
    elif field == 1:
        cm = float(P.PXH[t, j])
    elif field == 2:
        cm = float(P.PXL[t, j])
    else:
        cm = float(P.C[t, j])
    if not (np.isfinite(ctrig) and np.isfinite(raw) and np.isfinite(cm)):
        return False
    m32 = np.float32(cm)
    if f64_bits(cm) != f64_bits(float(m32)):
        return False
    if f32_bits(np.float32(ctrig)) != f32_bits(m32):
        return False
    if f64_bits(raw) != f64_bits(cm):
        if not (np.isfinite(expl_step) and expl_step > 0.0):
            return False
        r = round_nearest(raw, expl_step, s_int, e)
        if f64_bits(r) != f64_bits(ctrig):
            return False
    return f64_bits(market) == f64_bits(cm)


@njit(cache=True)
def _qualifies(P, t, j, side, is_stop, field, market, trigger, ctx_on, ctrig, raw,
               expl_step, s_int, e):
    if np.isfinite(market) and np.isfinite(trigger):
        if is_stop:
            if (market >= trigger) if side > 0 else (market <= trigger):
                return True
        else:
            if (market <= trigger) if side > 0 else (market >= trigger):
                return True
    else:
        return False
    if not ctx_on:
        return False
    return _equiv(P, t, j, is_stop, field, market, trigger, ctrig, raw, expl_step, s_int, e)


@njit(cache=True)
def _resolve(P, St, t, si, j, side, stop, limit, extra, raw_stop, raw_limit, mode):
    """_resolve_stop_limit: returns (price, kind, class) with kind KIND_NONE if none."""
    if np.isfinite(stop):
        stop = _rt_round(P, St, t, si, j, stop)
    if np.isfinite(limit):
        limit = _rt_round(P, St, t, si, j, limit)
    ctx_on = P.F32 and (np.isfinite(stop) or np.isfinite(limit))
    c = _pr_code(P, si, t, j, stop if np.isfinite(stop) else limit)
    if P.PR_RTX[si]:  # a PriceRound matrix fallback step is no explicit tick
        c = np.int64(P.PR_XCODE[si][t, j])
    expl = P.PR_TAB[c] if c >= 0 else 0.0
    s_int = P.PR_TAB_SINT[c] if c >= 0 else np.int64(0)
    e = P.PR_TAB_E[c] if c >= 0 else np.int64(0)
    o = float(P.PHO[t, j])
    h = float(P.PXH[t, j])
    lo = float(P.PXL[t, j])
    c = float(P.PHC[t, j])
    ex = 0.0 if not np.isfinite(extra) else pymax(0.0, extra)
    if np.isfinite(stop) and np.isfinite(limit):
        # a stop-limit order (the loop's _resolve_stop_limit_order): the stop triggers it,
        # then it fills only within the limit
        if mode == ET_THIS_CLOSE or mode == ET_NEXT_CLOSE or mode == ET_NEXT_OPEN:
            at_close = mode != ET_NEXT_OPEN
            px = c if at_close else o
            fc = np.int64(3) if at_close else np.int64(0)
            if (_qualifies(P, t, j, side, np.bool_(True), fc, px, stop, ctx_on, stop, raw_stop, expl, s_int, e)
                    and _qualifies(P, t, j, side, np.bool_(False), fc, px, limit, ctx_on, limit, raw_limit, expl,
                                   s_int, e)):
                return px, KIND_STOP, CLS_CLOSE if at_close else CLS_OPEN
            return NAN, KIND_NONE, 0
        if not np.isfinite(o):
            return NAN, KIND_NONE, 0
        if _qualifies(P, t, j, side, np.bool_(True), np.int64(0), o, stop, ctx_on, stop, raw_stop, expl, s_int, e):
            if _qualifies(P, t, j, side, np.bool_(False), np.int64(0), o, limit, ctx_on, limit, raw_limit, expl,
                          s_int, e):
                return o, KIND_STOP, CLS_OPEN
            tpx = lo if side > 0 else h
            tfc = np.int64(2) if side > 0 else np.int64(1)
            touch = limit - ex if side > 0 else limit + ex
            if np.isfinite(tpx) and _qualifies(P, t, j, side, np.bool_(False), tfc, tpx, touch, ctx_on, limit,
                                               raw_limit, expl, s_int, e):
                return limit, KIND_LIMIT, CLS_INTRADAY
            return NAN, KIND_NONE, 0
        tpx = h if side > 0 else lo
        tfc = np.int64(1) if side > 0 else np.int64(2)
        within = stop <= limit if side > 0 else stop >= limit
        if within and np.isfinite(tpx) and _qualifies(P, t, j, side, np.bool_(True), tfc, tpx, stop, ctx_on, stop,
                                                      raw_stop, expl, s_int, e):
            return stop, KIND_STOP, CLS_INTRADAY
        return NAN, KIND_NONE, 0
    if mode == ET_THIS_CLOSE or mode == ET_NEXT_CLOSE:
        if np.isfinite(stop) and _qualifies(P, t, j, side, np.bool_(True), np.int64(3), c, stop, ctx_on, stop,
                                            raw_stop, expl, s_int, e):
            return c, KIND_STOP, CLS_CLOSE
        if np.isfinite(limit) and _qualifies(P, t, j, side, np.bool_(False), np.int64(3), c, limit, ctx_on, limit,
                                             raw_limit, expl, s_int, e):
            return c, KIND_LIMIT, CLS_CLOSE
        return NAN, KIND_NONE, 0
    if mode == ET_NEXT_OPEN:
        if np.isfinite(stop) and _qualifies(P, t, j, side, np.bool_(True), np.int64(0), o, stop, ctx_on, stop,
                                            raw_stop, expl, s_int, e):
            return o, KIND_STOP, CLS_OPEN
        if np.isfinite(limit) and _qualifies(P, t, j, side, np.bool_(False), np.int64(0), o, limit, ctx_on, limit,
                                             raw_limit, expl, s_int, e):
            return o, KIND_LIMIT, CLS_OPEN
        return NAN, KIND_NONE, 0
    if np.isfinite(stop):
        if side > 0 and np.isfinite(h) and _qualifies(P, t, j, side, np.bool_(True), np.int64(1), h, stop, ctx_on,
                                                      stop, raw_stop, expl, s_int, e):
            if np.isfinite(o) and _qualifies(P, t, j, side, np.bool_(True), np.int64(0), o, stop, ctx_on, stop,
                                             raw_stop, expl, s_int, e):
                return o, KIND_STOP, CLS_OPEN
            return stop, KIND_STOP, CLS_INTRADAY
        if side < 0 and np.isfinite(lo) and _qualifies(P, t, j, side, np.bool_(True), np.int64(2), lo, stop, ctx_on,
                                                       stop, raw_stop, expl, s_int, e):
            if np.isfinite(o) and _qualifies(P, t, j, side, np.bool_(True), np.int64(0), o, stop, ctx_on, stop,
                                             raw_stop, expl, s_int, e):
                return o, KIND_STOP, CLS_OPEN
            return stop, KIND_STOP, CLS_INTRADAY
    if np.isfinite(limit):
        if side > 0:
            touch = limit - ex
            if np.isfinite(o) and _qualifies(P, t, j, side, np.bool_(False), np.int64(0), o, limit, ctx_on, limit,
                                             raw_limit, expl, s_int, e):
                return o, KIND_LIMIT, CLS_OPEN
            if np.isfinite(lo) and _qualifies(P, t, j, side, np.bool_(False), np.int64(2), lo, touch, ctx_on, limit,
                                              raw_limit, expl, s_int, e):
                return limit, KIND_LIMIT, CLS_INTRADAY
        elif side < 0:
            touch = limit + ex
            if np.isfinite(o) and _qualifies(P, t, j, side, np.bool_(False), np.int64(0), o, limit, ctx_on, limit,
                                             raw_limit, expl, s_int, e):
                return o, KIND_LIMIT, CLS_OPEN
            if np.isfinite(h) and _qualifies(P, t, j, side, np.bool_(False), np.int64(1), h, touch, ctx_on, limit,
                                             raw_limit, expl, s_int, e):
                return limit, KIND_LIMIT, CLS_INTRADAY
    return NAN, KIND_NONE, 0


# ---------------------------------------------------------------------------
# Fills and closes
# ---------------------------------------------------------------------------


@njit(cache=True)
def _bars_held_asof(P, St, t, si, j, next_fill=0):
    e = St.I[I_ENTRY_BAR, si, j]
    if P.OWN_BARS[si]:  # strategy_clock.strategy_bar_numbers; next_fill 1: the exit fills at the symbol's next open or close from t on
        diff = (int(P.BAR_NO[si][t, j]) + next_fill) // 2 - int(P.BAR_NO[si][e, j]) // 2
    else:
        diff = int(P.ORD[t, j]) - int(P.ORD[e, j])
    return diff if diff > 0 else 0


@njit(cache=True)
def _group_entry_ok(P, St, W, t, si):
    """_group_entry_limit_reason: each rule of a group holding ``si``, in ascending group
    order, freezes its allowance at the period's first check; the first full group rejects."""
    GE = St.GE
    for r in range(P.GE_N):
        if not P.GE_MEM[r, si]:
            continue
        g = P.GE_GI[r]
        if np.isnan(GE[GE_ALLOW, g]):
            positions = 0
            for k in range(P.S):
                if P.GE_MEM[r, k]:
                    positions += _count(St.I, I_ACTIVE, k, P.N)
            W.ss_outer[V_POSCOUNT] = float(positions)
            allowance = run_expr(P, St, W, P.GE_CODE[r], P.GE_CONST[r], si, 0, t, t)
            if not np.isfinite(allowance) or allowance < 0.0 or allowance != np.floor(allowance):
                _fail(St, t, np.int64(ST_VALUE_ERROR), np.int64(0))
                return False
            GE[GE_ALLOW, g] = allowance
        if GE[GE_COUNT, g] >= GE[GE_ALLOW, g]:
            return False
    return True


@njit(cache=True)
def _expo_reason(P, long_new, short_new, eq, net_change):
    """The account exposure caps (weights scaled by ``eq``, as scale_exposure_caps) and
    the dollar investment caps; the net band is one-sided (exposure_caps_breached)."""
    cap_long, cap_short, min_net, max_net, cap_gross = (
        P.CAP_LONG, P.CAP_SHORT, P.MIN_NET, P.MAX_NET, P.CAP_GROSS)
    if P.WEIGHT:
        e = eq
        if not (np.isfinite(e) and e != 0.0):
            e = 1.0
        cap_long, cap_short, min_net, max_net, cap_gross = (
            cap_long * e, cap_short * e, min_net * e, max_net * e, cap_gross * e)
    if ((np.isfinite(cap_long) and cap_breached_above(long_new, cap_long))
            or (np.isfinite(cap_short) and cap_breached_above(-short_new, cap_short))
            or (np.isfinite(min_net) and net_change < 0.0 and cap_breached_below(long_new + short_new, min_net))
            or (np.isfinite(max_net) and net_change > 0.0 and cap_breached_above(long_new + short_new, max_net))
            or (np.isfinite(cap_gross) and cap_breached_above(long_new - short_new, cap_gross))):
        return "exposure_cap"
    if np.isfinite(P.MAX_INV) and cap_breached_above(long_new - short_new, P.MAX_INV):
        return "max_invested"
    if np.isfinite(P.MAX_LINV) and cap_breached_above(long_new, P.MAX_LINV):
        return "max_long_invested"
    if np.isfinite(P.MAX_SINV) and cap_breached_above(-short_new, P.MAX_SINV):
        return "max_short_invested"
    return ""


@njit(cache=True)
def _expo_blocked(P, long_new, short_new, eq, net_change):
    return _expo_reason(P, long_new, short_new, eq, net_change) != ""


@njit(cache=True)
def _eg_breach(P, lv0, sv0, g, added):
    """exposure_group_cap_breach_reason is not None (commit check)."""
    lv = lv0 + (added if added > 0.0 else 0.0)
    sv = sv0 + (added if added < 0.0 else 0.0)
    return (cap_breached_above(lv, P.EG_CAP[g, 0]) or cap_breached_above(-sv, P.EG_CAP[g, 1])
            or (added > 0.0 and cap_breached_above(lv + sv, P.EG_CAP[g, 2]))
            or (added < 0.0 and cap_breached_below(lv + sv, -P.EG_CAP[g, 2]))
            or cap_breached_above(lv - sv, P.EG_CAP[g, 3]))


@njit(cache=True)
def _fill_gate(P, St, W, t, si, j, sh, raw, ex, qref_in, add, sl, quoted, quote):
    """The enforce_constraints block of _check_and_commit_fill (Python selectors): symbol cap,
    exposure and dollar caps, MinFreeCash with the commission quote, new-entry caps.
    Returns (passes, commission quote)."""
    A = St.A
    side = P.SIDE[si]
    op = P.ORDER_PRICE[si]
    qref = qref_in if (op and np.isfinite(qref_in) and qref_in > 0.0) else raw
    expo_px = qref if op else ex
    pos_val_new = ((float(side) * sh) * expo_px) * _pv(P, j)
    long_new = A[A_LONG_OPEN] + (pos_val_new if pos_val_new > 0.0 else 0.0)
    short_new = A[A_SHORT_OPEN] + (pos_val_new if pos_val_new < 0.0 else 0.0)
    if np.isfinite(P.SYMCAP):
        # E.4: real rows only, packed in order (a zeroed tracker row regroups npsum)
        m = 0
        for k in range(P.S):
            if not P.TRK[k]:
                W.symbuf[m] = _eside(P, St, k, j) * St.F[F_SHARES, k, j]
                m += 1
        q = npsum(W.symbuf, m)
        projected = abs(((q + float(side) * sh) * expo_px) * _pv(P, j))
        if projected > pymax(0.0, A[A_EQ_MTM]) * P.SYMCAP + 1e-12:
            _fill_refuse(P, St, t, si, j, "max_symbol_exposure")
            return False, 0.0
    reason = _expo_reason(P, long_new, short_new, A[A_EQ_MTM], pos_val_new)
    if reason:
        _fill_refuse(P, St, t, si, j, reason)
        return False, 0.0
    cost = abs(sh * ex) * _pv(P, j)
    if P.FEE_COMMISSION and not quoted:
        quote = _fill_commission(P, St, t, si, j, sh, ex, np.bool_(False), 0, t, sl)
    cost += quote
    if P.MIN_FREE_CASH > 0.0 and (_strat_cash(P, St, si) - cost) < P.MIN_FREE_CASH:
        _fill_refuse(P, St, t, si, j, "min_free_cash")
        return False, quote
    if not add:  # a spill remainder adding to its position is no new entry
        if St.AI[AI_NEW_ENTRIES] >= P.MAX_NEW:
            _fill_refuse(P, St, t, si, j, "max_new_entries")
            return False, quote
        if St.SI[SI_NEW_ENTRIES, si] >= P.MAX_NEW_STRAT:
            _fill_refuse(P, St, t, si, j, "max_new_entries_per_strategy")
            return False, quote
        if P.MSC > 0 and St.CC[P.CAT_IDS[j]] >= P.MSC:  # B.2
            _fill_refuse(P, St, t, si, j, "max_same_cat")
            return False, quote
    for g in range(P.EG_N):  # B.1
        if P.EG_MEM[g, si] and _eg_breach(P, St.EG[EG_L, g], St.EG[EG_S, g], g, pos_val_new):
            _fill_refuse(P, St, t, si, j, "exposure_group_cap")
            return False, quote
    return True, quote


@njit(cache=True)
def _spill_bind(P, St, t, si, j):
    """_bind_scheduled_spill_expiry: a clocked strategy's remainder expires with the
    current bar's owner period."""
    if not P.HAS_EXEC_SRC[si]:
        return
    e = P.EXPIRY[si][t, j]
    if e < 0:  # the loop raises RuntimeError
        _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(0))
        return
    St.I[I_P_OWNER_EXP, si, j] = e


@njit(cache=True)
def _spill_stamp(P, St, t, si, j, anc, ok):
    """SPILL-7: a scheduled order's remainder is a working order of its own: its creation
    bar (QtyRound row, priority) and QtyPrice reference are this order's, and a clocked
    one is bound to this owner period when no slice filled (a slice binds it)."""
    if not (P.SPILL and St.F[F_P_UNFILLED, si, j] != 0.0):
        return
    St.I[I_P_PRIO, si, j] = t * 1_000_000 + St.AI[AI_ORDER_COUNTER]
    St.AI[AI_ORDER_COUNTER] += 1
    St.F[F_P_QREF, si, j] = anc if P.ORDER_PRICE[si] else NAN
    if not ok:
        if St.I[I_ACTIVE, si, j] == 0:
            St.F[F_E_FRAC_ALLOC, si, j] = _qf_nc_bases(P, St, t, si, j, _strat_cash(P, St, si))[0]
        _spill_bind(P, St, t, si, j)


@njit(cache=True)
def _spill_cancel(St, si, j):
    """Drop a carried remainder (its prices, priority and owner row stay)."""
    St.F[F_P_UNFILLED, si, j] = 0.0
    St.I[I_PEND, si, j] = 0
    St.F[F_P_SHARES, si, j] = 0.0
    St.I[I_PEND_AGE, si, j] = 0


@njit(cache=True)
def _spill_keep_prices(P, St, t, si, j):
    """A scheduled fill that left a remainder stores the plan's rounded prices."""
    raw_stop, raw_limit, _ = _entry_rows(P, si, t, j)
    extra = _lx_row(P, si, t, j)
    St.F[F_P_STOP, si, j] = (_olevel(P, St, t, si, j, raw_stop, P.SIDE[si], np.bool_(True))
                             if np.isfinite(raw_stop) else raw_stop)
    St.F[F_P_LIMIT, si, j] = (_olevel(P, St, t, si, j, raw_limit, P.SIDE[si], np.bool_(False))
                              if np.isfinite(raw_limit) else raw_limit)
    St.F[F_P_EXTRA, si, j] = pymax(0.0, extra) if np.isfinite(extra) else NAN


@njit(cache=True)
def _spill_carry(P, St):
    """Remainders become (or stay) working orders after the bar's fills; with the cancel
    policy a remainder whose first slice filled is dropped instead."""
    I = St.I
    F = St.F
    if P.CANCEL_REM:
        for si in range(P.S):
            for j in range(P.N):
                if F[F_P_UNFILLED, si, j] != 0.0 and I[I_ACTIVE, si, j] != 0:
                    _spill_cancel(St, si, j)
    for si in range(P.S):
        for j in range(P.N):
            u = F[F_P_UNFILLED, si, j]
            if u != 0.0:
                new = I[I_PEND, si, j] == 0
                I[I_PEND, si, j] = 1
                F[F_P_SHARES, si, j] = u
                if new and I[I_PEND_AGE, si, j] <= 0:
                    I[I_PEND_AGE, si, j] = 1


@njit(cache=True)
def _spill_add(P, St, W, t, si, j, sh, raw, ex, qref, op, quoted, quote, pos_val_new, long_new, short_new, rem, sl):
    """A spill remainder filling into its open position: blended basis and shares, the fill's
    cash and commission, the exposure books and the budget; the holding clock, watermarks,
    entry bar and entry counts stay."""
    F = St.F
    A = St.A
    side = P.SIDE[si]
    pv = P.PV
    trk = P.TRK[si]
    old = F[F_SHARES, si, j]
    new = old + sh
    if new > 0.0:
        old_fp = F[F_FILL, si, j]
        old_ex = F[F_FILL_EXEC, si, j]
        old_raw = F[F_E_RAW, si, j]
        old_q = F[F_E_QPX, si, j]
        add_fp = raw if P.FILL_PRE_FEE else ex
        if np.isfinite(old_fp):
            F[F_FILL, si, j] = ((old * old_fp) + (sh * add_fp)) / new
        if np.isfinite(old_ex):
            F[F_FILL_EXEC, si, j] = ((old * old_ex) + (sh * ex)) / new
        if np.isfinite(old_raw):
            F[F_E_RAW, si, j] = ((old * old_raw) + (sh * raw)) / new
        if op and np.isfinite(old_q):
            F[F_E_QPX, si, j] = ((old * old_q) + (sh * qref)) / new
    F[F_SHARES, si, j] = new
    F[F_ENTRY_QTY, si, j] = F[F_ENTRY_QTY, si, j] + sh
    if not trk:
        principal = ((-(float(side) * sh)) * ex) * _pv(P, j)
        A[A_CASH] = A[A_CASH] + principal
        if P.LEDGER or P.PNL:
            _ledger(P, St, t, LEDGER_PRINCIPAL, principal, 0.0, 0.0, si, j)
        if not P.SHARED:
            St.SF[SF_CASH, si] = St.SF[SF_CASH, si] + principal
    if P.FEE_COMMISSION:
        comm = quote if quoted else _fill_commission(P, St, t, si, j, sh, ex, np.bool_(False), 0, t, sl)
        if not trk:
            A[A_CASH] = A[A_CASH] - comm
            if P.LEV or P.CAP:  # the equity it removed comes off the bar's buying power
                W.a3[0] += comm
                W.a3[2 + si] += comm
            if P.LEDGER or P.PNL:
                _ledger(P, St, t, LEDGER_FEE, -comm, -comm, 0.0, si, j)
            if not P.SHARED:
                St.SF[SF_CASH, si] = St.SF[SF_CASH, si] - comm
        F[F_E_COMM, si, j] = F[F_E_COMM, si, j] + comm
        St.SF[SF_CUM_COMM, si] += comm
    if not trk:
        A[A_LONG_OPEN] = long_new
        A[A_SHORT_OPEN] = short_new
        for g in range(P.EG_N):
            if P.EG_MEM[g, si]:
                if pos_val_new > 0.0:
                    St.EG[EG_L, g] += pos_val_new
                else:
                    St.EG[EG_S, g] += pos_val_new
        W.vcons[j] += abs(sh)
    F[F_P_UNFILLED, si, j] = float(side) * rem
    if rem > 0.0:
        _spill_bind(P, St, t, si, j)


@njit(cache=True)
def _trade_value(P, St, W, t, si, j, raw, exiting, bars, open_phase, entry_anchor):
    code = P.XVT_CODE[si] if exiting else P.EVT_CODE[si]
    if not code.size:
        return 0.0
    consts = P.XVT_CONST[si] if exiting else P.EVT_CONST[si]
    fb = (max(0, t - 1) if open_phase else t) if exiting else entry_formula_bar(P, si, t, t, j)
    o = W.ss_outer
    o[:] = 0.0
    o[V_NETEXP] = St.A[A_NE_OPEN]
    o[V_LONGEXP] = St.A[A_LE_OPEN]
    o[V_SHORTEXP] = St.A[A_SE_OPEN]
    o[V_GROSSEXP] = St.A[A_GE_OPEN]
    o[V_POSCOUNT] = float(_count(St.I, I_ACTIVE, si, P.N))
    o[V_PENDCOUNT] = float(_count(St.I, I_PEND, si, P.N))
    o[V_EQUITY] = St.A[A_EQ_OPEN]
    o[V_CASH] = St.A[A_CASH]
    o[V_BARS_HELD] = float(bars) if exiting else 0.0
    o[V_FILL_PRICE] = (entry_anchor if not exiting and np.isfinite(entry_anchor)
                       else float(P.C[fb, j]) if not exiting and P.ENTRY_TIME[si] == ET_NEXT_OPEN else raw)
    o[V_POS_SHARES] = St.F[F_SHARES, si, j] if exiting else 0.0
    return run_expr(P, St, W, code, consts, si, j, fb, t)


@njit(cache=True)
def _latest_reason_unsettled(St, t):
    if St.TV_REASON.size:
        _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(0))
        return True
    return False


@njit(cache=True)
def _entry_dollar_flat(P, St, W, t, si, j, bar, fsh, ops, vals, ch, mids):
    _sizing_snapshot(P, St, W, t, si, bar, P.QSNAP[si, 0])
    own, account = _own_account(P, St, W, t, si, bar, P.QSNAP[si, 0])
    return eval_flatexpr_scalar(
        ops, vals, ch, mids,
        bar, j, 0, 0.0, P.MATRIX_STACK,
        St.A[A_NE_OPEN], St.A[A_LE_OPEN], St.A[A_SE_OPEN], St.A[A_GE_OPEN],
        _count(St.I, I_ACTIVE, si, P.N), _count(St.I, I_PEND, si, P.N),
        _eq_base(P, St, si), _strat_cash(P, St, si), St.A[A_CORE_PNL],
        0.0, W.snap[3], W.snap[4], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        NAN, NAN, NAN, NAN, 0.0, bar, row_maps=P.ROW_MAPS,
        strategy_m2m=W.snap[0], strategy_mae=W.snap[1], strategy_mfe=W.snap[2],
        strategy_drawdown_dlr=W.snap[5], strategy_drawdown_bars=W.snap[6],
        own_equity=own, account_equity=account,
        fill_shares=fsh,
        position_side=float(P.SIDE[si]),
        strategy_bars_per_year=P.BPY[si], strategy_bars_per_quarter=P.BPQ[si],
        strategy_bars_per_month=P.BPM[si], strategy_bars_per_week=P.BPW[si],
        strategy_entries=float(St.SI[SI_PREV_ENTRIES, si]), strategy_exits=float(St.SI[SI_PREV_EXITS, si]),
        strategy_wins=float(St.SI[SI_PREV_WINS, si]), strategy_losses=float(St.SI[SI_PREV_LOSSES, si]),
        strategy_win_pct=St.SF[SF_PREV_WIN_PCT, si], strategy_loss_pct=St.SF[SF_PREV_LOSS_PCT, si],
        strategy_win_pct_alloc=St.SF[SF_PREV_WIN_PCT_ALLOC, si],
        strategy_loss_pct_alloc=St.SF[SF_PREV_LOSS_PCT_ALLOC, si])


@njit(cache=True)
def _futures_margin(P, St, W, t, si, j, frozen=True, unavailable=False):
    if not St.FCM.size:
        return 0.0
    if frozen and np.isfinite(St.FCM[1, si, j]):
        return St.FCM[1, si, j]
    value = P.FM_DEFAULT[j] if P.FM_DEFAULT.size else 0.0
    bar = entry_formula_bar(P, si, t, t, j)
    if P.FM_AST[si]:
        fsh = abs(St.F[F_SHARES, si, j]) if St.I[I_ACTIVE, si, j] != 0 else 0.0
        value = _entry_dollar_flat(P, St, W, t, si, j, bar, fsh,
                                  P.FM_OPS[si], P.FM_VALS[si], P.FM_CH[si], P.FM_MIDS[si])
    elif P.FM_CODE[si].size:
        o = W.ss_outer
        o[V_NETEXP] = St.A[A_NE_OPEN]
        o[V_LONGEXP] = St.A[A_LE_OPEN]
        o[V_SHORTEXP] = St.A[A_SE_OPEN]
        o[V_GROSSEXP] = St.A[A_GE_OPEN]
        o[V_POSCOUNT] = _count(St.I, I_ACTIVE, si, P.N)
        o[V_PENDCOUNT] = _count(St.I, I_PEND, si, P.N)
        o[V_EQUITY] = _eq_base(P, St, si)
        o[V_CASH] = _strat_cash(P, St, si)
        o[V_BARS_HELD] = 0.0
        o[V_FILL_PRICE] = 0.0
        o[V_ORDER_SRC] = OS_WORKING_OTHER
        value = run_expr(P, St, W, P.FM_CODE[si], P.FM_CONST[si], si, j, bar, t)
        o[V_ORDER_SRC] = OS_SCHED
    if not np.isfinite(value):
        if unavailable and value != value:
            return value  # n/a at the decision: the allocator drops the setup
        raise ValueError("FuturesMargin must evaluate to a finite dollar amount")
    return value


@njit(cache=True)
def _blend_futures_margin(old_sh, old_unit, add_sh, add_unit):
    weighted = (old_sh * old_unit + add_sh * add_unit) / (old_sh + add_sh)
    if (old_unit == 0.0) != (add_unit == 0.0) or (old_unit != 0.0 and weighted == 0.0):
        raise ValueError("FuturesMargin add mixes principal fallback and collateral or cancels signed collateral; native behavior is unsettled")
    return weighted


@njit(cache=True)
def _futures_cash(P, St, W, only, group, use_rel, cash):
    # a tracker scope (Benchmark) is isolated: its own positions on its own capital
    iso = only >= 0 and P.TRK[only]
    compound = False
    capital = P.INIT_CAPITAL if P.SHARED and not iso else 0.0
    for si in range(P.S):
        scoped = si == only if only >= 0 else (P.CAP_MEM[group, si] if group >= 0 else not P.TRK[si])
        if scoped and P.RT_COMPOUNDED.size and P.RT_COMPOUNDED[si]:
            compound = True
        if (iso or not P.SHARED) and scoped:
            capital += P.INIT[si]
    value = cash if compound else capital
    for si in range(P.S):
        if iso or (not P.SHARED and only >= 0):
            member = si == only
        elif P.SHARED or group < 0:
            member = not P.TRK[si]
        else:
            member = P.CAP_MEM[group, si]
        if not member:
            continue
        for j in range(P.N):
            if St.I[I_ACTIVE, si, j] == 0:
                continue
            sh = abs(St.F[F_SHARES, si, j])
            side = _eside(P, St, si, j)
            principal = float(side) * sh * St.F[F_FILL_EXEC, si, j] * _pv(P, j)
            unit = St.FCM[0, si, j] if St.FCM.size else 0.0
            # a held short without collateral adds no cash, like a released position
            released = (use_rel and W.rel[si, j]) or (unit == 0.0 and side < 0)
            if compound:
                if unit != 0.0 or released:
                    value += principal
            elif unit == 0.0 and not released:
                value -= principal
            if unit != 0.0 and not released:
                value -= sh * unit
    return value


@njit(cache=True)
def _entry_fill_qty(P, W, t, si, j, sh):
    """What _commit_entry fills of an order for sh shares; size-priced costs read this."""
    if not P.MVP > 0.0 or P.TRK[si]:
        return sh
    vol = P.VOL[t, j]
    if not (np.isfinite(vol) and vol > 0.0):
        vol = 0.0  # SPILL-10
    return pymin(sh, pymax(0.0, vol * P.MVP - W.vcons[j]) if P.SPILL else vol * P.MVP)


@njit(cache=True)
def _entry_fee_quote(shares, context, warn_nonfinite=False):
    P, St, t, si, j, ex, sl, frozen, add = context
    # Frozen fills normally quote after booking principal and opening the slot.
    principal_delta = -shares * ex * _pv(P, j) if frozen else 0.0
    # Trial quantities can take a formula outside its domain. Only the
    # requested and accepted fill quotes use the bar's warning reserve.
    return _fill_commission(P, St, t, si, j, shares, ex, np.bool_(False), 0, t, sl,
                            warn_nonfinite, principal_delta, frozen and not add)


@njit(cache=True)
def _entry_cash_clip(shares, cash, price, point_value, step, minimum, context):
    """entry_cash.cash_clip_with_fee with the entry quote called directly: a function argument
    would make every caller uncacheable, so each new process would recompile the kernel."""
    high = shares
    for _ in range(8 if step > 0.0 else 0):
        candidate = round_to_step(np.nextafter(high, 0.0), step)
        if candidate <= 0.0 or candidate < minimum:
            return 0.0, 0.0
        fee = _entry_fee_quote(candidate, context, False)
        if cash - candidate * price * point_value >= fee:
            return candidate, fee
        high = candidate
    low, fee_at_low = 0.0, 0.0
    for _ in range(54):
        candidate = low + (high - low) * 0.5
        if step > 0.0:
            candidate = round_to_step(candidate, step)
        if candidate <= low or candidate >= high:
            break
        fee = _entry_fee_quote(candidate, context, False)
        if cash - candidate * price * point_value >= fee:
            low, fee_at_low = candidate, fee
        else:
            high = candidate
    if low < minimum or drop_dust(low, shares) == 0.0:
        return 0.0, 0.0
    return low, fee_at_low


@njit(cache=True)
def _commit_entry(P, St, W, t, si, j, sh, raw, ex, kind, qref_in, enforce, qty_round_row=-1):
    """_check_and_commit_fill: the frozen RealTest path, or with ``enforce`` the
    constraint block (Python selectors). Returns False, with nothing changed,
    when the bar has no executable volume, a StatsGroup MaxEntries allowance is used
    up, or a constraint rejects the fill. A tracker skips the volume gate and every
    account constraint, moves no cash and no account exposure, and books its commission
    only in its own totals."""
    trk = P.TRK[si]
    if _blocked(P, St, si):
        _fill_refuse(P, St, t, si, j, "capital_sizing_equity_nonpositive" if St.AI[AI_BLOCKED] else "maintenance_exposure_gate")
        _latest_reason_unsettled(St, t)
        return False
    if not trk and not _volume_ok(P, t, si, j):
        _fill_refuse(P, St, t, si, j, "zero_volume")
        _latest_reason_unsettled(St, t)
        return False
    add = P.SPILL and St.I[I_ACTIVE, si, j] != 0  # a spill remainder adding to its position
    if not add and P.GE_N > 0 and not _group_entry_ok(P, St, W, t, si):
        for rule in range(P.GE_N):
            g = P.GE_GI[rule]
            if P.GE_MEM[rule, si] and St.GE[GE_COUNT, g] >= St.GE[GE_ALLOW, g]:
                _refuse(P, St, t, si, j, REJ_CAPACITY, "max_entries", g)
                break
        _latest_reason_unsettled(St, t)
        return False
    rem = 0.0
    if P.MVP > 0.0 and not trk:
        vol = P.VOL[t, j]
        if not (np.isfinite(vol) and vol > 0.0):
            vol = 0.0  # SPILL-10: zero or NaN volume is a zero budget
        if P.SPILL:  # the bar's remaining budget; the rest is carried
            avail = pymax(0.0, vol * P.MVP - W.vcons[j])
            req = sh
            sh = pymin(req, avail)
            rem = pymax(0.0, req - sh)
            if sh <= 0.0:
                St.F[F_P_UNFILLED, si, j] = float(P.SIDE[si]) * rem
                _fill_refuse(P, St, t, si, j, "volume_exhausted")
                return False
        else:  # truncate to the volume participation cap
            sh = pymin(sh, vol * P.MVP)
            if sh <= 0.0:
                _fill_refuse(P, St, t, si, j, "zero_volume")
                return False
    quote = 0.0
    sl = _sl_kind(kind)
    quoted = (P.FEE_COMMISSION and not trk and P.SIDE[si] > 0
              and (P.LEV or P.CAP or not P.ALLOW_NEG_CASH)
              and np.isfinite(ex) and ex > 0.0
              and (P.COMM_AST[si] or P.FIXED[si] != 0.0 or P.ENTRY_RATE[si] != 0.0))
    if quoted:
        context = (P, St, t, si, j, ex, sl, not enforce, add)
        cash = St.A[A_CASH]
        # the principal and the commission fit the budget left at the open book (_leverage_clip_frozen's)
        if P.CAP:
            run_lv, run_base = W.lvrun[0], W.lvrun[1]
            W.lvrun[0] = NAN
            W.lvrun[1] = NAN
            cash = _cap_budget(P, St, W, si)
            W.lvrun[0] = run_lv
            W.lvrun[1] = run_base
        elif P.LEV:
            eq = St.A[A_EQ_OPEN] if np.isfinite(St.A[A_EQ_OPEN]) else St.A[A_CASH]
            cash = pymax(0.0, eq * P.MAXLEV - (St.A[A_LONG_OPEN] + W.a3[0]))
        point_value = _pv(P, j)
        quote = _entry_fee_quote(sh, context, True)
        if quote != 0.0 and cash - sh * ex * point_value < quote:
            step = _qty_step(P, si, t if qty_round_row < 0 else qty_round_row, j)
            sh, quote = _entry_cash_clip(sh, cash, ex, point_value, step, P.QMIN, context)
            if sh <= 0.0:
                _zero_size_refuse(P, St, W, t, si, j, "qty_zero_after_sizing")
                return False
            if P.COMM_AST[si]:
                quote = _entry_fee_quote(sh, context, True)
    gated = enforce and not trk
    if gated:
        ok, quote = _fill_gate(P, St, W, t, si, j, sh, raw, ex, qref_in, add, sl, quoted, quote)
        if not ok:
            _latest_reason_unsettled(St, t)
            return False
        quoted = True
    if P.ACCOUNT_CHECK and not np.isfinite(sh):
        _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_NAN_SHARES))
        return False
    F = St.F
    I = St.I
    A = St.A
    side = P.SIDE[si]
    pv = P.PV
    cash_before = _strat_cash(P, St, si)
    op = P.ORDER_PRICE[si]
    qref = qref_in if (op and np.isfinite(qref_in) and qref_in > 0.0) else raw
    # a filled position's committed value is what it cost: later caps and the buying power read it (decided
    # rule); only this candidate's own check (_fill_gate) reads its order price
    pos_val_new = ((float(side) * sh) * ex) * _pv(P, j)
    long_new = A[A_LONG_OPEN] + (pos_val_new if pos_val_new > 0.0 else 0.0)
    short_new = A[A_SHORT_OPEN] + (pos_val_new if pos_val_new < 0.0 else 0.0)
    if add:
        if St.FCM.size:
            old_sh = abs(F[F_SHARES, si, j])
            St.FCM[0, si, j] = _blend_futures_margin(old_sh, St.FCM[0, si, j], sh, _futures_margin(P, St, W, t, si, j))
        _spill_add(P, St, W, t, si, j, sh, raw, ex, qref, op, quoted, quote, pos_val_new, long_new, short_new, rem, sl)
        return True
    # F1: a latent market order's own price, frozen at its signal bar (its slot is held until it fills)
    latent_opx = _latent_order_price(P, St, si, j) if I[I_LAT, si, j] != 0 else NAN
    if St.TV_IN.size:
        entry_anchor = latent_opx if P.ENTRY_TIME[si] == ET_NEXT_OPEN else NAN  # as a NextOpen order's C[fb]
        if kind == KIND_LIMIT or kind == KIND_STOP:
            entry_anchor = (F[F_P_LIMIT, si, j] if kind == KIND_LIMIT else F[F_P_STOP, si, j]) if I[I_PEND, si, j] else _anchor(P, St, t, si, j, raw)
        St.TV_IN[si, j] = _trade_value(P, St, W, t, si, j, raw, False, 0, False, entry_anchor)
    if St.FCM.size:
        St.FCM[0, si, j] = _futures_margin(P, St, W, t, si, j)
    I[I_ACTIVE, si, j] = 1
    _reset_previous_exit_levels(St, si, j)
    I[I_SX_STOP_KEY, si, j] = -1
    I[I_SX_LIMIT_KEY, si, j] = -1
    F[F_SX_STOP_PX, si, j] = NAN
    F[F_SX_LIMIT_PX, si, j] = NAN
    F[F_SX_STOP_Q, si, j] = 1.0
    F[F_SX_LIMIT_Q, si, j] = 1.0
    F[F_SHARES, si, j] = sh
    fill = raw if P.FILL_PRE_FEE else ex
    F[F_FILL, si, j] = fill
    F[F_FILL_EXEC, si, j] = ex
    I[I_BARS_HELD, si, j] = 1
    wm = fill if np.isfinite(fill) else NAN
    F[F_HI, si, j] = wm
    F[F_LO, si, j] = wm
    F[F_HI_PREV, si, j] = wm  # the prior-close snapshot intrabar stops read starts at the entry (Q2)
    F[F_LO_PREV, si, j] = wm
    close_fill = (P.ENTRY_TIME[si] == ET_THIS_CLOSE or P.ENTRY_TIME[si] == ET_NEXT_CLOSE
                  or (P.ENTRY_TIME[si] == ET_NONE and P.POM_CLOSE and kind == KIND_MARKET))
    close_fill = close_fill and I[I_LAT, si, j] == 0
    close = raw if close_fill and np.isfinite(raw) else NAN
    F[F_CHI, si, j] = close
    F[F_CLO, si, j] = close
    F[F_CHI_PREV, si, j] = close
    F[F_CLO_PREV, si, j] = close
    I[I_ENTRY_BAR, si, j] = t
    F[F_ENTRY_QTY, si, j] = sh
    F[F_MAE, si, j] = 0.0
    F[F_MFE, si, j] = 0.0
    F[F_MAE_PREV, si, j] = 0.0
    F[F_MFE_PREV, si, j] = 0.0
    I[I_EXIT_NUM, si, j] = 0
    I[I_E_KIND, si, j] = kind
    F[F_E_RAW, si, j] = raw
    F[F_E_QPX, si, j] = qref if op else NAN
    # D3: a working order's own price (by fill kind), for its attached exits on this bar (_eval_intrabar_exits)
    F[F_E_OPX, si, j] = latent_opx  # NaN unless a latent order fills (F1)
    if I[I_PEND, si, j] != 0 and (kind == KIND_LIMIT or kind == KIND_STOP):
        F[F_E_OPX, si, j] = F[F_P_LIMIT, si, j] if kind == KIND_LIMIT else F[F_P_STOP, si, j]
    St.SI[SI_CUR_ENTRIES, si] += 1
    if not trk:
        principal = ((-(float(side) * sh)) * ex) * _pv(P, j)
        A[A_CASH] = A[A_CASH] + principal
        if not P.SHARED:
            St.SF[SF_CASH, si] = St.SF[SF_CASH, si] + principal
        if P.LEDGER or P.PNL:
            _ledger(P, St, t, LEDGER_PRINCIPAL, principal, 0.0, 0.0, si, j)
    comm = 0.0
    if P.FEE_COMMISSION:
        if quoted:
            comm = quote
        else:
            comm = _fill_commission(P, St, t, si, j, sh, ex, np.bool_(False), 0, t, sl)
        if not trk:
            A[A_CASH] = A[A_CASH] - comm
            if not P.SHARED:
                St.SF[SF_CASH, si] = St.SF[SF_CASH, si] - comm
            if P.LEDGER or P.PNL:
                _ledger(P, St, t, LEDGER_FEE, -comm, -comm, 0.0, si, j)
            if P.LEV or P.CAP:  # the equity it removed comes off the bar's buying power (A3 offset)
                W.a3[0] += comm
                W.a3[2 + si] += comm
        St.SF[SF_CUM_COMM, si] += comm
    F[F_E_COMM, si, j] = comm
    if op and P.COMBINED and not trk:
        basis = A[A_EQ_BASE]
    elif op:
        basis = St.SF[SF_EQ_BASE, si]
    else:
        basis = St.SF[SF_EQ_LIVE, si]
    if not np.isfinite(basis) or basis <= 0.0:
        basis = cash_before if np.isfinite(cash_before) else 0.0
    F[F_E_ALLOC, si, j] = pymax(0.0, basis)
    fraction_basis = basis
    if P.COMBINED and P.ALLOC_BASIS[si] == 0 and not trk and not op:
        frozen = F[F_E_FRAC_ALLOC, si, j]
        frozen_order = add or I[I_LAT, si, j] != 0 or (I[I_PEND, si, j] != 0 and not P.QP_FILL[si])
        if frozen_order and np.isfinite(frozen) and frozen > 0.0:
            fraction_basis = frozen
        else:
            fraction_basis = _qf_nc_bases(P, St, t, si, j, cash_before)[0]
        if not np.isfinite(fraction_basis) or fraction_basis <= 0.0:
            fraction_basis = basis
    F[F_E_FRAC_ALLOC, si, j] = pymax(0.0, fraction_basis)
    if not trk:
        St.AI[AI_NEW_ENTRIES] += 1
    St.SI[SI_NEW_ENTRIES, si] += 1
    for r in range(P.GE_N):
        if P.GE_MEM[r, si]:
            St.GE[GE_COUNT, P.GE_GI[r]] += 1.0
    if not trk:
        A[A_LONG_OPEN] = long_new
        A[A_SHORT_OPEN] = short_new
        if P.SPILL:  # the budget this fill used, and the carried remainder
            W.vcons[j] += abs(sh)
            F[F_P_UNFILLED, si, j] = float(side) * rem
            if rem > 0.0:
                _spill_bind(P, St, t, si, j)
        if P.MSC > 0:
            St.CC[P.CAT_IDS[j]] += 1
        for g in range(P.EG_N):
            if P.EG_MEM[g, si]:
                if pos_val_new > 0.0:
                    St.EG[EG_L, g] += pos_val_new
                else:
                    St.EG[EG_S, g] += pos_val_new
    return True


@njit(cache=True)
def _part_leg_shares(P, si, t, j, total, pct):
    """W2-0b R1 (driver _part_leg_shares): a part ExitStop / ExitLimit sells whole lots of the strategy's entry
    step, rounded down; a whole leg (pct 1) is never rounded."""
    if pct <= 0.0 or pct >= 1.0 or total <= 0.0:
        return total * pct
    return part_lots(total, pct, _qty_step(P, si, t, j))  # W2-0b M5: one rule


@njit(cache=True)
def _close(P, St, W, t, si, j, raw, kind, mark_exited, pct_in, open_phase, route=-1):
    """_close_position. Returns True when shares closed."""
    if (P.RTC_FLAGS.size and P.RTC_FLAGS[si] and kind == KIND_MARKET
            and P.XRULE_T[si] == ET_NEXT_OPEN and open_phase):
        raw = P.RTC_PRICES[t, j]
    if not np.isfinite(raw) or raw <= 0.0:
        return False
    if not _forced_kind(kind) and not _volume_ok(P, t, si, j):
        return False
    # EVT-2: a forced end-of-data / settlement close on a row without event state is not halted
    er_missing = (_forced_kind(kind) and P.ER
                  and not (np.isfinite(P.ER_HALT[t, j]) and np.isfinite(P.ER_LULD[t, j])))
    if P.ER and not er_missing and _er_state_blocked(P, St, t, j, P.SIDE[si], np.bool_(False)):
        return False
    # EVT-1: zero volume holds an ordinary exit; forced closes skip the volume gate
    if P.ER and not _forced_kind(kind) and _er_no_volume(P, t, j):
        return False
    if St.TV_TR.size and kind not in (KIND_MARKET, KIND_LIMIT, KIND_STOP, KIND_EOD, KIND_END, KIND_DATA_END):
        _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(0))
        return False
    F = St.F
    I = St.I
    SF = St.SF
    side = P.SIDE[si]
    pv = P.PV
    total = F[F_SHARES, si, j]
    pct = pymax(0.0, pymin(1.0, pct_in))
    sh = total * pct
    if (kind == KIND_STOP or kind == KIND_LIMIT) and pct < 1.0 and sh > 0.0:
        sh = _part_leg_shares(P, si, t, j, total, pct)
        pct = sh / total if total > 0.0 else 0.0
    if sh <= 0.0:
        return False
    if drop_dust(total - sh, total) == 0.0:  # a float-artifact remainder closes in full
        sh = total
        pct = 1.0
    if P.SPILL and St.F[F_P_UNFILLED, si, j] != 0.0:  # an exit cancels a carried remainder
        _spill_cancel(St, si, j)
    cap_exit = P.XVP > 0.0 and total > 0.0 and not _forced_kind(kind) and not P.TRK[si]
    pending = 0.0
    if cap_exit:
        # the exit volume cap: at most this share of the bar's volume, shared by the symbol's exits;
        # a capped exit's rest drains at later closes
        vol = P.VOL[t, j]
        if not (np.isfinite(vol) and vol > 0.0):
            vol = 0.0  # SPILL-10: zero or NaN volume is a zero budget; the exit drains later
        cap = pymax(0.0, vol * P.XVP - W.xcons[j])
        capped = sh > cap
        pending = F[F_XDRAIN, si, j] * total
        if capped:
            pending = pymax(pending, sh)
            sh = cap
            if drop_dust(total - sh, total) == 0.0:  # a cut leaving a float artifact closes in full
                sh = total
                pct = 1.0
                capped = False
        if sh <= 0.0:
            F[F_XDRAIN, si, j] = pending / total
            return False
        if capped:  # SPILL-13: an uncut close keeps its own fraction to the last bit
            pct = sh / total
    bars = _bars_held_asof(P, St, t, si, j)
    cost_route = route
    if cost_route == -1:
        if open_phase:
            cost_route = 0
        elif kind == KIND_MARKET:
            cost_route = 1
    ex = _exec_price(P, St, t, si, j, raw, side, np.bool_(False), kind, bars, F[F_FILL, si, j], sh, cost_route)
    if St.AI[AI_STATUS] != ST_OK:
        return False
    if cap_exit:
        W.xcons[j] += sh
        pending = drop_dust(pymax(0.0, pending - sh), total)
        F[F_XDRAIN, si, j] = pending / (total - sh) if pending > 0.0 else 0.0
    entry_exec = F[F_FILL_EXEC, si, j]
    ec = F[F_E_COMM, si, j] * pct
    ra = F[F_ROLL_ACC, si, j] * pct if P.ATTR_ROLL else 0.0
    fa = F[F_FUND_ACC, si, j] * pct if P.ATTR_FUND else 0.0
    da = St.DVA[si, j] * pct if P.DIV else 0.0
    trk = P.TRK[si]
    if not trk:
        principal = ((-((-float(side)) * sh)) * ex) * _pv(P, j)
        St.A[A_CASH] = St.A[A_CASH] + principal
        if not P.SHARED:
            St.SF[SF_CASH, si] = St.SF[SF_CASH, si] + principal
        if P.LEDGER or P.PNL:
            _ledger(P, St, t, LEDGER_PRINCIPAL, principal, 0.0, 0.0, si, j)
    xc = 0.0
    if P.FEE_COMMISSION:
        fbar = t - 1 if open_phase else t
        if P.COMM_AST[si] and (
                (kind == KIND_LIMIT and P.XLIMIT_T[si] == ET_INTRADAY)
                or (kind == KIND_STOP and P.XSTOP_T[si] == ET_INTRADAY)):
            fbar = t - 1
            if not P.COARSE_CLOCK[si]:
                while fbar >= 0 and not P.OK_PERIOD[fbar, j]:
                    fbar -= 1
        xc = _fill_commission(P, St, t, si, j, sh, ex, np.bool_(True), bars, fbar, _sl_kind(kind))
        if not trk:
            St.A[A_CASH] = St.A[A_CASH] - xc
            if not P.SHARED:
                St.SF[SF_CASH, si] = St.SF[SF_CASH, si] - xc
            if P.LEDGER or P.PNL:
                _ledger(P, St, t, LEDGER_FEE, -xc, -xc, 0.0, si, j)
        SF[SF_CUM_COMM, si] += xc
    SF[SF_REALIZED, si] += ((float(side) * sh) * (ex - entry_exec)) * _pv(P, j)
    reason = NATIVE_EXIT_REASON[kind]
    value_in = St.TV_IN[si, j] if St.TV_IN.size else 0.0
    value_out = (_trade_value(P, St, W, t, si, j, raw, True, bars,
                             open_phase or (kind == KIND_MARKET and P.XRULE_T[si] == ET_NEXT_OPEN), NAN)
                 if St.TV_IN.size and not _forced_kind(kind) else 0.0)
    remaining = total - sh
    entry_t = I[I_ENTRY_BAR, si, j]
    entry_qty = F[F_ENTRY_QTY, si, j]
    entry_qpx = F[F_E_QPX, si, j]
    # _stored_ordered_fraction, before any reset
    alloc = F[F_E_FRAC_ALLOC, si, j]
    qabs = abs(entry_qty)
    ref = entry_qpx
    if not (np.isfinite(ref) and ref > 0.0):
        ref = entry_exec if (P.FILL_PRE_FEE and np.isfinite(entry_exec)) else F[F_FILL, si, j]
    stored_ok = (np.isfinite(alloc) and alloc > 0.0 and np.isfinite(qabs)
                 and np.isfinite(ref) and ref > 0.0)
    stored = ((qabs * ref) * _pv(P, j)) / alloc if stored_ok else 0.0
    full = remaining <= 0.0 or pct >= 1.0
    gross = ((float(side) * sh) * (ex - entry_exec)) * _pv(P, j)
    if (P.LEDGER or P.PNL) and not trk and gross != 0.0:
        _ledger(P, St, t, LEDGER_PNL, 0.0, gross, 0.0, si, j)
    net = ((gross - ec) - xc) + da
    if P.ROLL_FORMULA.size and P.ROLL_FORMULA[si]:
        net += ra
    pos_dlr = abs(entry_exec * sh) * _pv(P, j)
    basis = F[F_E_ALLOC, si, j]
    raw_entry = F[F_E_RAW, si, j]
    entry_kind = I[I_E_KIND, si, j]
    mae = F[F_MAE, si, j]
    mfe = F[F_MFE, si, j]
    trade_pct = 0.0
    if full:
        F[F_MAE, si, j] = 0.0
        F[F_MFE, si, j] = 0.0
        trade_pct = net / pos_dlr if pos_dlr > 0.0 else 0.0
        trade_pct_alloc = net / basis if basis > 0.0 else 0.0
        I[I_ACTIVE, si, j] = 0
        I[I_SX_STOP_KEY, si, j] = -1
        I[I_SX_LIMIT_KEY, si, j] = -1
        F[F_SX_STOP_PX, si, j] = NAN
        F[F_SX_LIMIT_PX, si, j] = NAN
        F[F_SX_STOP_Q, si, j] = 1.0
        F[F_SX_LIMIT_Q, si, j] = 1.0
        F[F_SHARES, si, j] = 0.0
        F[F_FILL, si, j] = NAN
        _reset_previous_exit_levels(St, si, j)
        F[F_FILL_EXEC, si, j] = NAN
        I[I_BARS_HELD, si, j] = 0
        F[F_HI, si, j] = NAN
        F[F_LO, si, j] = NAN
        F[F_CHI, si, j] = NAN
        F[F_CLO, si, j] = NAN
        I[I_ENTRY_BAR, si, j] = -1
        F[F_ENTRY_QTY, si, j] = 0.0
        I[I_EXIT_NUM, si, j] = 0
        I[I_P_EXIT, si, j] = 0
        F[F_PX_QPCT, si, j] = 1.0
        F[F_E_COMM, si, j] = 0.0
        F[F_E_ALLOC, si, j] = 0.0
        F[F_E_FRAC_ALLOC, si, j] = 0.0
        F[F_E_QPX, si, j] = NAN
        I[I_REDUCED, si, j] = 0
        F[F_TARGET_SH, si, j] = 0.0
        I[I_ECAT, si, j] = 0
        I[I_PYR_LVL, si, j] = 0
        F[F_PYR_BEST, si, j] = 0.0
        F[F_ROLL_ACC, si, j] = 0.0
        F[F_FUND_ACC, si, j] = 0.0
        if P.DIV:
            St.DVA[si, j] = 0.0
        F[F_XDRAIN, si, j] = 0.0
        if P.MSC > 0 and not trk:
            c = P.CAT_IDS[j]
            St.CC[c] = St.CC[c] - 1 if St.CC[c] - 1 > 0 else 0
        if mark_exited:
            I[I_EXITED, si, j] = 1
            if not trk:
                St.X_ANY[j] = 1
        St.SI[SI_CUR_EXITS, si] += 1
        if net > 0.0:
            St.SI[SI_CUR_WINS, si] += 1
            SF[SF_CUR_WIN_PCT, si] += trade_pct
            SF[SF_CUR_WIN_PCT_ALLOC, si] += trade_pct_alloc
        elif net < 0.0:
            St.SI[SI_CUR_LOSSES, si] += 1
            SF[SF_CUR_LOSS_PCT, si] += -trade_pct
            SF[SF_CUR_LOSS_PCT_ALLOC, si] += -trade_pct_alloc
    else:
        F[F_SHARES, si, j] = remaining
        I[I_EXIT_NUM, si, j] += 1
        F[F_E_COMM, si, j] = F[F_E_COMM, si, j] - ec
        F[F_ROLL_ACC, si, j] = F[F_ROLL_ACC, si, j] - ra
        F[F_FUND_ACC, si, j] = F[F_FUND_ACC, si, j] - fa
        if P.DIV:
            St.DVA[si, j] -= da
    x = (sh * W.vclose[j]) * _pv(P, j)  # CAT-6: at the book's mark, the valuation close
    if P.EG_N > 0 and not trk and np.isfinite(x):
        for g in range(P.EG_N):
            if P.EG_MEM[g, si]:
                if side > 0:
                    St.EG[EG_L, g] = pymax(0.0, St.EG[EG_L, g] - x)
                else:
                    St.EG[EG_S, g] = pymin(0.0, St.EG[EG_S, g] + x)
    k = St.AI[AI_NTRADES]
    if k >= St.TR.shape[0]:  # the per-bar reserve ran out (never written past): leave the run to the loop
        _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_WARN_FULL))
        return True
    TR = St.TR
    TR[k, TR_SI] = si
    TR[k, TR_ENTRY] = entry_t
    TR[k, TR_EXIT] = t
    TR[k, TR_J] = j
    TR[k, TR_ENTRY_PX] = entry_exec
    TR[k, TR_EXIT_PX] = ex
    TR[k, TR_RAW_ENTRY] = raw_entry
    TR[k, TR_RAW_EXIT] = raw
    TR[k, TR_SHARES] = sh
    TR[k, TR_SIDE] = side
    TR[k, TR_QTY_IN] = entry_qty
    TR[k, TR_QTY_OUT] = sh
    TR[k, TR_ENTRY_KIND] = entry_kind
    TR[k, TR_EXIT_KIND] = kind
    TR[k, TR_COMM] = xc
    TR[k, TR_ENTRY_COMM] = ec
    TR[k, TR_EXIT_COMM] = xc
    TR[k, TR_PNL] = net
    TR[k, TR_NET_PCT] = trade_pct
    TR[k, TR_BARS] = float(bars)
    TR[k, TR_BASIS] = basis
    TR[k, TR_PARTIAL] = 0.0 if full else 1.0
    TR[k, TR_PV] = _pv(P, j)
    if basis > 0.0:
        TR[k, TR_HAS_FRACTION] = 1.0
        if stored_ok and ((np.isfinite(entry_qpx) and entry_qpx > 0.0)
                          or (P.COMBINED and P.ALLOC_BASIS[si] == 0 and not trk)):
            TR[k, TR_FRACTION] = stored
        else:
            TR[k, TR_FRACTION] = pos_dlr / basis
    else:
        TR[k, TR_HAS_FRACTION] = 0.0
        TR[k, TR_FRACTION] = NAN
    if I[I_REDUCED, si, j] != 0:
        TR[k, TR_REDUCED] = 1.0
        TR[k, TR_TARGET_SH] = F[F_TARGET_SH, si, j]
    else:
        TR[k, TR_REDUCED] = 0.0
        TR[k, TR_TARGET_SH] = NAN
    TR[k, TR_OPEN_PHASE] = 1.0 if open_phase else 0.0
    TR[k, TR_ROLL] = ra
    TR[k, TR_FUND] = fa
    if St.TV_TR.size:
        St.TV_TR[k, 0] = reason
        St.TV_TR[k, 1] = value_in
        St.TV_TR[k, 2] = value_out
    if St.TV_REASON.size:
        St.TV_REASON[si, j] = reason
    if P.DIV:
        St.DVT[k, 0] = da
    TR[k, TR_MAE] = mae
    TR[k, TR_MFE] = mfe
    St.AI[AI_NTRADES] = k + 1
    St.I[I_LAST_TR, si, j] = k
    if entry_exec > 0.0:
        F[F_LAST_PROFIT, si, j] = ((ex / entry_exec) - 1.0) * side + da / pos_dlr
    F[F_LAST_BARS, si, j] = float(bars)
    if full:
        I[I_E_KIND, si, j] = KIND_NONE
        F[F_E_RAW, si, j] = NAN
    return True


# ---------------------------------------------------------------------------
# Exits
# ---------------------------------------------------------------------------


@njit(cache=True)
def _strat_snapshot(P, St, W, si, bar, t):
    """compute_strategy_runtime_snapshot (driver_runtime.py) at formula bar ``bar``, what the
    loop's memoised _strategy_runtime_snapshot returns: W.snap = (M2M, MAE, MFE, equity,
    drawdown pct, drawdown dollars, drawdown bars). Marks at the bar's valuation close
    (MAE/MFE at its executable low/high), the sums scaled by the point value; equity from realized PnL, or the
    strategy's cash bucket."""
    F = St.F
    m2m = 0.0
    mae = 0.0
    mfe = 0.0
    pos = 0.0
    for j in range(P.N):
        if St.I[I_ACTIVE, si, j] == 0:
            continue
        sd = _eside(P, St, si, j)
        r_ = _split_r(P, t, bar, j)  # 8b C: in the formula bar's units, as its prices
        sh = F[F_SHARES, si, j] / r_
        fp = F[F_FILL_EXEC, si, j] * r_
        if sh == 0.0 or not np.isfinite(fp):
            continue
        mk = float(P.MARK_CLOSE[bar, j])
        if np.isfinite(mk):
            m2m += point_value_term(sd * sh * (mk - fp), P.PV_BY_SYMBOL, j)
            pos += point_value_term(sd * sh * mk, P.PV_BY_SYMBOL, j)
        w = float(P.L[bar, j]) if sd > 0.0 else float(P.H[bar, j])
        if np.isfinite(w):
            mae += point_value_term(sd * sh * (w - fp), P.PV_BY_SYMBOL, j)
        b = float(P.H[bar, j]) if sd > 0.0 else float(P.L[bar, j])
        if np.isfinite(b):
            mfe += point_value_term(sd * sh * (b - fp), P.PV_BY_SYMBOL, j)
    m2m = m2m * P.PV
    mae = mae * P.PV
    mfe = mfe * P.PV
    pos = pos * P.PV
    if P.SHARED or P.TRK[si]:
        r = St.SF[SF_REALIZED, si]
        if P.TRK[si]:
            r = (r + St.SF[SF_TRK_CARRY, si]) - St.SF[SF_CUM_COMM, si]
        else:
            r = (r + (St.OF[si] if P.OF else 0.0)) - 0.0
        eq = (P.INIT[si] + r) + m2m
    else:
        eq = St.SF[SF_CASH, si] + pos
    peak = St.SF[SF_EQ_PEAK, si]
    if eq > peak:  # max(peak, eq)
        peak = eq
    dd = peak - eq
    if not dd > 0.0:  # max(0.0, dd)
        dd = 0.0
    W.snap[0] = m2m
    W.snap[1] = mae
    W.snap[2] = mfe
    W.snap[3] = eq
    W.snap[4] = 0.0 if peak <= 0.0 else dd / peak
    W.snap[5] = dd
    # SSS-7: a read of an earlier bar's close finds that bar counted already
    W.snap[6] = 0.0 if dd <= 0.0 else float(St.SI[SI_DD_BARS, si] + (0 if bar < t else 1))


@njit(cache=True)
def _exit_scalars(P, St, t, si, j, fb, fill_eval):
    """The exit contexts' position values (the loop's compute_runtime_unrealized_from_matrix
    at the formula bar, -1: this bar, and _trade_excursion_values): (unrealized PnL,
    unrealized return, trade MAE, trade MFE)."""
    F = St.F
    mae = F[F_MAE, si, j] if P.EXC else 0.0
    mfe = F[F_MFE, si, j] if P.EXC else 0.0
    sh = abs(F[F_SHARES, si, j]) / _split_r(P, t, fb, j)  # 8b C: fill_eval is in fb's units (callers)
    if sh == 0.0 or not np.isfinite(fill_eval):
        return 0.0, 0.0, mae, mfe
    mk = float(P.MARK_CLOSE[fb if fb >= 0 else t, j])
    if not np.isfinite(mk):
        return 0.0, 0.0, mae, mfe
    sd = float(P.SIDE[si])
    pnl = (sd * sh) * (mk - fill_eval)
    if fill_eval == 0.0:
        return pnl, 0.0, mae, mfe
    return pnl, sd * (mk / fill_eval - 1.0), mae, mfe


@njit(cache=True)
def _exit_rule_hit(P, St, W, t, si, j, fb, bh, live_wm):
    """_eval_exit_rule_signal. The open phase passes the previous close's bars held and
    watermarks; the close phase the live ones (``live_wm``)."""
    if fb < 0:
        return False
    if not _decision_due(P, si, fb, j):
        return False
    if (not P.ALLOW_RULE_ENTRY_BAR) and St.I[I_ENTRY_BAR, si, j] == t:
        return False
    if P.EXIT_MAT_FLAG[si]:
        return P.EXIT_MAT[si][fb, j]
    if P.EXIT_FLAT_FLAG[si]:
        F = St.F
        fill_exec = F[F_FILL_EXEC, si, j]
        fill_eval = fill_exec if (P.FILL_PRE_FEE and np.isfinite(fill_exec)) else F[F_FILL, si, j]
        if live_wm:
            hi, lo, chi, clo = F[F_HI, si, j], F[F_LO, si, j], F[F_CHI, si, j], F[F_CLO, si, j]
        else:
            hi, lo = F[F_HI_PREV, si, j], F[F_LO_PREV, si, j]
            chi, clo = F[F_CHI_PREV, si, j], F[F_CLO_PREV, si, j]
        r_ = _split_r(P, t, fb, j)  # 8b C: the position in the formula bar's units
        fill_eval, hi, lo, chi, clo = fill_eval * r_, hi * r_, lo * r_, chi * r_, clo * r_
        if P.XSNAP[si, 0]:
            _strat_snapshot(P, St, W, si, fb, t)
        else:
            W.snap[:] = 0.0
        own, acct = _own_account(P, St, W, t, si, fb, P.XSNAP[si, 0])
        upnl, upct, mae, mfe = _exit_scalars(P, St, t, si, j, fb, fill_eval)
        v = eval_flatexpr_scalar(
            P.FLAT_OPS[si], P.FLAT_VALS[si], P.FLAT_CH[si], P.FLAT_MIDS[si],
            t, j, bh, fill_eval, P.MATRIX_STACK,
            St.A[A_CTX_NE], St.A[A_CTX_LE], St.A[A_CTX_SE], St.A[A_CTX_GE],
            W.open_pos[si], W.open_pend[si], St.A[A_CTX_EQ], _strat_cash(P, St, si), St.A[A_CORE_PNL],
            1.0, W.snap[3], W.snap[4],
            F[F_LAST_PROFIT, si, j], F[F_LAST_BARS, si, j],
            float(St.I[I_EXIT_NUM, si, j]), F[F_ENTRY_QTY, si, j] / r_,
            mae, mfe,
            hi, lo, chi, clo,
            abs(F[F_SHARES, si, j]) / r_, fb, row_maps=P.ROW_MAPS,
            unrealized_pnl=upnl, unrealized_pct=upct,
            strategy_m2m=W.snap[0], strategy_mae=W.snap[1], strategy_mfe=W.snap[2],
            strategy_drawdown_dlr=W.snap[5], strategy_drawdown_bars=W.snap[6],
            strategy_bars_per_year=P.BPY[si], strategy_bars_per_quarter=P.BPQ[si],
            strategy_bars_per_month=P.BPM[si], strategy_bars_per_week=P.BPW[si],
            strategy_entries=float(St.SI[SI_CUR_ENTRIES, si]), strategy_exits=float(St.SI[SI_CUR_EXITS, si]),
            strategy_wins=float(St.SI[SI_CUR_WINS, si]), strategy_losses=float(St.SI[SI_CUR_LOSSES, si]),
            strategy_win_pct=St.SF[SF_CUR_WIN_PCT, si], strategy_loss_pct=St.SF[SF_CUR_LOSS_PCT, si],
            strategy_win_pct_alloc=St.SF[SF_CUR_WIN_PCT_ALLOC, si],
            strategy_loss_pct_alloc=St.SF[SF_CUR_LOSS_PCT_ALLOC, si],
            own_equity=own, account_equity=acct,
        )
        if not np.isfinite(v):
            _warn(St, np.int64(H_EXIT_RULE_EVAL), si, j, t, v)
            v = 0.0
        return np.isfinite(v) and v != 0.0
    if P.XRULE_FB[si]:
        # the AST family: _eval_expr_fallback_ast, no warning
        F = St.F
        fill_exec = F[F_FILL_EXEC, si, j]
        o = W.ss_outer
        o[V_BARS_HELD] = float(bh)
        r_ = _split_r(P, t, fb, j)  # 8b C
        o[V_FILL_PRICE] = (fill_exec if (P.FILL_PRE_FEE and np.isfinite(fill_exec)) else F[F_FILL, si, j]) * r_
        o[V_POS_SHARES] = abs(F[F_SHARES, si, j]) / r_
        o[V_NETEXP] = St.A[A_CTX_NE]
        o[V_LONGEXP] = St.A[A_CTX_LE]
        o[V_SHORTEXP] = St.A[A_CTX_SE]
        o[V_GROSSEXP] = St.A[A_CTX_GE]
        o[V_POSCOUNT] = float(W.open_pos[si])
        o[V_PENDCOUNT] = float(W.open_pend[si])
        o[V_EQUITY] = St.A[A_CTX_EQ]
        o[V_CASH] = _strat_cash(P, St, si)
        v = run_expr(P, St, W, P.XRULE_FB_CODE[si], P.XRULE_FB_CONST[si], si, j, fb, t)
        return np.isfinite(v) and v != 0.0
    return False


@njit(cache=True)
def _exit_qty(P, St, W, t, si, j, kind, fb, bh, fill_eval, prev_wm, pos_cnt, pend_cnt, cash):
    """_eval_exit_qty_pct: the fraction of the position an exit of ``kind`` closes. 1.0
    without an ExitQty formula; a non-finite value warns and closes all; else [0, 1]."""
    k = 1 if kind == KIND_STOP else (2 if kind == KIND_LIMIT else 0)
    if not P.XQ_FLAG[si, k]:
        return 1.0
    F = St.F
    if prev_wm:
        hi, lo = F[F_HI_PREV, si, j], F[F_LO_PREV, si, j]
        chi, clo = F[F_CHI_PREV, si, j], F[F_CLO_PREV, si, j]
    else:
        hi, lo, chi, clo = F[F_HI, si, j], F[F_LO, si, j], F[F_CHI, si, j], F[F_CLO, si, j]
    x = 3 * si + k
    r_ = _split_r(P, t, fb, j)  # 8b C: the position in the formula bar's units
    fill_eval, hi, lo, chi, clo = fill_eval * r_, hi * r_, lo * r_, chi * r_, clo * r_
    upnl, upct, mae, mfe = _exit_scalars(P, St, t, si, j, fb, fill_eval)
    if prev_wm and P.EXC:
        mae, mfe = F[F_MAE_PREV, si, j], F[F_MFE_PREV, si, j]
    if P.XQ_FLAG[si, k] == 2:
        o = W.ss_outer
        o[V_BARS_HELD] = float(bh)
        o[V_FILL_PRICE] = fill_eval
        o[V_POS_SHARES] = abs(F[F_SHARES, si, j]) / r_
        o[V_NETEXP] = St.A[A_CTX_NE]
        o[V_LONGEXP] = St.A[A_CTX_LE]
        o[V_SHORTEXP] = St.A[A_CTX_SE]
        o[V_GROSSEXP] = St.A[A_CTX_GE]
        o[V_POSCOUNT] = float(pos_cnt)
        o[V_PENDCOUNT] = float(pend_cnt)
        o[V_EQUITY] = St.A[A_CTX_EQ]
        o[V_CASH] = cash
        v = run_expr(P, St, W, P.XQ_CODE[x], P.XQ_CONST[x], si, j, fb, t)
    else:
        v = eval_flatexpr_scalar(
            P.XQ_OPS[x], P.XQ_VALS[x], P.XQ_CH[x], P.XQ_MIDS[x],
            t, j, bh, fill_eval, P.MATRIX_STACK,
            St.A[A_CTX_NE], St.A[A_CTX_LE], St.A[A_CTX_SE], St.A[A_CTX_GE],
            pos_cnt, pend_cnt, St.A[A_CTX_EQ], cash, St.A[A_CORE_PNL],
            1.0, 0.0, 0.0,
            F[F_LAST_PROFIT, si, j], F[F_LAST_BARS, si, j],
            float(St.I[I_EXIT_NUM, si, j]), F[F_ENTRY_QTY, si, j] / r_,
            mae, mfe,
            hi, lo, chi, clo,
            abs(F[F_SHARES, si, j]) / r_, fb, row_maps=P.ROW_MAPS,
            unrealized_pnl=upnl, unrealized_pct=upct,
            strategy_bars_per_year=P.BPY[si], strategy_bars_per_quarter=P.BPQ[si],
            strategy_bars_per_month=P.BPM[si], strategy_bars_per_week=P.BPW[si],
            strategy_entries=float(St.SI[SI_CUR_ENTRIES, si]), strategy_exits=float(St.SI[SI_CUR_EXITS, si]),
            strategy_wins=float(St.SI[SI_CUR_WINS, si]), strategy_losses=float(St.SI[SI_CUR_LOSSES, si]),
            strategy_win_pct=St.SF[SF_CUR_WIN_PCT, si], strategy_loss_pct=St.SF[SF_CUR_LOSS_PCT, si],
            strategy_win_pct_alloc=St.SF[SF_CUR_WIN_PCT_ALLOC, si],
            strategy_loss_pct_alloc=St.SF[SF_CUR_LOSS_PCT_ALLOC, si],
        )
    if not np.isfinite(v):
        _warn(St, np.int64(H_EXIT_QTY + k), si, j, t, v)
        # W2-0b R5: a failed target ExitQty drops the target (the stop stays); a stop or rule exit closes all
        return 0.0 if kind == KIND_LIMIT else 1.0
    return pymax(0.0, pymin(1.0, v))


@njit(cache=True)
def _open_exits(P, St, W, t):
    """_eval_open_target_exits: a next_open ExitRule and next_open ExitStop/ExitLimit
    (levels from the previous row, triggered on the previous close, filled at the open)."""
    I = St.I
    F = St.F
    N = P.N
    for si in range(P.S):
        rule_on = P.XRULE_T[si] == ET_NEXT_OPEN
        stop_on = P.XSTOP_T[si] == ET_NEXT_OPEN
        limit_on = P.XLIMIT_T[si] == ET_NEXT_OPEN
        if not (rule_on or stop_on or limit_on):
            continue
        side = P.SIDE[si]
        count = 0
        for j in range(N):
            if I[I_ACTIVE, si, j] != 0:
                W.act[count] = j
                count += 1
        if count == 0:
            continue
        W.open_pos[si] = count
        pend = 0
        for j in range(N):
            pend += I[I_PEND, si, j]
        W.open_pend[si] = pend
        for k in range(count):
            j = W.act[k]
            if P.HAS_NO_SRC[si]:
                fb = P.NO_SRC[si][t, j]
            else:
                fb = t - 1
            if I[I_ACTIVE, si, j] == 0:
                I[I_P_EXIT, si, j] = 0
                F[F_PX_QPCT, si, j] = 1.0
                continue
            o = float(P.PHO[t, j])
            avail = P.OK_OPEN[t, j] and np.isfinite(o) and o > 0.0
            if I[I_P_EXIT, si, j] != 0 and P.XRULE_T[si] != ET_NEXT_CLOSE:  # close-queued
                if pymax(0.0, pymin(1.0, F[F_PX_QPCT, si, j])) <= 0.0:  # closes nothing: done
                    I[I_P_EXIT, si, j] = 0
                    F[F_PX_QPCT, si, j] = 1.0
                    continue
                if not avail:
                    continue
                if _close(P, St, W, t, si, j, o, np.int64(KIND_MARKET), np.bool_(False), F[F_PX_QPCT, si, j], np.bool_(True)):
                    I[I_P_EXIT, si, j] = 0
                    F[F_PX_QPCT, si, j] = 1.0
                    if St.I[I_ACTIVE, si, j] == 0:
                        W.open_pos[si] -= 1
                if St.AI[AI_STATUS] != ST_OK:
                    return
                continue
            bh_open = _bars_held_asof(P, St, t, si, j, 1) if P.OWN_BARS[si] else I[I_BH_PREV, si, j]
            hit = rule_on and _exit_rule_hit(P, St, W, t, si, j, fb, bh_open,
                                             np.bool_(False))
            if hit and not P.HAS_PLAN[si] and not np.isfinite(P.RAW_C[fb, j]):
                hit = False  # an open-exit decision needs a supplied close on its formula row
            lq = False
            sq = False
            fill_exec = F[F_FILL_EXEC, si, j]
            fe = fill_exec if (P.FILL_PRE_FEE and np.isfinite(fill_exec)) else F[F_FILL, si, j]
            if (limit_on or stop_on) and fb >= 0:  # levels on the rule's clock-map row
                cp = float(P.XQC[fb, j]) / _split_r(P, t, fb, j)  # 8b C: in this bar's units, as the levels
                if limit_on:
                    lpx = _exit_level(P, St, W, t, si, j, np.bool_(False), fb, bh_open,
                                      fe, W.open_pos[si], W.open_pend[si], np.bool_(True), _strat_cash(P, St, si))
                    lq = (avail and np.isfinite(lpx) and np.isfinite(cp)
                          and ((cp >= lpx) if side > 0 else (cp <= lpx)))
                if stop_on:
                    spx = _exit_level(P, St, W, t, si, j, np.bool_(True), fb, bh_open,
                                      fe, W.open_pos[si], W.open_pend[si], np.bool_(True), _strat_cash(P, St, si))
                    sq = (avail and np.isfinite(spx) and np.isfinite(cp)
                          and ((cp <= spx) if side > 0 else (cp >= spx)))
                if St.AI[AI_STATUS] != ST_OK:
                    return
            kind = KIND_STOP if sq else (KIND_LIMIT if lq else (KIND_MARKET if (hit and avail) else KIND_NONE))
            if kind == KIND_NONE:
                if hit and not avail:
                    F[F_PX_QPCT, si, j] = _exit_qty(P, St, W, t, si, j, np.int64(KIND_MARKET), fb,
                                                    bh_open, fe, np.bool_(True),
                                                    W.open_pos[si], W.open_pend[si], _strat_cash(P, St, si))
                    if F[F_PX_QPCT, si, j] > 0.0:
                        I[I_P_EXIT, si, j] = 1
                    else:  # a zero fraction closes nothing: nothing waits, the rule decides again (H-72)
                        F[F_PX_QPCT, si, j] = 1.0
                continue
            q = _exit_qty(P, St, W, t, si, j, np.int64(kind), fb,
                          bh_open, fe, np.bool_(True), W.open_pos[si], W.open_pend[si], _strat_cash(P, St, si))
            _close(P, St, W, t, si, j, o, np.int64(kind), np.bool_(False), q, np.bool_(True),
                   -2 if P.RT_COMPOUNDED.size and kind == KIND_STOP else -1)
            if St.I[I_ACTIVE, si, j] == 0:
                W.open_pos[si] -= 1
            if St.AI[AI_STATUS] != ST_OK:
                return


@njit(cache=True)
def _reset_previous_exit_levels(St, si, j):
    if St.PXS.size:
        St.PXS[si, j] = NAN
        St.PXS_ROW[si, j] = -1
    if St.PXL.size:
        St.PXL[si, j] = NAN
        St.PXL_ROW[si, j] = -1


@njit(cache=True)
def _exit_level(P, St, W, t, si, j, is_stop, fb, bh, fill_eval, pos_cnt, pend_cnt, prev_wm, cash):
    if fb < 0:
        return NAN
    # 8b C: a level is set (and kept) in its formula bar's units and rests in this bar's
    r_ = _split_r(P, t, fb, j)
    if is_stop and St.PXS.size and St.PXS_ROW[si, j] == fb:
        value = St.PXS[si, j]
    elif not is_stop and St.PXL.size and St.PXL_ROW[si, j] == fb:
        value = St.PXL[si, j]
    else:
        value = _calculate_exit_level(P, St, W, t, si, j, is_stop, fb, bh, fill_eval, pos_cnt, pend_cnt, prev_wm, cash)
        if is_stop and St.PXS.size and (np.isfinite(value) or not P.XSTOP_KEEP_PREV[si]):
            St.PXS[si, j] = value
            St.PXS_ROW[si, j] = fb
        if not is_stop and St.PXL.size and (np.isfinite(value) or not P.XLIMIT_KEEP_PREV[si]):
            St.PXL[si, j] = value
            St.PXL_ROW[si, j] = fb
    # a price of exactly 0 is no price ([RS] resting_level); PrevExit keeps the 0
    return NAN if value == 0.0 else value / r_


@njit(cache=True)
def _calculate_exit_level(P, St, W, t, si, j, is_stop, fb, bh, fill_eval, pos_cnt, pend_cnt, prev_wm, cash):
    """_eval_exit_level: a compiled matrix level, else a runtime FlatExpr level, else
    an AST-family level (both with the intrabar context in A_CTX_*); NaN means no order.
    ``prev_wm``: the since-entry watermarks and excursions of the prior close (open and
    intrabar levels), else the live ones (the close phase)."""
    if fb < 0:
        return NAN
    if is_stop:
        has_matrix = P.XSTOP_FLAG[si]
        has_expr = P.XSTOP_AST[si]
    else:
        has_matrix = P.XLIMIT_FLAG[si]
        has_expr = P.XLIMIT_AST[si]
    if has_matrix:
        v = float(P.XSTOP[si][fb, j]) if is_stop else float(P.XLIMIT[si][fb, j])
        if not np.isfinite(v):
            _warn(St, np.int64(H_EXIT_STOP_LEVEL) if is_stop else np.int64(H_EXIT_LIMIT_LEVEL), si, j, t, v)
            return NAN
        return _olevel(P, St, t, si, j, v, P.SIDE[si], is_stop)  # PRS-1
    if not has_expr:
        if not (P.XSTOP_FB[si] if is_stop else P.XLIMIT_FB[si]):
            return NAN
        o = W.ss_outer
        r_ = _split_r(P, t, fb, j)  # 8b C
        o[V_BARS_HELD] = float(bh)
        o[V_FILL_PRICE] = fill_eval * r_
        o[V_POS_SHARES] = abs(St.F[F_SHARES, si, j]) / r_
        o[V_NETEXP] = St.A[A_CTX_NE]
        o[V_LONGEXP] = St.A[A_CTX_LE]
        o[V_SHORTEXP] = St.A[A_CTX_SE]
        o[V_GROSSEXP] = St.A[A_CTX_GE]
        o[V_POSCOUNT] = float(pos_cnt)
        o[V_PENDCOUNT] = float(pend_cnt)
        o[V_EQUITY] = St.A[A_CTX_EQ]
        o[V_CASH] = cash
        if is_stop:
            v = run_expr(P, St, W, P.XSTOP_FB_CODE[si], P.XSTOP_FB_CONST[si], si, j, fb, t)
        else:
            v = run_expr(P, St, W, P.XLIMIT_FB_CODE[si], P.XLIMIT_FB_CONST[si], si, j, fb, t)
        if not np.isfinite(v):
            return NAN  # the loop's AST branch has no warning
        return _olevel(P, St, t, si, j, v, P.SIDE[si], is_stop)  # PRS-1
    F = St.F
    if is_stop:
        ops, vals, ch, mids = P.XSTOP_OPS[si], P.XSTOP_VALS[si], P.XSTOP_CH[si], P.XSTOP_MIDS[si]
    else:
        ops, vals, ch, mids = P.XLIMIT_OPS[si], P.XLIMIT_VALS[si], P.XLIMIT_CH[si], P.XLIMIT_MIDS[si]
    if P.XSNAP[si, 1 if is_stop else 2]:
        _strat_snapshot(P, St, W, si, fb, t)
    else:
        W.snap[:] = 0.0
    own, acct = _own_account(P, St, W, t, si, fb, P.XSNAP[si, 1 if is_stop else 2])
    r_ = _split_r(P, t, fb, j)  # 8b C: the position in the formula bar's units
    fill_eval = fill_eval * r_
    upnl, upct, mae, mfe = _exit_scalars(P, St, t, si, j, fb, fill_eval)
    if prev_wm:
        hi, lo, chi, clo = F[F_HI_PREV, si, j], F[F_LO_PREV, si, j], F[F_CHI_PREV, si, j], F[F_CLO_PREV, si, j]
        if P.EXC:
            mae, mfe = F[F_MAE_PREV, si, j], F[F_MFE_PREV, si, j]
    else:
        hi, lo, chi, clo = F[F_HI, si, j], F[F_LO, si, j], F[F_CHI, si, j], F[F_CLO, si, j]
    hi, lo, chi, clo = hi * r_, lo * r_, chi * r_, clo * r_
    v = eval_flatexpr_scalar(
        ops, vals, ch, mids, t, j, bh, fill_eval, P.MATRIX_STACK,
        St.A[A_CTX_NE], St.A[A_CTX_LE], St.A[A_CTX_SE], St.A[A_CTX_GE],
        pos_cnt, pend_cnt, St.A[A_CTX_EQ], cash, St.A[A_CORE_PNL],
        1.0, W.snap[3], W.snap[4],
        F[F_LAST_PROFIT, si, j], F[F_LAST_BARS, si, j],
        float(St.I[I_EXIT_NUM, si, j]), F[F_ENTRY_QTY, si, j] / r_,
        mae, mfe,
        hi, lo, chi, clo,
        abs(F[F_SHARES, si, j]) / r_, fb, row_maps=P.ROW_MAPS,
        unrealized_pnl=upnl, unrealized_pct=upct,
        strategy_m2m=W.snap[0], strategy_mae=W.snap[1], strategy_mfe=W.snap[2],
        strategy_drawdown_dlr=W.snap[5], strategy_drawdown_bars=W.snap[6],
        strategy_bars_per_year=P.BPY[si], strategy_bars_per_quarter=P.BPQ[si],
        strategy_bars_per_month=P.BPM[si], strategy_bars_per_week=P.BPW[si],
        strategy_entries=float(St.SI[SI_CUR_ENTRIES, si]), strategy_exits=float(St.SI[SI_CUR_EXITS, si]),
        strategy_wins=float(St.SI[SI_CUR_WINS, si]), strategy_losses=float(St.SI[SI_CUR_LOSSES, si]),
        strategy_win_pct=St.SF[SF_CUR_WIN_PCT, si], strategy_loss_pct=St.SF[SF_CUR_LOSS_PCT, si],
        strategy_win_pct_alloc=St.SF[SF_CUR_WIN_PCT_ALLOC, si],
        strategy_loss_pct_alloc=St.SF[SF_CUR_LOSS_PCT_ALLOC, si],
        own_equity=own, account_equity=acct,
    )
    if not np.isfinite(v):
        _warn(St, np.int64(H_EXIT_STOP_EXPR) if is_stop else np.int64(H_EXIT_LIMIT_EXPR), si, j, t, v)
        return NAN
    return _olevel(P, St, t, si, j, v, P.SIDE[si], is_stop)  # PRS-1


@njit(cache=True)
def _can_same_bar(entry_kind, exit_kind, amb, side, o, c, rt):
    if entry_kind == KIND_LIMIT and exit_kind == KIND_STOP:
        return True
    if entry_kind == KIND_STOP and exit_kind == KIND_LIMIT:
        return True
    if entry_kind == KIND_LIMIT and exit_kind == KIND_LIMIT:
        if amb == AMB_TARGET:
            return True
        if amb != 0:
            return False
        if not (np.isfinite(o) and np.isfinite(c)) or o == c:
            return False
        if side > 0:
            return c > o
        if side < 0:
            return c < o
        return False
    if entry_kind == KIND_STOP and exit_kind == KIND_STOP:
        if amb == AMB_STOP:
            return True
        # the RealTest bar path: a stop exit after a stop entry when the bar turned against it
        if not rt or amb != 0 or not (np.isfinite(o) and np.isfinite(c)) or o == c:
            return False
        if side > 0:
            return c < o
        if side < 0:
            return c > o
        return False
    return False


@njit(cache=True)
def _ib_levels(P, St, W, t, m, jj):
    """_set_intrabar_levels: the resting intraday ExitStop / ExitLimit levels and their ExitQty of
    every held position (``m`` < 0) or of cell (m, jj), from the live account as it stands now
    (W.ib_lv: stop, limit, stop qty, limit qty, the bar). Wave S: a level is set when its order
    exists, so it reads nothing later in the bar: a position held into the bar or filled in the
    open phase after the open phase (_ib_open), an exit attached to a later entry right after its
    fill (_fill_creation_time). The caller sets the runtime context (A_CTX_*)."""
    I = St.I
    F = St.F
    N = P.N
    LV = W.ib_lv
    base_fb = (t - 1) if P.EXPR_PRIOR else t
    for si in range(P.S):
        if m >= 0 and si != m:
            continue
        stop_ib = P.XSTOP_T[si] == ET_INTRADAY
        limit_ib = P.XLIMIT_T[si] == ET_INTRADAY
        if not (stop_ib or limit_ib):
            continue
        count = 0
        for j in range(N):
            if I[I_ACTIVE, si, j] != 0:
                W.act[count] = j
                count += 1
        if count == 0:
            continue
        side = P.SIDE[si]
        runtime_level = P.XSTOP_AST[si] or P.XLIMIT_AST[si] or P.XSTOP_FB[si] or P.XLIMIT_FB[si]
        qty_on = P.XQ_FLAG[si, 1] or P.XQ_FLAG[si, 2]
        pos_cnt = count
        pend_cnt = 0
        if runtime_level or qty_on:
            for j in range(N):
                pend_cnt += I[I_PEND, si, j]
        for k in range(count):
            j = W.act[k]
            if m >= 0 and j != jj:
                continue
            LV[0, si, j] = NAN  # nothing rests unless a level is set below
            LV[1, si, j] = NAN
            LV[4, si, j] = t
            if _opened_at_close(St, t, si, j):
                continue
            attached = I[I_ENTRY_BAR, si, j] == t
            pc = pos_cnt
            pd = pend_cnt
            cash = _strat_cash(P, St, si)
            # a family whose time is not intraday is refreshed with no level
            sfb = base_fb if stop_ib else -1
            lfb = base_fb if limit_ib else -1
            if P.HAS_EXEC_SRC[si]:
                src = P.NO_SRC[si][t, j] if P.HAS_NO_SRC[si] else -1
                if src < 0 and attached:
                    src = P.EXEC_SRC[si][t, j]
                if src >= 0:
                    if attached and P.EXPR_PRIOR:
                        src = min(src, t - 1)
                    sfb = src if stop_ib else sfb
                    lfb = src if limit_ib else lfb
            if sfb < 0 and lfb < 0:
                continue
            owner = -1
            if P.HAS_EXEC_SRC[si]:
                owner = P.OWNER[si][t, j]
                if owner < 0:
                    continue
                stop_key = P.DAY_SESSION[si][t, j] if P.STOP_TIF_DAY[si] else owner
                limit_key = P.DAY_SESSION[si][t, j] if P.LIMIT_TIF_DAY[si] else owner
                refresh_stop = I[I_SX_STOP_KEY, si, j] != stop_key
                refresh_limit = I[I_SX_LIMIT_KEY, si, j] != limit_key
            else:
                stop_key = -1
                limit_key = -1
                refresh_stop = True
                refresh_limit = True
            bh = 0
            fill_eval = NAN
            fill_exec = F[F_FILL_EXEC, si, j]
            fe = fill_exec if (P.FILL_PRE_FEE and np.isfinite(fill_exec)) else F[F_FILL, si, j]
            if runtime_level or qty_on:
                bh = _bars_held_asof(P, St, t, si, j)
                if attached:
                    if P.HAS_EXEC_SRC[si]:
                        fill_eval = F[F_FILL, si, j]
                    elif np.isfinite(F[F_E_OPX, si, j]) and F[F_E_OPX, si, j] > 0.0:
                        fill_eval = F[F_E_OPX, si, j]  # D3: a working order's own price
                    else:
                        fill_eval = _anchor(P, St, t, si, j, F[F_E_RAW, si, j])
                else:
                    fill_exec = F[F_FILL_EXEC, si, j]
                    fill_eval = fill_exec if (P.FILL_PRE_FEE and np.isfinite(fill_exec)) else F[F_FILL, si, j]
            sq = 1.0
            lq = 1.0
            if refresh_stop:
                stop_px = _exit_level(P, St, W, t, si, j, np.bool_(True), sfb, bh, fill_eval, pc, pd,
                                      np.bool_(True), cash)
                if np.isfinite(stop_px):
                    sq = _exit_qty(P, St, W, t, si, j, np.int64(KIND_STOP), sfb, bh, fe, np.bool_(True),
                                   pc, pd, cash)
                if P.HAS_EXEC_SRC[si]:
                    I[I_SX_STOP_KEY, si, j] = stop_key
                    F[F_SX_STOP_PX, si, j] = stop_px
                    F[F_SX_STOP_Q, si, j] = sq
            else:
                stop_px = F[F_SX_STOP_PX, si, j]
            if refresh_limit:
                limit_px = _exit_level(P, St, W, t, si, j, np.bool_(False), lfb, bh, fill_eval, pc, pd,
                                       np.bool_(True), cash)
                if np.isfinite(limit_px):
                    lq = _exit_qty(P, St, W, t, si, j, np.int64(KIND_LIMIT), lfb, bh, fe, np.bool_(True),
                                   pc, pd, cash)
                if P.HAS_EXEC_SRC[si]:
                    I[I_SX_LIMIT_KEY, si, j] = limit_key
                    F[F_SX_LIMIT_PX, si, j] = limit_px
                    F[F_SX_LIMIT_Q, si, j] = lq
            else:
                limit_px = F[F_SX_LIMIT_PX, si, j]
            if St.AI[AI_STATUS] != ST_OK:
                return
            LV[0, si, j] = stop_px
            LV[1, si, j] = limit_px
            LV[2, si, j] = sq
            LV[3, si, j] = lq


# 8b B: the account arrays an exit level can read (the carried state less the bar histories and reports, which only
# the close writes): copied at the end of the open phase and before an attached exit's own fill.
@njit(cache=True)
def _ov_arr(cur, pre, opn):
    """In place: a value this fill did not change is the opening one; one only this fill changed is the live one;
    one that earlier fills of the bar changed too is the opening value plus this fill's change."""
    c = cur.reshape(-1)
    p = pre.reshape(-1)
    o = opn.reshape(-1)
    for k in range(c.size):
        x = c[k]
        y = p[k]
        z = o[k]
        if x == y or (x != x and y != y):
            c[k] = z
        elif not (y == z or (y != y and z != z)):
            c[k] = z + (x - y)


@njit(cache=True)
def _rs_arr(cur, live, view):
    """In place: back to the live values, except what the level evaluation wrote."""
    c = cur.reshape(-1)
    l = live.reshape(-1)
    v = view.reshape(-1)
    for k in range(c.size):
        x = c[k]
        y = v[k]
        if x == y or (x != x and y != y):
            c[k] = l[k]


@njit(cache=True)
def _acct_copy(St):
    return (St.F.copy(), St.I.copy(), St.SF.copy(), St.SI.copy(), St.A.copy(), St.AI.copy(), St.CB.copy(), St.GE.copy(), St.CC.copy(), St.EG.copy(), St.MK.copy(), St.X_ANY.copy(), St.OF.copy(), St.DVA.copy(), St.BN.copy(), St.BS.copy(), St.BY.copy(), St.BC.copy(), St.BF.copy(), St.ZM.copy(), St.FCM.copy(), St.RINV.copy(), St.PXS.copy(), St.PXL.copy(), St.PXS_ROW.copy(), St.PXL_ROW.copy(), St.TV_IN.copy(), St.TV_REASON.copy(), St.HANDLED.copy(), St.PVC.copy())


@njit(cache=True)
def _acct_empty(St):
    return (St.F[:0].copy(), St.I[:0].copy(), St.SF[:0].copy(), St.SI[:0].copy(), St.A[:0].copy(), St.AI[:0].copy(), St.CB[:0].copy(), St.GE[:0].copy(), St.CC[:0].copy(), St.EG[:0].copy(), St.MK[:0].copy(), St.X_ANY[:0].copy(), St.OF[:0].copy(), St.DVA[:0].copy(), St.BN[:0].copy(), St.BS[:0].copy(), St.BY[:0].copy(), St.BC[:0].copy(), St.BF[:0].copy(), St.ZM[:0].copy(), St.FCM[:0].copy(), St.RINV[:0].copy(), St.PXS[:0].copy(), St.PXL[:0].copy(), St.PXS_ROW[:0].copy(), St.PXL_ROW[:0].copy(), St.TV_IN[:0].copy(), St.TV_REASON[:0].copy(), St.HANDLED[:0].copy(), St.PVC[:0].copy())


@njit(cache=True)
def _acct_view(St, opn, pre):
    live = _acct_copy(St)
    _ov_arr(St.F, pre[0], opn[0])
    _ov_arr(St.I, pre[1], opn[1])
    _ov_arr(St.SF, pre[2], opn[2])
    _ov_arr(St.SI, pre[3], opn[3])
    _ov_arr(St.A, pre[4], opn[4])
    _ov_arr(St.AI, pre[5], opn[5])
    _ov_arr(St.CB, pre[6], opn[6])
    _ov_arr(St.GE, pre[7], opn[7])
    _ov_arr(St.CC, pre[8], opn[8])
    _ov_arr(St.EG, pre[9], opn[9])
    _ov_arr(St.MK, pre[10], opn[10])
    _ov_arr(St.X_ANY, pre[11], opn[11])
    _ov_arr(St.OF, pre[12], opn[12])
    _ov_arr(St.DVA, pre[13], opn[13])
    _ov_arr(St.BN, pre[14], opn[14])
    _ov_arr(St.BS, pre[15], opn[15])
    _ov_arr(St.BY, pre[16], opn[16])
    _ov_arr(St.BC, pre[17], opn[17])
    _ov_arr(St.BF, pre[18], opn[18])
    _ov_arr(St.ZM, pre[19], opn[19])
    _ov_arr(St.FCM, pre[20], opn[20])
    _ov_arr(St.RINV, pre[21], opn[21])
    _ov_arr(St.PXS, pre[22], opn[22])
    _ov_arr(St.PXL, pre[23], opn[23])
    _ov_arr(St.PXS_ROW, pre[24], opn[24])
    _ov_arr(St.PXL_ROW, pre[25], opn[25])
    _ov_arr(St.TV_IN, pre[26], opn[26])
    _ov_arr(St.TV_REASON, pre[27], opn[27])
    _ov_arr(St.HANDLED, pre[28], opn[28])
    _ov_arr(St.PVC, pre[29], opn[29])
    return live, _acct_copy(St)


@njit(cache=True)
def _acct_restore(St, live, view):
    _rs_arr(St.F, live[0], view[0])
    _rs_arr(St.I, live[1], view[1])
    _rs_arr(St.SF, live[2], view[2])
    _rs_arr(St.SI, live[3], view[3])
    _rs_arr(St.A, live[4], view[4])
    _rs_arr(St.AI, live[5], view[5])
    _rs_arr(St.CB, live[6], view[6])
    _rs_arr(St.GE, live[7], view[7])
    _rs_arr(St.CC, live[8], view[8])
    _rs_arr(St.EG, live[9], view[9])
    _rs_arr(St.MK, live[10], view[10])
    _rs_arr(St.X_ANY, live[11], view[11])
    _rs_arr(St.OF, live[12], view[12])
    _rs_arr(St.DVA, live[13], view[13])
    _rs_arr(St.BN, live[14], view[14])
    _rs_arr(St.BS, live[15], view[15])
    _rs_arr(St.BY, live[16], view[16])
    _rs_arr(St.BC, live[17], view[17])
    _rs_arr(St.BF, live[18], view[18])
    _rs_arr(St.ZM, live[19], view[19])
    _rs_arr(St.FCM, live[20], view[20])
    _rs_arr(St.RINV, live[21], view[21])
    _rs_arr(St.PXS, live[22], view[22])
    _rs_arr(St.PXL, live[23], view[23])
    _rs_arr(St.PXS_ROW, live[24], view[24])
    _rs_arr(St.PXL_ROW, live[25], view[25])
    _rs_arr(St.TV_IN, live[26], view[26])
    _rs_arr(St.TV_REASON, live[27], view[27])
    _rs_arr(St.HANDLED, live[28], view[28])
    _rs_arr(St.PVC, live[29], view[29])


@njit(cache=True)
def _ib_open(P, St, W, t):
    """_set_opening_levels: once per bar, after the open phase and before the bar's first intrabar
    or close entry fill (the main _fill_creation_time calls it there): every held position's
    resting levels from the account then, with the opening exposures of that account (A_IB_*: open
    marks over the open equity) and the equity at the prior close."""
    if W.ib_at[0] == t:
        return
    W.ib_at[0] = t
    A = St.A
    if P.NEED_IB_CTX:
        lvo, svo = _long_short(P, St, W, W.vopen, np.bool_(False))
        eqo = _account_equity(P, St, W, W.vopen)
        if not np.isfinite(eqo):
            eqo = A[A_CASH]
        if P.CAP:
            eqo = _eff_cap(P, eqo)
        if eqo == 0.0:
            eqo = 1.0
        A[A_IB_NE] = (lvo + svo) / eqo
        A[A_IB_LE] = lvo / eqo
        A[A_IB_SE] = svo / eqo
        A[A_IB_GE] = (lvo - svo) / eqo
    _ib_set(P, St, W, t, np.int64(-1), np.int64(-1))


@njit(cache=True)
def _ib_set(P, St, W, t, m, jj):
    """_ib_levels with the bar's opening context (the prior close equity, A_IB_* exposures); the
    context that the rest of the bar reads is kept."""
    A = St.A
    c_eq, c_ne, c_le, c_se, c_ge = NAN, NAN, NAN, NAN, NAN
    if P.NEED_IB_CTX:
        c_eq, c_ne, c_le, c_se, c_ge = A[A_CTX_EQ], A[A_CTX_NE], A[A_CTX_LE], A[A_CTX_SE], A[A_CTX_GE]
        A[A_CTX_EQ] = _eff_cap(P, A[A_PREV_CLOSE_EQ]) if P.CAP else A[A_PREV_CLOSE_EQ]
        A[A_CTX_NE] = A[A_IB_NE]
        A[A_CTX_LE] = A[A_IB_LE]
        A[A_CTX_SE] = A[A_IB_SE]
        A[A_CTX_GE] = A[A_IB_GE]
    _ib_levels(P, St, W, t, m, jj)
    if P.NEED_IB_CTX:
        A[A_CTX_EQ], A[A_CTX_NE], A[A_CTX_LE], A[A_CTX_SE], A[A_CTX_GE] = c_eq, c_ne, c_le, c_se, c_ge


@njit(cache=True)
def _intrabar_exits(P, St, W, t):
    """_eval_intrabar_exits: fill the resting intraday ExitStop / ExitLimit orders set this bar
    (W.ib_lv). Every resting level and its ExitQty is set before any of them fills: one symbol's
    intrabar exit must not move another resting order through the account, the strategy snapshot
    or the counts."""
    I = St.I
    F = St.F
    N = P.N
    LV = W.ib_lv
    for si in range(P.S):
        if not (P.XSTOP_T[si] == ET_INTRADAY or P.XLIMIT_T[si] == ET_INTRADAY):
            continue
        side = P.SIDE[si]
        for j in range(N):
            if I[I_ACTIVE, si, j] == 0 or LV[4, si, j] != t:
                continue
            stop_px = LV[0, si, j]
            limit_px = LV[1, si, j]
            if not (np.isfinite(stop_px) or np.isfinite(limit_px)):
                continue
            ek = I[I_E_KIND, si, j]
            attached = I[I_ENTRY_BAR, si, j] == t
            same_ib = attached and (ek == KIND_LIMIT or ek == KIND_STOP)
            h = float(P.PXH[t, j])
            lo = float(P.PXL[t, j])
            stop_touched = False
            limit_touched = False
            if np.isfinite(stop_px) and np.isfinite(lo) and np.isfinite(h):
                market = lo if side > 0 else h
                stop_touched = (market <= stop_px) if side > 0 else (market >= stop_px)
            if np.isfinite(limit_px) and np.isfinite(lo) and np.isfinite(h):
                market = h if side > 0 else lo
                limit_touched = (market >= limit_px) if side > 0 else (market <= limit_px)
            # W2-0b R2: a leg sized to nothing does not rest, so it never takes the bar from the other leg
            held = F[F_SHARES, si, j]
            if P.HAS_EXEC_SRC[si]:
                sq_, lq_ = F[F_SX_STOP_Q, si, j], F[F_SX_LIMIT_Q, si, j]
            else:
                sq_, lq_ = LV[2, si, j], LV[3, si, j]
            stop_touched = stop_touched and _part_leg_shares(P, si, t, j, held, pymax(0.0, pymin(1.0, sq_))) > 0.0
            limit_touched = limit_touched and _part_leg_shares(P, si, t, j, held, pymax(0.0, pymin(1.0, lq_))) > 0.0
            o = float(P.PXO[t, j])
            c = float(P.PXC[t, j])
            if same_ib and not P.SAME_BAR_EXIT:
                stop_touched = False
                limit_touched = False
            elif same_ib and P.RT_SAME_BAR:
                stop_touched = stop_touched and _can_same_bar(ek, KIND_STOP, P.AMB, side, o, c, np.bool_(True))
                limit_touched = limit_touched and _can_same_bar(ek, KIND_LIMIT, P.AMB, side, o, c, np.bool_(True))
            px = NAN
            kind = KIND_NONE
            if stop_touched and limit_touched:
                if P.AMB == AMB_STOP:
                    px, kind = stop_px, KIND_STOP
                elif P.AMB == AMB_TARGET:
                    px, kind = limit_px, KIND_LIMIT
                elif P.AMB == AMB_NEITHER:
                    kind = KIND_NONE
                elif np.isfinite(o) and ((side > 0 and o <= stop_px) or (side < 0 and o >= stop_px)):
                    px, kind = stop_px, KIND_STOP
                elif np.isfinite(o) and ((side > 0 and o >= limit_px) or (side < 0 and o <= limit_px)):
                    px, kind = limit_px, KIND_LIMIT
                elif not (np.isfinite(o) and np.isfinite(c)) or c == o:  # a doji takes the stop (Q8)
                    px, kind = stop_px, KIND_STOP
                elif c > o:
                    if side > 0:
                        px, kind = stop_px, KIND_STOP
                    else:
                        px, kind = limit_px, KIND_LIMIT
                else:
                    if side > 0:
                        px, kind = limit_px, KIND_LIMIT
                    else:
                        px, kind = stop_px, KIND_STOP
            elif stop_touched:
                px, kind = stop_px, KIND_STOP
            elif limit_touched:
                px, kind = limit_px, KIND_LIMIT
            if (kind != KIND_NONE and same_ib and not P.RT_SAME_BAR
                    and not _can_same_bar(ek, kind, P.AMB, side, o, c, np.bool_(False))):
                kind = KIND_NONE
            if kind == KIND_NONE:
                continue
            if np.isfinite(o):
                # R1b: an exit attached to a limit/stop entry exists only from its fill: a level already
                # through then fills at the entry's raw fill, never the earlier open
                ref = F[F_E_RAW, si, j] if same_ib and np.isfinite(F[F_E_RAW, si, j]) else o
                if kind == KIND_STOP:
                    px = pymin(ref, px) if side > 0 else pymax(ref, px)
                else:
                    px = pymax(ref, px) if side > 0 else pymin(ref, px)
            if P.HAS_EXEC_SRC[si]:
                qpct = F[F_SX_STOP_Q, si, j] if kind == KIND_STOP else F[F_SX_LIMIT_Q, si, j]
            else:  # The ExitQty evaluated when the order was placed this bar.
                qpct = LV[2, si, j] if kind == KIND_STOP else LV[3, si, j]
            sh0 = F[F_SHARES, si, j]
            cost_route = route_slippage_slot(-side, 2 if kind == KIND_STOP else 1, 0 if px == o else 1,
                                            px, stop_px if kind == KIND_STOP else limit_px)
            if P.RT_COMPOUNDED.size and kind == KIND_STOP and not attached and px == o and px != stop_px:
                cost_route = -2
            _close(P, St, W, t, si, j, px, kind, np.bool_(True), qpct, np.bool_(False), cost_route)
            if St.AI[AI_STATUS] != ST_OK:
                return
            if I[I_ACTIVE, si, j] != 0 and P.HAS_EXEC_SRC[si] and qpct < 1.0 and F[F_SHARES, si, j] != sh0:
                # A scheduled partial stop/limit fills once in its owner period
                # (RealTest); the next period places it again
                if kind == KIND_STOP:
                    F[F_SX_STOP_PX, si, j] = NAN
                else:
                    F[F_SX_LIMIT_PX, si, j] = NAN


@njit(cache=True)
def _early_exits(P, St, W, t):
    """C.1 exit_before_alloc: _eval_intrabar_exits before the allocation, runtime levels at
    the previous close equity (capped under capital sizing) and the P15 exposures; then the
    open long/short values, eq_mtm, the P15 exposures and the exposure-group book are
    redone. The close-phase call still runs for what is left."""
    A = St.A
    if P.NEED_IB_CTX:
        pc = A[A_PREV_CLOSE_EQ]
        A[A_CTX_EQ] = _eff_cap(P, pc) if P.CAP else pc
        A[A_CTX_NE] = A[A_NE_OPEN]
        A[A_CTX_LE] = A[A_LE_OPEN]
        A[A_CTX_SE] = A[A_SE_OPEN]
        A[A_CTX_GE] = A[A_GE_OPEN]
    cash0 = A[A_CASH]
    net0 = A[A_LONG_OPEN] + A[A_SHORT_OPEN]
    _ib_levels(P, St, W, t, np.int64(-1), np.int64(-1))
    if St.AI[AI_STATUS] != ST_OK:
        return
    _intrabar_exits(P, St, W, t)
    if St.AI[AI_STATUS] != ST_OK:
        return
    lv, sv = _long_short(P, St, W, W.vexp, np.bool_(False))  # the effective sides (TGT-13), decision-close marks
    A[A_LONG_OPEN] = lv
    A[A_SHORT_OPEN] = sv
    # A3: the decision-close account plus what the exits changed (their cash less their decision-close value)
    W.a3[1] = (A[A_CASH] - cash0) + ((lv + sv) - net0)
    eq_mtm = (A[A_PREV_CLOSE_EQ] if t > P.START else A[A_EQ_OPEN]) + W.a3[1]
    if not np.isfinite(eq_mtm):
        eq_mtm = A[A_CASH]
    if P.CAP:
        eq_mtm = _eff_cap(P, eq_mtm)
    St.AI[AI_EQ_ZERO] = 1 if eq_mtm == 0.0 else 0
    if eq_mtm == 0.0:
        eq_mtm = 1.0
    A[A_EQ_MTM] = eq_mtm
    A[A_NE_OPEN] = (lv + sv) / eq_mtm
    A[A_LE_OPEN] = lv / eq_mtm
    A[A_SE_OPEN] = sv / eq_mtm
    A[A_GE_OPEN] = (lv - sv) / eq_mtm
    if P.EG_N > 0:
        _recompute_eg(P, St, W, W.vexp, np.bool_(False))


@njit(cache=True)
def _update_watermarks(P, St, W, t, trk_only, close_only, skip_batch):
    """Update H/L at their existing phases, or completed C at the physical close.
    ``skip_batch`` excludes new close-batch/re-entry cells from the H/L update."""
    F = St.F
    I = St.I
    for si in range(P.S):
        if trk_only and not P.TRK[si]:
            continue
        for j in range(P.N):
            if I[I_ACTIVE, si, j] == 0:
                continue
            if skip_batch and I[I_ENTRY_BAR, si, j] == t or not close_only and _opened_at_close(St, t, si, j):
                continue
            if close_only:
                c = float(P.PHC[t, j])  # coarse closes are finite only on their eligible rows
                if np.isfinite(c):
                    cur = F[F_CHI, si, j]
                    F[F_CHI, si, j] = (c if c > cur else cur) if np.isfinite(cur) else c
                    cur = F[F_CLO, si, j]
                    F[F_CLO, si, j] = (c if c < cur else cur) if np.isfinite(cur) else c
            else:
                h = float(P.PXH[t, j])
                lo = float(P.PXL[t, j])
                if np.isfinite(h):
                    cur = F[F_HI, si, j]
                    F[F_HI, si, j] = (h if h > cur else cur) if np.isfinite(cur) else h
                if np.isfinite(lo):
                    cur = F[F_LO, si, j]
                    F[F_LO, si, j] = (lo if lo < cur else cur) if np.isfinite(cur) else lo


# ---------------------------------------------------------------------------
# Allocation (allocate_entries_realtest with Turns) and the cap book
# ---------------------------------------------------------------------------


@njit(cache=True)
def _close_held(P, t, si, j):
    """The release's view of _close's holds: no executable volume, an event-realism halt or LULD
    state, a zero-volume bar under the participation cost. A missing halt or LULD input keeps the
    release (the loop's release check does not raise on it)."""
    if not _volume_ok(P, t, si, j):
        return True
    if P.ER:
        h = P.ER_HALT[t, j]
        if not np.isfinite(h):
            return False
        if h != 0.0:
            return True
        u = P.ER_LULD[t, j]
        if not np.isfinite(u):
            return False
        if u != 0.0 or _er_no_volume(P, t, j):
            return True
    return False


@njit(cache=True)
def _release_mask(P, St, W, t):
    """_rt_next_open_exit_release_mask; W.rel is all False when it returns False."""
    I = St.I
    N = P.N
    any_all = False
    for si in range(P.S):
        for j in range(N):
            W.rel[si, j] = False
    if not P.RELEASE_ON:
        return False
    close_release = True
    for si in range(P.S):
        if not P.TRK[si] and P.ENTRY_TIME[si] != ET_THIS_CLOSE:
            close_release = False
            break
    for j in range(N):
        W.nxt[j] = t + 1 < P.D and P.OK_OPEN[t + 1, j] and np.isfinite(float(P.PXO[t, j]))
    for si in range(P.S):
        anyr = False
        # Match the loop's static, unclocked, homogeneous ThisClose slot release.
        # The deferred main batch still retains its pre-close cash sizing context.
        use_close_mat = (close_release and not P.HAS_EXEC_SRC[si] and P.EXIT_MAT_FLAG[si]
                         and P.XRULE_T[si] == ET_THIS_CLOSE and P.XQ_FULL[si]
                         and P.XSTOP_T[si] != ET_THIS_CLOSE and P.XSTOP_T[si] != ET_NEXT_CLOSE
                         and P.XLIMIT_T[si] != ET_THIS_CLOSE and P.XLIMIT_T[si] != ET_NEXT_CLOSE)
        for j in range(N):
            r = False
            # a pending full exit (not a close-queued one); a NextOpen exit decided at
            # this bar's close frees nothing for this bar's orders (native a_exit_lookahead)
            if (I[I_ACTIVE, si, j] != 0 and W.nxt[j] and I[I_P_EXIT, si, j] != 0
                    and not St.F[F_PX_QPCT, si, j] < 1.0 and P.XRULE_T[si] != ET_NEXT_CLOSE):
                r = True
            if (I[I_ACTIVE, si, j] != 0 and use_close_mat and P.OK_CLOSE[t, j]
                    and P.EXIT_MAT[si][t, j] and not _close_held(P, t, si, j)):
                r = True
            W.rel[si, j] = r
            anyr = anyr or r
        if anyr:
            for j in range(N):
                if W.rel[si, j] and I[I_ENTRY_BAR, si, j] == t:
                    W.rel[si, j] = False
                any_all = any_all or W.rel[si, j]
    if not any_all:
        for si in range(P.S):
            for j in range(N):
                W.rel[si, j] = False
    return any_all


@njit(cache=True)
def _cap_adjust(P, St, si, dpos, dnew, old_notional, new_notional):
    delta = abs(new_notional) - abs(old_notional)
    for g in range(P.G):
        if not P.CAP_MEM[g, si]:
            continue
        St.CB[CB_POS, g] += dpos
        St.CB[CB_NEW, g] += dnew
        if P.SIDE[si] >= 0:
            St.CB[CB_LV, g] += delta
        else:
            St.CB[CB_SV, g] -= delta


@njit(cache=True)
def _build_occ(P, St, W):
    """Each strategy's occupied cells in ascending symbol order (W.occ[si, :W.occ_n[si]]): a
    position, a resting or latent order, an exit this bar or a deferred ThisClose order. A
    cell outside the list adds nothing to a slot count, cap book or exposure sum, so those
    scans may visit only the list. Rebuilt by each user: fills and exits change it."""
    I = St.I
    for si in range(P.S):
        n = 0
        for j in range(P.N):
            if (I[I_ACTIVE, si, j] != 0 or I[I_PEND, si, j] != 0 or I[I_LAT, si, j] != 0
                    or I[I_EXITED, si, j] != 0 or W.dc_union[si, j]):
                W.occ[si, n] = j
                n += 1
        W.occ_n[si] = n


@njit(cache=True)
def _recompute_caps(P, St, W, t, px, use_rel):
    """_recompute_stats_group_caps at the prices ``px`` (the P16 call releases W.rel's
    slots; resting orders count). Active values split by the
    effective side."""
    I = St.I
    F = St.F
    N = P.N
    pv = P.PV
    if P.BND_NEW and St.BS[0] != t:
        St.BN[:] = 0.0
        St.BS[0] = t
    if P.BND_SYM:
        St.BY[:] = 0.0
    if P.BND_CAT:
        St.BC[:] = 0.0
    if P.BND_CASH:
        for g in range(P.G):
            if P.SHARED:
                St.BF[g] = St.A[A_CASH]
            else:
                count = 0
                for si in range(P.S):
                    if P.CAP_MEM[g, si]:
                        W.buf_l[count] = St.SF[SF_CASH, si]
                        count += 1
                St.BF[g] = npsum(W.buf_l, count) if count else 0.0
    if P.BND_CASH and P.FCASH:
        for g in range(P.G):
            St.BF[g] = _futures_cash(P, St, W, -1, g, use_rel, St.BF[g])
    for g in range(P.G):
        St.CB[CB_POS, g] = 0.0
        St.CB[CB_NEW, g] = 0.0
        St.CB[CB_LV, g] = 0.0
        St.CB[CB_SV, g] = 0.0
    if St.ZM.size:
        St.ZM[:] = False
    St.HANDLED[:] = False
    _build_occ(P, St, W)
    for kk in range(P.CAP_STRATS.shape[0]):
        si = P.CAP_STRATS[kk]
        tg = P.TGT[si]
        sd = P.SIDE[si]
        m = 0
        for q in range(W.occ_n[si]):
            j = W.occ[si, q]
            if I[I_ACTIVE, si, j] != 0 and not (use_rel and W.rel[si, j]):
                side = I[I_TSIDE, si, j] if tg else sd
                v = (abs(F[F_SHARES, si, j]) * px[j]) * _pv(P, j)
                if v != v:
                    v = 0.0
                W.buf_l[m] = v if side > 0 else 0.0
                W.buf_s[m] = v if side < 0 else 0.0
                m += 1
        W.acnt[si] = float(m)
        W.al[si] = 0.0
        W.as_[si] = 0.0
        if m:
            W.al[si] = npsum(W.buf_l, m)
            W.as_[si] = npsum(W.buf_s, m)
        # a resting order takes a slot; a spill remainder only adds money (its position
        # holds the slot)
        m = 0
        c = 0
        for q in range(W.occ_n[si]):
            j = W.occ[si, q]
            ps = F[F_P_SHARES, si, j]
            if I[I_PEND, si, j] != 0 and np.isfinite(ps) and abs(ps) > 0.0:
                v = (abs(ps) * _pending_cap_anchor(P, St, si, j, px[j])) * _pv(P, j)  # at its order price
                W.buf_l[m] = 0.0 if v != v else v
                m += 1
                if I[I_ACTIVE, si, j] == 0:
                    c += 1
        W.pcnt[si] = float(c)
        W.pvn[si] = float(m)
        W.pval[si] = npsum(W.buf_l, m) if m else 0.0
    for g in range(P.G):
        for kk in range(P.CAP_STRATS.shape[0]):
            si = P.CAP_STRATS[kk]
            if not P.CAP_MEM[g, si]:
                continue
            St.CB[CB_POS, g] += W.acnt[si]
            St.CB[CB_POS, g] += W.pcnt[si]
            if W.acnt[si] != 0.0:
                St.CB[CB_LV, g] += W.al[si]
                St.CB[CB_SV, g] -= W.as_[si]
            if W.pvn[si] != 0.0:
                if P.SIDE[si] > 0:
                    St.CB[CB_LV, g] += W.pval[si]
                else:
                    St.CB[CB_SV, g] -= W.pval[si]
            if P.BND_SYM or P.BND_CAT or P.BND_CASH:
                # an unoccupied cell adds +0.0 to non-negative books: skipping it is exact
                for q in range(W.occ_n[si]):
                    j = W.occ[si, q]
                    value = 0.0
                    if I[I_ACTIVE, si, j] != 0 and not (use_rel and W.rel[si, j]):
                        value = (abs(F[F_SHARES, si, j]) * px[j]) * _pv(P, j)
                    pending = 0.0
                    commission = 0.0
                    ps = F[F_P_SHARES, si, j]
                    if I[I_PEND, si, j] != 0 and np.isfinite(ps) and abs(ps) > 0.0:
                        anchor = px[j]
                        if P.ORDER_PRICE[si] and np.isfinite(F[F_P_QREF, si, j]) and F[F_P_QREF, si, j] > 0.0:
                            anchor = F[F_P_QREF, si, j]
                        elif np.isfinite(F[F_P_LIMIT, si, j]):
                            anchor = F[F_P_LIMIT, si, j]
                        elif np.isfinite(F[F_P_STOP, si, j]):
                            anchor = F[F_P_STOP, si, j]
                        pending = (abs(ps) * anchor) * _pv(P, j)
                        if P.BND_CASH:
                            commission = _fill_commission(P, St, t, si, j, abs(ps), anchor, np.bool_(False), 0, t)
                    value += pending
                    if not np.isfinite(value):
                        continue
                    if P.BND_SYM:
                        St.BY[g, j] += value
                    if P.BND_CAT:
                        category = I[I_ECAT, si, j]
                        index = np.searchsorted(P.BND_KEYS, category)
                        St.BC[g, index] += value
                    if P.BND_CASH and pending != 0.0:
                        unit = St.FCM[1, si, j] if St.FCM.size else 0.0
                        St.BF[g] -= abs(ps) * unit - commission if np.isfinite(unit) and unit != 0.0 else float(P.SIDE[si]) * pending - commission


@njit(cache=True)
def _max_setups(P, St, W, t, reentry, real_due):
    """MaxSetups per allocation phase into W.maxsetups (1,000,000 when unset or not
    finite, with a warning for a non-finite formula); False after an int32 overflow."""
    I = St.I
    F = St.F
    N = P.N
    S = P.S
    for si in range(S):
        W.maxsetups[si] = 1_000_000
        if P.MS_KIND[si] == 0:
            continue
        first_j = _first_cand(P, St, W, si, t, reentry, real_due)
        if first_j < 0:
            continue
        if P.MS_KIND[si] == 1:
            W.maxsetups[si] = P.MS_STATIC[si]
            continue
        jm = first_j
        fb = entry_formula_bar(P, si, t, t, jm)
        eqb = _eq_base(P, St, si)
        pend_ms = 0
        for q in range(W.occ_n[si]):  # built by _allocate, the only caller
            j = W.occ[si, q]
            ps = F[F_P_SHARES, si, j]
            if I[I_PEND, si, j] != 0 and np.isfinite(ps) and abs(ps) > 0.0:
                pend_ms += 1
        if P.MS_KIND[si] == 3:
            # the AST family (_eval_expr_fallback_ast): no warning for a non-finite value
            o = W.ss_outer
            o[V_NETEXP] = St.A[A_NE_OPEN]
            o[V_LONGEXP] = St.A[A_LE_OPEN]
            o[V_SHORTEXP] = St.A[A_SE_OPEN]
            o[V_GROSSEXP] = St.A[A_GE_OPEN]
            o[V_POSCOUNT] = float(_count(I, I_ACTIVE, si, N))
            o[V_PENDCOUNT] = float(pend_ms)
            o[V_EQUITY] = eqb
            o[V_CASH] = _strat_cash(P, St, si)
            o[V_BARS_HELD] = 0.0
            o[V_FILL_PRICE] = 0.0
            o[V_ORDER_SRC] = OS_WORKING  # OrderSum counts the working orders, as RES-5's passes
            v = run_expr(P, St, W, P.MS_CODE[si], P.MS_CONST[si], si, jm, fb if fb >= 0 else t, t)
            o[V_ORDER_SRC] = OS_SCHED
            if not np.isfinite(v):
                continue
        else:
            v = eval_flatexpr_scalar(
                P.MS_OPS[si], P.MS_VALS[si], P.MS_CH[si], P.MS_MIDS[si],
                t, jm, 0, 0.0, P.MATRIX_STACK,
                St.A[A_NE_OPEN], St.A[A_LE_OPEN], St.A[A_SE_OPEN], St.A[A_GE_OPEN],
                _count(I, I_ACTIVE, si, N), pend_ms, eqb, _strat_cash(P, St, si), St.A[A_CORE_PNL],
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                NAN, NAN, NAN, NAN, 0.0, fb, row_maps=P.ROW_MAPS,
                strategy_bars_per_year=P.BPY[si], strategy_bars_per_quarter=P.BPQ[si],
                strategy_bars_per_month=P.BPM[si], strategy_bars_per_week=P.BPW[si],
                strategy_entries=float(St.SI[SI_PREV_ENTRIES, si]), strategy_exits=float(St.SI[SI_PREV_EXITS, si]),
                strategy_wins=float(St.SI[SI_PREV_WINS, si]), strategy_losses=float(St.SI[SI_PREV_LOSSES, si]),
                strategy_win_pct=St.SF[SF_PREV_WIN_PCT, si], strategy_loss_pct=St.SF[SF_PREV_LOSS_PCT, si],
                strategy_win_pct_alloc=St.SF[SF_PREV_WIN_PCT_ALLOC, si],
                strategy_loss_pct_alloc=St.SF[SF_PREV_LOSS_PCT_ALLOC, si],
            )
            if not np.isfinite(v):
                _warn(St, np.int64(H_MAX_SETUPS), si, jm, t, v)
                continue
        f = np.floor(v + 0.5)
        if f >= 2147483648.0:
            _fail(St, t, np.int64(ST_VALUE_ERROR), np.int64(0))
            return False
        W.maxsetups[si] = int(f) if f > 0.0 else 0
    return True


@njit(cache=True)
def _pending_exposure(P, St, t, real_only):
    """Signed long/short value of the working orders, row-major: at the stored limit,
    else stop, else the open; zero shares add nothing. ``real_only``: the account's
    orders, which a real strategy reads (E.4: tracker rows skipped)."""
    I = St.I
    F = St.F
    ol = 0.0
    os_ = 0.0
    for m in range(P.S):
        if real_only and P.TRK[m]:
            continue
        for jj in range(P.N):
            if I[I_PEND, m, jj] == 0:
                continue
            lp = F[F_P_LIMIT, m, jj]
            sp = F[F_P_STOP, m, jj]
            px = lp if np.isfinite(lp) else (sp if np.isfinite(sp) else float(P.PXO[t, jj]))
            if not (np.isfinite(px) and px > 0.0):
                continue
            v = (F[F_P_SHARES, m, jj] * px) * _pv(P, jj)
            if v > 0.0:
                ol += v
            else:
                os_ += v
    return ol, os_


@njit(cache=True)
def _reserved_orders(P, St):
    """The account's working orders and spill remainders as money-cap reservations: signed
    long and short value of each real row's frozen (remaining) shares at its order price
    (the stored limit, else stop; a market remainder at its position's fill price),
    row-major (the loop's _reserved_order_values)."""
    I = St.I
    F = St.F
    rl = 0.0
    rs = 0.0
    for m in range(P.S):
        if P.TRK[m]:
            continue
        for jj in range(P.N):
            if I[I_PEND, m, jj] == 0:
                continue
            ps = F[F_P_SHARES, m, jj]
            if not (np.isfinite(ps) and ps != 0.0):
                continue
            px = F[F_P_LIMIT, m, jj]
            if not np.isfinite(px):
                px = F[F_P_STOP, m, jj]
            if not np.isfinite(px) and I[I_ACTIVE, m, jj] != 0:
                px = F[F_FILL, m, jj]
            if not (np.isfinite(px) and px > 0.0):
                continue
            v = (ps * px) * _pv(P, jj)
            if v > 0.0:
                rl += v
            else:
                rs += v
    return rl, rs


@njit(cache=True)
def _queued_close_reserved(P, St, W, t, rl, rs, nb):
    """The ThisClose orders queued for this close (the first ``nb`` deferred batches) added to the
    long and short reservations at their order price (the loop's _queued_close_reservation_values)."""
    for b in range(nb):
        for k in range(W.dc_n[b]):
            si = W.dc_si[b, k]
            j = W.dc_j[b, k]
            if P.TRK[si] or not W.dc_union[si, j]:
                continue
            opx = _anchor(P, St, t, si, j, float(P.PXC[t, j]))
            if not (np.isfinite(opx) and opx > 0.0):
                opx = float(W.vclose[j])
            v = ((float(P.SIDE[si]) * W.dc_sh[b, k]) * opx) * _pv(P, j)
            if v > 0.0:
                rl += v
            elif v < 0.0:
                rs += v
    return rl, rs


@njit(cache=True)
def _ss_flat(P, St, W, t, si, j, wj, bar, fb, lv, sv, pend, live, warn, oo, cne):
    """A FlatExpr SetupSkip (the loop's _eval_runtime_expr route); True skips. A
    missing value skips silently; infinity skips and warns (``warn``; symbol ``wj``).
    ``live``: the RealTest allocation's pass, where OrderNetExp is the exposure
    scheduled so far (elsewhere the working orders' net exposure). ``oo``: NetExp and
    OrderNetExp under setupskip_netexp_source order_only (the caller's orders-only value);
    ``cne``: the candidate order's NetExp in the live allocation (0 elsewhere)."""
    A = St.A
    eq = A[A_SS_EQ_MTM]
    ne = (lv + sv) / eq + cne
    if P.SS_ORDER_ONLY:
        ne = oo
        one = oo
    elif live:
        one = ((lv - A[A_LONG_OPEN]) + (sv - A[A_SHORT_OPEN])) / eq
    else:  # SSG-5: the working orders' net exposure (it read 0.0 off the live pass)
        one = (lv + sv) / eq - (A[A_LONG_OPEN] + A[A_SHORT_OPEN]) / eq
    ents = float(St.SI[SI_PREV_ENTRIES, si])
    exs = float(St.SI[SI_PREV_EXITS, si])
    wins = float(St.SI[SI_PREV_WINS, si])
    losses = float(St.SI[SI_PREV_LOSSES, si])
    wpct = St.SF[SF_PREV_WIN_PCT, si]
    lpct = St.SF[SF_PREV_LOSS_PCT, si]
    v = eval_flatexpr_scalar(
        P.SSF_OPS[si], P.SSF_VALS[si], P.SSF_CH[si], P.SSF_MIDS[si],
        bar, j, 0, NAN, P.MATRIX_STACK,
        ne, lv / eq, sv / eq, (lv - sv) / eq,
        _count(St.I, I_ACTIVE, si, P.N), pend, ss_eq_base(P, St, si), _strat_cash(P, St, si), A[A_CORE_PNL],
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        NAN, NAN, NAN, NAN, 0.0, fb,
        strategy_bars_per_year=P.BPY[si], strategy_bars_per_quarter=P.BPQ[si],
        strategy_bars_per_month=P.BPM[si], strategy_bars_per_week=P.BPW[si],
        strategy_entries=ents, strategy_exits=exs, strategy_wins=wins, strategy_losses=losses,
        strategy_win_pct=wpct, strategy_loss_pct=lpct,
        strategy_win_pct_alloc=St.SF[SF_PREV_WIN_PCT_ALLOC, si],
        strategy_loss_pct_alloc=St.SF[SF_PREV_LOSS_PCT_ALLOC, si],
        order_net_exp=one, row_maps=P.ROW_MAPS,
    )
    if not np.isfinite(v):
        if warn and not np.isnan(v):
            _warn(St, np.int64(H_SETUP_SKIP), si, wj, t, v)
        return True
    return v != 0.0


@njit(cache=True)
def _ss_flat_snapshot(P, St, W, t, si, reentry, write):
    """The allocation snapshot of a FlatExpr SetupSkip over the strategy's candidates, on
    the P18 snapshot exposures: one evaluation for a symbol-invariant expression (warning
    without a symbol), else one per candidate. The Python selectors use the values
    (``write`` into W.al_skip); RealTest only emits the warnings. More candidates than
    max(64, N // 2) take the loop's batch evaluator: left to the loop."""
    real_due = _real_reentry_due(P, St, reentry)
    count = 0
    for j in range(P.N):
        if _cand(P, St, W, si, t, j, reentry, real_due):
            count += 1
    if count == 0:
        return
    # a real strategy reads the account's working orders (E.4, see _bar)
    k = 2 if (P.HAS_TRK and not P.TRK[si]) else 0
    lv = W.ss_snap[k]
    sv = W.ss_snap[k + 1]
    oo = (W.ss_snap[k + 4] + W.ss_snap[k + 5]) / St.A[A_SS_EQ_MTM]
    pend = _count(St.I, I_PEND, si, P.N)
    if P.SS_MODE[si] == 1 and not P.HAS_ENTRY_SRC[si]:
        fb = entry_formula_bar(P, si, t, t, 0)
        skip = _ss_flat(P, St, W, t, si, 0, -1, fb, fb, lv, sv, pend, np.bool_(False), np.bool_(True), oo, 0.0)
        if write:
            for j in range(P.N):
                W.al_skip[si, 0, j] = skip
        return
    if P.SS_MODE[si] == 2 and count > max(64, P.N // 2) and not P.HAS_ENTRY_SRC[si]:
        _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_SETUP_SKIP_BATCH))
        return
    for j in range(P.N):
        if not _cand(P, St, W, si, t, j, reentry, real_due):
            continue
        fb = entry_formula_bar(P, si, t, t, j)
        skip = _ss_flat(P, St, W, t, si, j, j, fb, fb, lv, sv, pend, np.bool_(False), np.bool_(True), oo, 0.0)
        if write:
            W.al_skip[si, 0, j] = skip


@njit(cache=True)
def _setup_skip_at_fill(P, St, W, t, si, j):
    """_eval_setup_skip_at_fill (Python selectors): SetupSkip again at the fill, with the
    live book plus the working orders."""
    ol, os_ = _pending_exposure(P, St, t, P.HAS_TRK and not P.TRK[si])
    oo = 0.0  # order_only: the candidate's own working order (0.0 without one)
    if P.SS_ORDER_ONLY and St.I[I_PEND, si, j] != 0:
        lp = St.F[F_P_LIMIT, si, j]
        sp = St.F[F_P_STOP, si, j]
        px = lp if np.isfinite(lp) else (sp if np.isfinite(sp) else float(P.PXO[t, j]))
        if np.isfinite(px) and px > 0.0:
            oo = (St.F[F_P_SHARES, si, j] * px) * _pv(P, j)
    oo = oo / St.A[A_SS_EQ_MTM]
    if P.SSF_FLAG[si]:
        fb = entry_formula_bar(P, si, t, t, j)
        return _ss_flat(P, St, W, t, si, j, j, fb, fb, St.A[A_LONG_OPEN] + ol, St.A[A_SHORT_OPEN] + os_,
                        _count(St.I, I_PEND, si, P.N), np.bool_(False), np.bool_(True), oo, 0.0)
    return eval_setup_skip(P, St, W, t, si, j, St.A[A_LONG_OPEN] + ol, St.A[A_SHORT_OPEN] + os_,
                           np.bool_(False), oo, NAN, 0.0)


@njit(cache=True)
def _cat(P, si, t, j):
    """The candidate's category on bar t (0 = none, exempt)."""
    m = P.CAT_MID[si]
    if m < 0:
        return 0
    v = P.CATV[m, t, j]
    return np.int64(v) if np.isfinite(v) else 0


@njit(cache=True)
def _cat_blocked(P, St, W, t, si, j, dx):
    """The RealTest allocator's strategy and StatsGroup MaxSameCategory check: occupants
    (live, not released, or resting orders) by reserved category plus this call's
    scheduled cells by today's category."""
    c = _cat(P, si, t, j)
    if c == 0:
        return False
    I = St.I
    cap = P.CAT_CAP[si]
    if cap >= 0:
        cnt = 0
        for k in range(P.N):
            if ((I[I_ACTIVE, si, k] != 0 and not W.rel[si, k]) or W.pcat[si, k]  # CAT-7
                    or (dx and W.dc_union[si, k])
                    or (P.LAT > 0 and I[I_LAT, si, k] != 0)) and I[I_ECAT, si, k] == c:
                cnt += 1
            if W.sched[si, k] and _cat(P, si, t, k) == c:
                cnt += 1
        if cnt >= cap:
            _refuse(P, St, t, si, j, REJ_MAX_SAME_CATEGORY, "max_same_category")
            return True
    for g in range(P.GS):
        gcap = P.SG_MSC[g]
        if gcap < 0 or not P.SG_MEM[g, si]:
            continue
        cnt = 0
        for m in range(P.S):
            if not P.SG_MEM[g, m]:
                continue
            for k in range(P.N):
                if ((I[I_ACTIVE, m, k] != 0 and not W.rel[m, k]) or W.pcat[m, k]  # CAT-7
                        or (dx and W.dc_union[m, k])
                        or (P.LAT > 0 and I[I_LAT, m, k] != 0)) and I[I_ECAT, m, k] == c:
                    cnt += 1
                if W.sched[m, k] and _cat(P, m, t, k) == c:
                    cnt += 1
        if cnt >= gcap:
            _refuse(P, St, t, si, j, REJ_MAX_SAME_CATEGORY, "max_same_category", g)
            return True
    return False


@njit(cache=True)
def _release_ecat(P, St):
    """_release_unoccupied_categories."""
    I = St.I
    for si in range(P.S):
        for j in range(P.N):
            if I[I_ACTIVE, si, j] == 0 and I[I_PEND, si, j] == 0 and not (P.LAT > 0 and I[I_LAT, si, j] != 0):
                I[I_ECAT, si, j] = 0  # a latent order keeps its category


@njit(cache=True)
def _reserve_ecat(P, St, t, mask):
    """_reserve_scheduled_categories."""
    for si in range(P.S):
        for j in range(P.N):
            if mask[si, j]:
                St.I[I_ECAT, si, j] = _cat(P, si, t, j)


@njit(cache=True)
def _recompute_eg(P, St, W, px, use_rel):
    """_recompute_exp_groups (compute_exposure_group_values), trackers skipped."""
    I = St.I
    for g in range(P.EG_N):
        lv = 0.0
        sv = 0.0
        for si in range(P.S):
            if not P.EG_MEM[g, si] or P.TRK[si]:
                continue
            for j in range(P.N):
                if I[I_ACTIVE, si, j] != 0 and not (use_rel and W.rel[si, j]):
                    v = ((_eside(P, St, si, j) * St.F[F_SHARES, si, j]) * px[j]) * _pv(P, j)
                    if not np.isfinite(v):
                        continue  # CAT-5: an unvalued position counts nothing
                    if v > 0.0:
                        lv += v
                    else:
                        sv += v
        St.EG[EG_L, g] = lv
        St.EG[EG_S, g] = sv


@njit(cache=True)
def _strategy_scores(P, St, W, t):
    """C.2 dynamic StrategyScore, once per bar before the allocation: each formula at the
    open context (P15 exposures, the strategy's counts, equity base and cash), the strategy
    snapshot at the decision bar (SSS-6), on the setup row of the first candidate
    symbol; a strategy without a candidate is skipped (E2); a non-finite value warns and
    counts as 0 (SSS-2).
    Then the strategy order, highest score first (stable), in W.sord."""
    A = St.A
    SF = St.SF
    for si in range(P.S):
        if not P.SC_FLAG[si]:
            continue
        j = -1
        for jj in range(P.N):
            if _signal(P, W, si, t, jj):
                j = jj
                break
        if j < 0:
            continue  # Wave E E2: no candidate, the score keeps its last value (orders nothing here)
        fb = entry_formula_bar(P, si, t, t, j)
        # SSS-6: the strategy snapshot at the decision bar, as the exit rules read it
        _sizing_snapshot(P, St, W, t, si, fb, np.bool_(True))
        own, acct = _own_account(P, St, W, t, si, fb, P.QSNAP[si, 2])
        v = eval_flatexpr_scalar(
            P.SC_OPS[si], P.SC_VALS[si], P.SC_CH[si], P.SC_MIDS[si],
            t, j, 0, 0.0, P.MATRIX_STACK,
            A[A_NE_OPEN], A[A_LE_OPEN], A[A_SE_OPEN], A[A_GE_OPEN],
            _count(St.I, I_ACTIVE, si, P.N), _count(St.I, I_PEND, si, P.N),
            _eq_base(P, St, si), _strat_cash(P, St, si), A[A_CORE_PNL],
            0.0, W.snap[3], W.snap[4],
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            NAN, NAN, NAN, NAN, 0.0, fb,
            strategy_m2m=W.snap[0], strategy_mae=W.snap[1], strategy_mfe=W.snap[2],
            strategy_drawdown_dlr=W.snap[5], strategy_drawdown_bars=W.snap[6],
            strategy_bars_per_year=P.BPY[si], strategy_bars_per_quarter=P.BPQ[si],
            strategy_bars_per_month=P.BPM[si], strategy_bars_per_week=P.BPW[si],
            strategy_win_pct_alloc=SF[SF_PREV_WIN_PCT_ALLOC, si],
            strategy_loss_pct_alloc=SF[SF_PREV_LOSS_PCT_ALLOC, si],
            row_maps=P.ROW_MAPS,
            own_equity=own, account_equity=acct,
        )
        if np.isfinite(v):
            SF[SF_SCORE, si] = v
        else:  # SSS-2: a non-finite score counts as 0 (RealTest)
            SF[SF_SCORE, si] = 0.0
            _warn(St, np.int64(H_STRAT_SCORE), si, j, t, v)
    neg = np.empty(P.S)
    for si in range(P.S):
        neg[si] = -SF[SF_SCORE, si]
    order = np.argsort(neg, kind="mergesort")
    for k in range(P.S):
        W.sord[k] = order[k]


@njit(cache=True)
def _max_positions(P, St, W, t, reentry):
    """B.5 + C.5: MaxPositions of this allocation call into W.maxpos. Outside the re-entry
    phase, "blocked" holds each strategy's exited slots (floor 0) and
    rt_stage_cap_to_free_slots (with exit_before_alloc) gives them back."""
    for si in range(P.S):
        # a varying multiplier is read at the strategy's setup row
        mp = P.MAXPOS_T[entry_formula_bar(P, si, t, t, 0), si]
        if not reentry and (P.SGX == 1 or P.STAGE):
            ex = _count(St.I, I_EXITED, si, P.N)
            if P.SGX == 1:
                mp = mp - ex if mp - ex > 0 else 0
            if P.STAGE and P.SGX == 1:  # Only slots held by the selected mode are restored.
                mp = mp + ex
        W.maxpos[si] = mp


@njit(cache=True)
def _allocate_py(P, St, W, t, reentry):
    """_allocate_sched_mask for the sequential, turns and global selectors: SetupSkip
    from the bar's snapshot, the loop's own allocator, the MaxPerTurn trim and the
    creation order. Fills W.sched (shares stay zero) and W.order; returns the count of
    plans (cells with a non-finite EntryScore stay scheduled but make no plan).
    Numba's cache of this module does not track allocator.py, so a change to those
    allocators must also change this file, or a warm cache keeps the old allocator."""
    I = St.I
    F = St.F
    S = P.S
    N = P.N
    real_due = _real_reentry_due(P, St, reentry)
    any_cand = False
    for si in range(S):
        W.sched_cnt[si] = 0
        for j in range(N):
            W.sched[si, j] = False
            W.sched_sh[si, j] = 0.0
            if _cand(P, St, W, si, t, j, reentry, real_due):
                any_cand = True
    any_pend = False
    for si in range(S):
        for j in range(N):
            if I[I_PEND, si, j] != 0:
                any_pend = True
    if not any_cand and not any_pend:
        return 0
    _build_occ(P, St, W)  # _max_setups counts resting orders over it
    if not _max_setups(P, St, W, t, reentry, real_due):
        return 0
    _max_positions(P, St, W, t, reentry)
    for si in range(S):
        c = 0
        for j in range(N):
            ps = F[F_P_SHARES, si, j]
            if I[I_PEND, si, j] != 0 and np.isfinite(ps) and abs(ps) > 0.0:
                c += 1
            W.al_sig[si, 0, j] = _cand(P, St, W, si, t, j, reentry, real_due)
            W.al_score[si, 0, j] = _score(P, W, si, t, j)
            W.al_skip[si, 0, j] = (P.SS_MAT[0, 0, 0] if P.SS_MAT.size == 1
                                     else P.SS_MAT[si, t, j])
            W.al_act[si, j] = I[I_ACTIVE, si, j] != 0 or (P.LAT > 0 and I[I_LAT, si, j] != 0)
            W.al_pend[si, j] = I[I_PEND, si, j] != 0
            W.al_exit[si, j] = I[I_EXITED, si, j] != 0
            W.al_wap[si, j] = I[I_WAS_ACTIVE, si, j] != 0
            if P.CAT_ON:
                W.al_catv[si, 0, j] = _cat(P, si, t, j)
                W.al_ecat[si, j] = I[I_ECAT, si, j]
        W.al_pcnt[si] = c
        W.al_ms[si] = W.maxsetups[si]
    for j in range(N):
        W.al_univ[0, j] = P.UNIV[t, j]
    # a runtime SetupSkip overrides the static rows on every candidate cell
    for si in range(S):
        if P.SSF_FLAG[si]:
            _ss_flat_snapshot(P, St, W, t, si, reentry, np.bool_(True))
            if St.AI[AI_STATUS] != ST_OK:
                return 0
            continue
        if not P.SS_FLAG[si]:
            continue
        k = 2 if (P.HAS_TRK and not P.TRK[si]) else 0
        for j in range(N):
            if W.al_sig[si, 0, j]:
                W.al_skip[si, 0, j] = eval_setup_skip(P, St, W, t, si, j, W.ss_snap[k],
                                                      W.ss_snap[k + 1], np.bool_(False),
                                                      (W.ss_snap[k + 4] + W.ss_snap[k + 5]) / St.A[A_SS_EQ_MTM],
                                                      NAN, 0.0)
    W.al_detail[:] = 0
    if P.HAS_SCORES:
        mask, reasons = _allocate_py_scored(P, St, W, t)
    elif P.SELECTOR == SEL_SEQUENTIAL:
        mask, reasons, _ = allocate_entries_sequential(
            0, W.al_sig, W.al_score, W.al_skip, P.XDEP_IDS, P.XDEP_CNT, W.al_univ, W.al_act,
            W.al_pend, W.al_exit, W.al_wap, W.maxpos, W.al_pcnt, W.al_ms, P.SG_MEM,
            P.SG_MSS, P.BLOCK_REENTRY, P.REQ_FLAT_PREV, P.ALLOW_MULTI, P.SIDE, P.ALLOW_OPP,
            True, W.al_catv, W.al_catc, W.al_ecat, W.al_gcat, W.al_trk, W.al_detail if P.REFUSED else None,
            St.I[I_TSIDE])
    elif P.SELECTOR == SEL_TURNS:
        mask, reasons, _ = allocate_entries_turns(
            0, W.al_sig, W.al_score, W.al_skip, P.XDEP_IDS, P.XDEP_CNT, W.al_univ, W.al_act,
            W.al_pend, W.al_exit, W.al_wap, W.maxpos, W.al_pcnt, W.al_ms, P.SG_MEM,
            P.SG_MSS, P.BLOCK_REENTRY, P.REQ_FLAT_PREV, P.ALLOW_MULTI, P.SIDE, P.ALLOW_OPP,
            True, W.al_catv, W.al_catc, W.al_ecat, W.al_gcat, W.al_trk, W.al_detail if P.REFUSED else None,
            St.I[I_TSIDE])
    else:
        mask, reasons, _ = allocate_entries_global(
            0, W.al_sig, W.al_score, W.al_skip, P.XDEP_IDS, P.XDEP_CNT, W.al_univ, W.al_act,
            W.al_pend, W.al_exit, W.al_wap, W.maxpos, W.al_pcnt, W.al_ms, P.SG_MEM,
            P.SG_MSS, P.BLOCK_REENTRY, P.REQ_FLAT_PREV, P.ALLOW_MULTI, P.SIDE, P.ALLOW_OPP,
            True, W.al_catv, W.al_catc, W.al_ecat, W.al_gcat, W.al_trk, W.al_detail if P.REFUSED else None,
            St.I[I_TSIDE])
    if P.REFUSED:
        for si in range(S):
            for j in range(N):
                code = reasons[si, j]
                if code == 0 or W.al_act[si, j] or W.al_pend[si, j]:
                    continue
                owner, subtype = W.al_detail[si, j]
                cap = ""
                if code == REJ_CAPACITY:
                    cap = "max_setups" if subtype else "max_positions"
                elif code == REJ_EXTERN:
                    cap = "extern"
                elif code == REJ_SETUP_SKIP:
                    cap = "setup_skip"
                elif code == REJ_OPPOSITE_HELD:
                    cap = "opposite_held"
                elif code == REJ_SAME_BAR_REENTRY:
                    cap = "same_bar_reentry"
                elif code == REJ_HELD_PREV_CLOSE:
                    cap = "flat_prev_close"
                elif code == REJ_MAX_SAME_SYMBOL:
                    cap = "max_same_symbol"
                elif code == REJ_MAX_SAME_CATEGORY:
                    cap = "max_same_category"
                _refuse(P, St, t, si, j, code, cap,
                    owner - 1 if owner > 0 else -1 if owner < 0 or code == REJ_OPPOSITE_HELD else -2)
        for si in range(S):
            if P.MPT[si] < 1_000_000:
                count = 0
                for j in np.argsort(-W.al_score[si, 0, :], kind="mergesort"):
                    if mask[si, j]:
                        count += 1
                        if count > P.MPT[si]:
                            _refuse(P, St, t, si, j, REJ_CAPACITY, "max_per_turn")
    if St.TV_REASON.size:
        for si in range(S):
            for j in range(N):
                if reasons[si, j] in (REJ_CAPACITY, REJ_MAX_SAME_SYMBOL, REJ_MAX_SAME_CATEGORY) or W.al_skip[si, 0, j]:
                    _latest_reason_unsettled(St, t)
                    return 0
    # MaxPerTurn keeps the best-scored cells (the rest already used capacity); the fill
    # order (_fill_order_candidates): strategies in StrategyScore order, open-class before
    # close-class entries, SetupScore order with symbol order on ties (GLO-04), then
    # EntryScore (below)
    n = 0
    for c in range(2):
        for k_ord in range(S):
            si = W.sord[k_ord]
            if (P.ENTRY_TIME[si] == ET_THIS_CLOSE or P.ENTRY_TIME[si] == ET_NEXT_CLOSE) != (c == 1):
                continue
            kept = 0
            n_sched = 0
            for j in range(N):
                if mask[si, j]:
                    n_sched += 1
            if n_sched > 1:
                by_score = np.argsort(-W.al_score[si, 0, :], kind="mergesort")
            else:
                by_score = np.arange(N)
            for jj in range(N):
                j = by_score[jj]
                if not mask[si, j]:
                    continue
                if P.MPT[si] < 1_000_000:
                    kept += 1
                    if kept > P.MPT[si]:
                        if _latest_reason_unsettled(St, t):
                            return 0
                        continue
                if P.ANY_ESC and P.ESC_FLAG[si] and not np.isfinite(P.ESC_MAT[si][t, j]):
                    continue  # SEL-3: a dropped cell is no scheduled order
                W.sched[si, j] = True
                W.order[n, 0] = si
                W.order[n, 1] = j
                W.p_key[n] = -float(P.ESC_MAT[si][t, j]) if (P.ANY_ESC and P.ESC_FLAG[si]) else -0.0
                n += 1
    if P.ANY_ESC and n > 1:
        perm = np.argsort(W.p_key[:n], kind="mergesort")
        for k in range(n):
            W.tmp2[k, 0] = W.order[perm[k], 0]
            W.tmp2[k, 1] = W.order[perm[k], 1]
        for k in range(n):
            W.order[k, 0] = W.tmp2[k, 0]
            W.order[k, 1] = W.tmp2[k, 1]
    base = St.AI[AI_ORDER_COUNTER]  # one creation counter through every pass of the bar
    for k in range(n):
        W.sched_prio[W.order[k, 0], W.order[k, 1]] = t * 1_000_000 + base + k
    St.AI[AI_ORDER_COUNTER] += n
    return n


@njit(cache=True)
def _allocate_py_scored(P, St, W, t):
    """C.2 under the Python selectors: the allocator runs over the strategy rows in W.sord
    order (Extern ids remapped into that row space) and its mask is put back in place."""
    p = W.sord
    S = P.S
    inv = np.empty(S, np.int64)
    for k in range(S):
        inv[p[k]] = k
    ids = P.XDEP_IDS[p]
    for k in range(ids.shape[0]):
        for m in range(ids.shape[1]):
            if ids[k, m] >= 0:
                ids[k, m] = inv[ids[k, m]]
    sg = P.SG_MEM[:, p] if P.SG_MEM.shape[0] > 0 else P.SG_MEM.copy()
    catv = W.al_catv[p] if P.CAT_ON else W.al_catv.copy()
    details = np.zeros_like(W.al_detail)
    if P.SELECTOR == SEL_SEQUENTIAL:
        mask_p, reason_p, _ = allocate_entries_sequential(
            0, W.al_sig[p], W.al_score[p], W.al_skip[p], ids, P.XDEP_CNT[p], W.al_univ, W.al_act[p],
            W.al_pend[p], W.al_exit[p], W.al_wap[p], W.maxpos[p], W.al_pcnt[p], W.al_ms[p], sg,
            P.SG_MSS, P.BLOCK_REENTRY, P.REQ_FLAT_PREV, P.ALLOW_MULTI, P.SIDE[p], P.ALLOW_OPP,
            True, catv, W.al_catc[p], W.al_ecat[p], W.al_gcat, W.al_trk[p], details if P.REFUSED else None,
            St.I[I_TSIDE][p])
    elif P.SELECTOR == SEL_TURNS:
        mask_p, reason_p, _ = allocate_entries_turns(
            0, W.al_sig[p], W.al_score[p], W.al_skip[p], ids, P.XDEP_CNT[p], W.al_univ, W.al_act[p],
            W.al_pend[p], W.al_exit[p], W.al_wap[p], W.maxpos[p], W.al_pcnt[p], W.al_ms[p], sg,
            P.SG_MSS, P.BLOCK_REENTRY, P.REQ_FLAT_PREV, P.ALLOW_MULTI, P.SIDE[p], P.ALLOW_OPP,
            True, catv, W.al_catc[p], W.al_ecat[p], W.al_gcat, W.al_trk[p], details if P.REFUSED else None,
            St.I[I_TSIDE][p])
    else:
        mask_p, reason_p, _ = allocate_entries_global(
            0, W.al_sig[p], W.al_score[p], W.al_skip[p], ids, P.XDEP_CNT[p], W.al_univ, W.al_act[p],
            W.al_pend[p], W.al_exit[p], W.al_wap[p], W.maxpos[p], W.al_pcnt[p], W.al_ms[p], sg,
            P.SG_MSS, P.BLOCK_REENTRY, P.REQ_FLAT_PREV, P.ALLOW_MULTI, P.SIDE[p], P.ALLOW_OPP,
            True, catv, W.al_catc[p], W.al_ecat[p], W.al_gcat, W.al_trk[p], details if P.REFUSED else None,
            St.I[I_TSIDE][p])
    mask = np.zeros_like(mask_p)
    reasons = np.zeros_like(reason_p)
    for k in range(S):
        mask[p[k]] = mask_p[k]
        reasons[p[k]] = reason_p[k]
        if P.REFUSED:
            W.al_detail[p[k]] = details[k]
    return mask, reasons


@njit(cache=True)
def _owner_fees(P, St, t):
    for index in range(P.OF_IDS.size):
        si = P.OF_IDS[index]
        fee = P.OF_VALUES[index, t]
        flow = P.OC_VALUES[index, t]
        amount = fee + flow
        if amount == 0.0 and fee == 0.0:
            continue
        if P.TRK[si]:
            St.SF[SF_TRK_CARRY, si] += amount
            continue
        # the owner's equity carries both; a CashList amount is an external flow, not P&L
        St.OF[si] += amount
        St.A[A_CASH] += amount
        St.A[A_EXO] += amount
        if not P.SHARED:
            St.SF[SF_CASH, si] += amount
        if P.LEDGER or P.PNL:
            if fee != 0.0:
                _ledger(P, St, t, LEDGER_EXT_FEE, fee, fee, 0.0, si, -1)
            if flow != 0.0:
                _ledger(P, St, t, LEDGER_EXT_FLOW, flow, 0.0, 0.0, si, -1)
            if St.AI[AI_STATUS] != ST_OK:
                return


@njit(cache=True)
def _owner_cash_flow(P, si, t):
    """The strategy's owner CashList amount on row t (0 without one)."""
    for index in range(P.OF_IDS.size):
        if P.OF_IDS[index] == si:
            return P.OC_VALUES[index, t]
    return 0.0


@njit(cache=True)
def _cash_flows(P, St, t):
    """External cash flows at bar start: the deposit or withdrawal and the fee, each with its
    ledger event; separate accounts split the net evenly over the non-tracker strategies, the
    remainder on the last one so the parts sum back to the flow (MM-9)."""
    flow = P.CF_IN[t]
    fee = P.CF_FEE[t]
    cf = flow - fee
    if P.LEDGER or P.PNL:
        if flow != 0.0:
            _ledger(P, St, t, LEDGER_EXT_FLOW, flow, 0.0, 0.0, -1, -1)
        if fee != 0.0:
            _ledger(P, St, t, LEDGER_EXT_FEE, -fee, -fee, 0.0, -1, -1)
        if St.AI[AI_STATUS] != ST_OK:
            return
    if cf != 0.0:  # NaN is not zero: it poisons the cash as in the loop
        St.A[A_CASH] = St.A[A_CASH] + cf
        St.A[A_EXO] = St.A[A_EXO] + cf
        if not P.SHARED and P.S > 0 and P.CF_K > 0:
            per = cf / float(P.CF_K)
            rest = cf
            last = -1
            for si in range(P.S):
                if not P.TRK[si]:
                    last = si
            for si in range(P.S):
                if not P.TRK[si] and si != last:
                    St.SF[SF_CASH, si] = St.SF[SF_CASH, si] + per
                    rest = rest - per
            St.SF[SF_CASH, last] = St.SF[SF_CASH, last] + rest


@njit(cache=True)
def _split_adjust(P, St, t):
    """Stock splits at bar start: held shares and fill quantities times the ratio, fill
    prices, the order-price and raw entry references, cached scheduled exit levels,
    finite watermarks (with their previous-close copies) and the pyramid best fill
    divided by it, the target shares times it, resting orders' shares and finite prices
    (and qty-price reference) too, latent orders' shares, and with the RT lifecycle the
    carried mark. A ratio of 1 or 0 is no split (setup maps NaN to 1 and refuses
    negative ratios)."""
    F = St.F
    I = St.I
    for j in range(P.N):
        r = P.SPLIT_M[t, j]
        if r == 1.0 or r == 0.0:
            continue
        if P.CARRY_FROM[j] < P.D and np.isfinite(St.MK[j]):
            St.MK[j] = St.MK[j] / r
        if P.CARRY_FROM[j] < P.D and np.isfinite(St.PVC[j]):
            St.PVC[j] = St.PVC[j] / r
        for si in range(P.S):
            if I[I_ACTIVE, si, j] != 0:
                if P.TGT[si]:  # TargetState.adjust_split: the lots follow the canonical shares
                    if not (np.isfinite(r) and r > 0.0):
                        _fail(St, t, np.int64(ST_VALUE_ERROR), np.int64(0))
                        return
                    k = I[I_LOT_HEAD, si, j]
                    while k >= 0:
                        St.LOT[k, LT_Q] = St.LOT[k, LT_Q] * r
                        St.LOT[k, LT_FPX] = St.LOT[k, LT_FPX] / r
                        St.LOT[k, LT_XPX] = St.LOT[k, LT_XPX] / r
                        k = int(St.LOT[k, LT_NEXT])
                F[F_SHARES, si, j] = F[F_SHARES, si, j] * r
                F[F_FILL, si, j] = F[F_FILL, si, j] / r
                F[F_FILL_EXEC, si, j] = F[F_FILL_EXEC, si, j] / r
                if np.isfinite(F[F_E_QPX, si, j]):
                    F[F_E_QPX, si, j] = F[F_E_QPX, si, j] / r
                if np.isfinite(F[F_E_RAW, si, j]):
                    F[F_E_RAW, si, j] = F[F_E_RAW, si, j] / r
                if np.isfinite(F[F_SX_STOP_PX, si, j]):
                    F[F_SX_STOP_PX, si, j] = F[F_SX_STOP_PX, si, j] / r
                if np.isfinite(F[F_SX_LIMIT_PX, si, j]):
                    F[F_SX_LIMIT_PX, si, j] = F[F_SX_LIMIT_PX, si, j] / r
                F[F_TARGET_SH, si, j] = F[F_TARGET_SH, si, j] * r
                if np.isfinite(F[F_HI, si, j]):
                    F[F_HI, si, j] = F[F_HI, si, j] / r
                    F[F_HI_PREV, si, j] = F[F_HI_PREV, si, j] / r
                if np.isfinite(F[F_LO, si, j]):
                    F[F_LO, si, j] = F[F_LO, si, j] / r
                    F[F_LO_PREV, si, j] = F[F_LO_PREV, si, j] / r
                if np.isfinite(F[F_CHI, si, j]):
                    F[F_CHI, si, j] = F[F_CHI, si, j] / r
                    F[F_CHI_PREV, si, j] = F[F_CHI_PREV, si, j] / r
                if np.isfinite(F[F_CLO, si, j]):
                    F[F_CLO, si, j] = F[F_CLO, si, j] / r
                    F[F_CLO_PREV, si, j] = F[F_CLO_PREV, si, j] / r
                F[F_ENTRY_QTY, si, j] = F[F_ENTRY_QTY, si, j] * r
                if P.PYR and F[F_PYR_BEST, si, j] > 0.0:
                    F[F_PYR_BEST, si, j] = F[F_PYR_BEST, si, j] / r
            if I[I_PEND, si, j] != 0:
                F[F_P_SHARES, si, j] = F[F_P_SHARES, si, j] * r
                if P.SPILL and F[F_P_UNFILLED, si, j] != 0.0:
                    F[F_P_UNFILLED, si, j] = F[F_P_UNFILLED, si, j] * r
                if np.isfinite(F[F_P_STOP, si, j]):
                    F[F_P_STOP, si, j] = F[F_P_STOP, si, j] / r
                if np.isfinite(F[F_P_LIMIT, si, j]):
                    F[F_P_LIMIT, si, j] = F[F_P_LIMIT, si, j] / r
                if np.isfinite(F[F_P_EXTRA, si, j]):
                    F[F_P_EXTRA, si, j] = F[F_P_EXTRA, si, j] / r
                if np.isfinite(F[F_P_QREF, si, j]):
                    F[F_P_QREF, si, j] = F[F_P_QREF, si, j] / r
            if I[I_LAT, si, j] != 0:
                F[F_LAT_SH, si, j] = F[F_LAT_SH, si, j] * r
                if np.isfinite(F[F_LAT_QREF, si, j]):
                    F[F_LAT_QREF, si, j] = F[F_LAT_QREF, si, j] / r


@njit(cache=True)
def _dividend_charge(P, St, t):
    """Separate cash dividends at bar start, cell by cell: a held position receives (long)
    or pays (short) its shares times the amount; each owner's carry is recorded."""
    for si in range(P.S):
        if P.DIV_IGNORE.size and P.DIV_IGNORE[si]:
            continue
        trk = P.TRK[si]
        for j in range(P.N):
            if St.I[I_ACTIVE, si, j] == 0:
                continue
            dv = P.DIV_M[t, j]
            if dv == 0.0:  # (setup maps NaN to 0)
                continue
            x = ((St.F[F_SHARES, si, j] * dv) * _eside(P, St, si, j)) * _pv(P, j)
            St.SF[SF_TRK_CARRY, si] += x
            if St.DIV_REPORT.size:
                St.DIV_REPORT[t, si] += x
            if St.RINV.size:
                St.RINV[2, si] += x
            if P.TGT[si]:
                lot = St.I[I_LOT_HEAD, si, j]
                while lot >= 0:
                    St.LOT[lot, LT_DIV] += ((St.LOT[lot, LT_SIDE] * St.LOT[lot, LT_Q]) * dv) * _pv(P, j)
                    lot = int(St.LOT[lot, LT_NEXT])
            else:
                St.DVA[si, j] += x
            if trk:
                continue
            St.A[A_CASH] = St.A[A_CASH] + x
            if P.LEDGER or P.PNL:
                _ledger(P, St, t, LEDGER_DIV, x, x, 0.0, si, j)
                if St.AI[AI_STATUS] != ST_OK:
                    return
            St.A[A_EXO] = St.A[A_EXO] + x
            if not P.SHARED:
                St.SF[SF_CASH, si] = St.SF[SF_CASH, si] + x


@njit(cache=True)
def _authored_roll_cost(P, St, W, t, si, j):
    """Total dollars for the held position, using its preceding completed formula row."""
    bar = t - 1
    while bar >= 0 and (not _eligible_row(P, si, j, bar) or not P.VALID[bar, j]):
        bar -= 1
    if bar < 0:
        return NAN
    F = St.F
    shares = abs(F[F_SHARES, si, j])
    bars = _bars_held_asof(P, St, bar, si, j)
    fill_exec = F[F_FILL_EXEC, si, j]
    fill = fill_exec if P.FILL_PRE_FEE and np.isfinite(fill_exec) else F[F_FILL, si, j]
    pos = _count(St.I, I_ACTIVE, si, P.N)
    pend = _count(St.I, I_PEND, si, P.N)
    if not P.RC_AST[si]:
        o = W.ss_outer
        o[:] = 0.0
        o[V_CAND_SH] = NAN
        o[V_NETEXP] = St.A[A_NE_OPEN]
        o[V_LONGEXP] = St.A[A_LE_OPEN]
        o[V_SHORTEXP] = St.A[A_SE_OPEN]
        o[V_GROSSEXP] = St.A[A_GE_OPEN]
        o[V_POSCOUNT] = float(pos)
        o[V_PENDCOUNT] = float(pend)
        o[V_EQUITY] = _eq_base(P, St, si)
        o[V_CASH] = _strat_cash(P, St, si)
        o[V_BARS_HELD] = float(bars)
        o[V_FILL_PRICE] = fill
        o[V_POS_SHARES] = shares
        return run_expr(P, St, W, P.RC_CODE[si], P.RC_CONST[si], si, j, bar, t)
    if P.RC_SNAP[si]:
        _strat_snapshot(P, St, W, si, bar, t)
    else:
        W.snap[:] = 0.0
    own, account = _own_account(P, St, W, t, si, bar, P.RC_SNAP[si])
    upnl, upct, mae, mfe = _exit_scalars(P, St, t, si, j, bar, fill)
    return eval_flatexpr_scalar(
        P.RC_OPS[si], P.RC_VALS[si], P.RC_CH[si], P.RC_MIDS[si], bar, j, bars, fill, P.MATRIX_STACK,
        St.A[A_NE_OPEN], St.A[A_LE_OPEN], St.A[A_SE_OPEN], St.A[A_GE_OPEN],
        pos, pend, _eq_base(P, St, si), _strat_cash(P, St, si), St.A[A_CORE_PNL],
        0.0, W.snap[3], W.snap[4], F[F_LAST_PROFIT, si, j], F[F_LAST_BARS, si, j],
        float(St.I[I_EXIT_NUM, si, j]), F[F_ENTRY_QTY, si, j], mae, mfe,
        F[F_HI_PREV, si, j], F[F_LO_PREV, si, j], F[F_CHI_PREV, si, j], F[F_CLO_PREV, si, j],
        shares, bar, row_maps=P.ROW_MAPS, unrealized_pnl=upnl, unrealized_pct=upct,
        strategy_m2m=W.snap[0], strategy_mae=W.snap[1], strategy_mfe=W.snap[2],
        strategy_drawdown_dlr=W.snap[5], strategy_drawdown_bars=W.snap[6],
        own_equity=own, account_equity=account,
        fill_shares=shares, fill_value=abs(shares * fill * _pv(P, j)), position_side=float(P.SIDE[si]),
        strategy_bars_per_year=P.BPY[si], strategy_bars_per_quarter=P.BPQ[si],
        strategy_bars_per_month=P.BPM[si], strategy_bars_per_week=P.BPW[si],
        strategy_entries=float(St.SI[SI_PREV_ENTRIES, si]), strategy_exits=float(St.SI[SI_PREV_EXITS, si]),
        strategy_wins=float(St.SI[SI_PREV_WINS, si]), strategy_losses=float(St.SI[SI_PREV_LOSSES, si]),
        strategy_win_pct=St.SF[SF_PREV_WIN_PCT, si], strategy_loss_pct=St.SF[SF_PREV_LOSS_PCT, si],
        strategy_win_pct_alloc=St.SF[SF_PREV_WIN_PCT_ALLOC, si], strategy_loss_pct_alloc=St.SF[SF_PREV_LOSS_PCT_ALLOC, si],
    )


@njit(cache=True)
def _roll_charge(P, St, W, t):
    """Futures roll cost at bar start: each held position pays (long) or receives (short) the
    bar's per-contract gap times its contracts (a debit under the absolute basis); the
    account moves once per strategy by the strategy's sum, a tracker's goes to its carry.
    A strategy whose sum is not finite leaves no events or accruals either (ROLL-4): the
    sum comes first, the cells are walked again for them."""
    scale = 1.0 if P.ROLL_ABS else P.ROLL_SCALE
    for si in range(P.S):
        trk = P.TRK[si]
        authored = P.ROLL_FORMULA.size and P.ROLL_FORMULA[si]
        if not authored and not P.ROLL_M.size:
            continue
        acc = 0.0
        for j in range(P.N):
            if St.I[I_ACTIVE, si, j] == 0:
                continue
            if authored:
                W.cscore[j] = 0.0
                if not P.ROLL_EVENT[t, j]:
                    continue
                value = _authored_roll_cost(P, St, W, t, si, j)
                if not np.isfinite(value):
                    _fail(St, t, np.int64(ST_VALUE_ERROR), np.int64(si))
                    return
                x = -value
                W.cscore[j] = x
            else:
                rc = P.ROLL_M[t, j]
                if not np.isfinite(rc) or rc == 0.0:
                    continue
                b = ((rc * St.F[F_SHARES, si, j]) * _pv(P, j)) * scale
                x = -abs(b) if P.ROLL_ABS else -(b * _eside(P, St, si, j))
                if not np.isfinite(x):
                    continue
            acc += x
        if not np.isfinite(acc):
            if authored:
                _fail(St, t, np.int64(ST_VALUE_ERROR), np.int64(si))
                return
            continue
        for j in range(P.N):
            if St.I[I_ACTIVE, si, j] == 0:
                continue
            if authored:
                x = W.cscore[j]
                if x == 0.0:
                    continue
            else:
                rc = P.ROLL_M[t, j]
                if not np.isfinite(rc) or rc == 0.0:
                    continue
                b = ((rc * St.F[F_SHARES, si, j]) * _pv(P, j)) * scale
                x = -abs(b) if P.ROLL_ABS else -(b * _eside(P, St, si, j))
                if not np.isfinite(x):
                    continue
            if not trk and (P.LEDGER or P.PNL):
                _ledger(P, St, t, LEDGER_ROLL, x, x, 0.0, si, j)
                if St.AI[AI_STATUS] != ST_OK:
                    return
            if P.ATTR_ROLL:
                St.F[F_ROLL_ACC, si, j] = St.F[F_ROLL_ACC, si, j] + x
        if acc != 0.0:
            St.SF[SF_TRK_CARRY, si] += acc
            if not trk:
                St.A[A_CASH] = St.A[A_CASH] + acc
                St.A[A_EXO] = St.A[A_EXO] + acc
                if not P.SHARED:
                    St.SF[SF_CASH, si] = St.SF[SF_CASH, si] + acc


@njit(cache=True)
def _exit_drain(P, St, W, t):
    """Retry the unfilled portion of a capped exit at the raw close."""
    for si in range(P.S):
        for j in range(P.N):
            pending = St.F[F_XDRAIN, si, j]
            if pending <= 0.0:
                continue
            if St.I[I_ACTIVE, si, j] == 0:
                St.F[F_XDRAIN, si, j] = 0.0
                continue
            if not P.OK_CLOSE[t, j]:
                continue
            px = float(P.PHC[t, j])
            if np.isfinite(px) and px > 0.0:
                _close(P, St, W, t, si, j, px, np.int64(KIND_EXIT_DRAIN), np.bool_(False), pending, np.bool_(False), 1)
                if St.AI[AI_STATUS] != ST_OK:
                    return


@njit(cache=True)
def _rebalance(P, St, W, t):
    """Scheduled rebalance: each weighted strategy's live positions are trimmed at the raw
    close back to an equal share of its weight of the account equity (the effective capital
    under capital sizing); threshold mode only touches positions that drifted beyond the
    band. Trim only."""
    eq = _account_equity(P, St, W, W.vclose)
    if not np.isfinite(eq) or eq <= 0.0:
        eq = St.A[A_CASH]
    if P.CAP:
        eq = _eff_cap(P, eq)
    if not (np.isfinite(eq) and eq > 0.0):
        return
    for si in range(P.S):
        w = P.REBAL_W[si]
        if not np.isfinite(w) or P.TGT[si]:
            continue
        na = _count(St.I, I_ACTIVE, si, P.N)
        if na == 0:
            continue
        tw = w / float(na)
        tn = tw * eq
        for j in range(P.N):
            if St.I[I_ACTIVE, si, j] == 0:
                continue
            px = float(P.PXC1[t, j])
            if not (np.isfinite(px) and px > 0.0):
                continue
            sh = St.F[F_SHARES, si, j]
            if sh <= 0.0:
                continue
            if P.REBAL_THR_MODE and abs(((sh * px) * _pv(P, j)) / eq - tw) <= P.REBAL_THR:
                continue
            tsh = tn / (px * _pv(P, j))
            if tsh < sh - 1e-9:
                pct = pymax(0.0, pymin(1.0, (sh - tsh) / sh))
                if pct > 0.0:
                    _close(P, St, W, t, si, j, px, np.int64(KIND_REBAL_TRIM), np.bool_(True), pct, np.bool_(False), 1)
                    if St.AI[AI_STATUS] != ST_OK:
                        return


@njit(cache=True)
def _pysum(vals, n):
    """CPython 3.12 sum() of floats (Neumaier-compensated), the loop's transition cash delta."""
    if n == 0:
        return 0.0
    s = 0.0 + vals[0]
    c = 0.0
    for k in range(1, n):
        x = vals[k]
        t = s + x
        if abs(s) >= abs(x):
            c += (s - t) + x
        else:
            c += (x - t) + s
        s = t
    if c != 0.0 and np.isfinite(c):
        s = s + c
    return s


@njit(cache=True)
def _lct_add(St, k, x):
    """_record_interest_transition: ledger_component_totals[c] = get(c, 0.0) + amount."""
    if St.AI[AI_LCT_RANK + k] < 0:
        r = 0
        for i in range(4):
            if St.AI[AI_LCT_RANK + i] >= 0:
                r += 1
        St.AI[AI_LCT_RANK + k] = r
        St.A[A_LCT + k] = 0.0 + x
    else:
        St.A[A_LCT + k] = St.A[A_LCT + k] + x


@njit(cache=True)
def _funding_charge(P, St, W, t):
    """Perpetual funding at the close: each held position pays (long) or receives (short) its
    close notional times the bar's rate; one account move per strategy and one ledger event
    per position (FUND-9), a tracker's to its carry. A strategy whose sum is not finite
    moves nothing and leaves no events or accruals (FUND-8): the sum comes first, the
    cells are walked again for them."""
    for si in range(P.S):
        trk = P.TRK[si]
        acc = 0.0
        for j in range(P.N):
            if St.I[I_ACTIVE, si, j] == 0:
                continue
            rate = P.FUND_M[t, j]
            if not np.isfinite(rate) or rate == 0.0:
                continue
            notional = (float(W.vclose[j]) * abs(St.F[F_SHARES, si, j])) * _pv(P, j)
            if not np.isfinite(notional) or notional == 0.0:
                continue
            acc += ((-_eside(P, St, si, j)) * notional) * rate
        if not np.isfinite(acc):
            continue
        for j in range(P.N):
            if St.I[I_ACTIVE, si, j] == 0:
                continue
            rate = P.FUND_M[t, j]
            if not np.isfinite(rate) or rate == 0.0:
                continue
            notional = (float(W.vclose[j]) * abs(St.F[F_SHARES, si, j])) * _pv(P, j)
            if not np.isfinite(notional) or notional == 0.0:
                continue
            x = ((-_eside(P, St, si, j)) * notional) * rate
            if P.ATTR_FUND:
                St.F[F_FUND_ACC, si, j] = St.F[F_FUND_ACC, si, j] + x
            if not trk and (P.LEDGER or P.PNL):
                _ledger(P, St, t, LEDGER_FUNDING, x, x, 0.0, si, j)
                if St.AI[AI_STATUS] != ST_OK:
                    return
        if acc != 0.0:
            St.SF[SF_TRK_CARRY, si] += acc
            if not trk:
                St.A[A_CASH] = St.A[A_CASH] + acc
                St.A[A_EXO] = St.A[A_EXO] + acc
                if not P.SHARED:
                    St.SF[SF_CASH, si] = St.SF[SF_CASH, si] + acc


@njit(cache=True)
def _balance_push(W, n, comp, v):
    if v != 0.0:  # reconcile drops an exactly zero component
        W.icomp[n] = comp
        W.ivals[n] = v
        return n + 1
    return n


@njit(cache=True)
def _balance_account(P, St, W, t, only, cash_value):
    """One account's balances_v1 transition: short notional and proceeds of its live shorts
    (trackers excluded), then cash credit or margin debit on the cash left after the
    proceeds, short borrow and the proceeds credit; the cash moves by their Python sum."""
    sn = 0.0
    sp = 0.0
    for si in range(P.S):
        if (only >= 0 and si != only) or P.TRK[si] or (P.SIDE[si] >= 0 and not P.TGT[si]):
            continue
        for j in range(P.N):
            if St.I[I_ACTIVE, si, j] == 0 or _eside(P, St, si, j) >= 0:
                continue
            if St.FCM.size and St.FCM[0, si, j] != 0.0:
                continue
            sh = abs(St.F[F_SHARES, si, j])
            entry = St.F[F_FILL_EXEC, si, j]
            if not np.isfinite(entry) or entry <= 0.0:
                _fail(St, t, np.int64(ST_VALUE_ERROR), np.int64(0))
                return
            sn += (entry * sh) * _pv(P, j)
            sp += (entry * sh) * _pv(P, j)
    if not (np.isfinite(cash_value) and np.isfinite(sn) and np.isfinite(sp)):
        _fail(St, t, np.int64(ST_VALUE_ERROR), np.int64(0))
        return
    if P.FCASH:
        # the native view already leaves out held short proceeds (no second subtraction)
        avail = _futures_cash(P, St, W, only, -1, False, cash_value)
    else:
        avail = cash_value - sp
    free = avail if avail > 0.0 else 0.0
    borrowed = -avail if -avail > 0.0 else 0.0
    n = 0
    # Prepared prior-close rates are frozen at the first account bar of each date.
    if free > 0.0 and P.BAL_CASH[t] > 0.0:
        n = _balance_push(W, n, LEDGER_CASH_CREDIT, (1.0 * free) * (P.BAL_CASH[t] * P.BAL_YEARS[t]))
    if borrowed > 0.0 and P.BAL_MARGIN[t] > 0.0:
        n = _balance_push(W, n, LEDGER_MARGIN_DEBIT, (-1.0 * borrowed) * (P.BAL_MARGIN[t] * P.BAL_YEARS[t]))
    if sn > 0.0 and P.BAL_BORROW > 0.0:
        n = _balance_push(W, n, LEDGER_SHORT_BORROW, (-1.0 * sn) * (P.BAL_BORROW * P.BAL_YEARS[t]))
    if sp > 0.0 and P.BAL_PROCEEDS > 0.0:
        n = _balance_push(W, n, LEDGER_SHORT_PROCEEDS, (1.0 * sp) * (P.BAL_PROCEEDS * P.BAL_YEARS[t]))
    if St.IH.size:  # S.Interest: the cash credit and margin debit posted this bar
        posted = 0.0
        for k in range(n):
            if W.icomp[k] == LEDGER_CASH_CREDIT or W.icomp[k] == LEDGER_MARGIN_DEBIT:
                posted += W.ivals[k]
        St.IH[t] += posted
    for k in range(n):
        _lct_add(St, W.icomp[k] - LEDGER_CASH_CREDIT, W.ivals[k])
    if P.LEDGER or P.PNL:
        for k in range(n):
            _ledger(P, St, t, W.icomp[k], W.ivals[k], W.ivals[k], 0.0, only, -1)
            if St.AI[AI_STATUS] != ST_OK:
                return
    delta = _pysum(W.ivals, n)
    if delta != 0.0:
        St.A[A_CASH] = St.A[A_CASH] + delta
        if only >= 0:
            St.SF[SF_CASH, only] = St.SF[SF_CASH, only] + delta
        St.A[A_EXO] = St.A[A_EXO] + delta


@njit(cache=True)
def _balance_interest(P, St, W, t):
    """balances_v1: the whole account under shared cash, else each strategy's bucket."""
    if P.SHARED:
        _balance_account(P, St, W, t, np.int64(-1), St.A[A_CASH])
        return
    for si in range(P.S):
        if P.TRK[si]:
            continue
        _balance_account(P, St, W, t, np.int64(si), St.SF[SF_CASH, si])
        if St.AI[AI_STATUS] != ST_OK:
            return


@njit(cache=True)
def _financing_interest(P, St, W, t):
    """Financing interest: each held position pays its close notional times the annual
    rate over the periods (margin on longs, borrow on shorts); trackers to their carry. A
    strategy whose sum is not finite moves nothing and leaves no totals or events (FUND-8):
    the sum comes first, the cells are walked again for them."""
    for si in range(P.S):
        trk = P.TRK[si]
        acc = 0.0
        for j in range(P.N):
            if St.I[I_ACTIVE, si, j] == 0:
                continue
            side = _eside(P, St, si, j)
            # FUND-7: a negative close finances its magnitude (the loop used to raise)
            notional = abs((float(W.vclose[j]) * abs(St.F[F_SHARES, si, j])) * _pv(P, j))
            if not np.isfinite(notional) or notional == 0.0:
                continue
            rate = P.FIN_LONG if side > 0 else P.FIN_SHORT
            if rate > 0.0:
                acc += 0.0 + (-1.0 * notional) * (rate / P.FIN_PPY)
        if not np.isfinite(acc):
            continue
        if not trk:
            for j in range(P.N):
                if St.I[I_ACTIVE, si, j] == 0:
                    continue
                side = _eside(P, St, si, j)
                notional = abs((float(W.vclose[j]) * abs(St.F[F_SHARES, si, j])) * _pv(P, j))
                if not np.isfinite(notional) or notional == 0.0:
                    continue
                rate = P.FIN_LONG if side > 0 else P.FIN_SHORT
                if rate > 0.0:
                    x = (-1.0 * notional) * (rate / P.FIN_PPY)
                    comp = LEDGER_MARGIN_DEBIT if side > 0 else LEDGER_SHORT_BORROW
                    _lct_add(St, comp - LEDGER_CASH_CREDIT, x)
                    if P.LEDGER or P.PNL:
                        _ledger(P, St, t, comp, x, x, 0.0, si, j)
                        if St.AI[AI_STATUS] != ST_OK:
                            return
        if acc != 0.0:
            St.SF[SF_TRK_CARRY, si] += acc
            if not trk:
                St.A[A_CASH] = St.A[A_CASH] + acc
                St.A[A_EXO] = St.A[A_EXO] + acc
                if not P.SHARED:
                    St.SF[SF_CASH, si] = St.SF[SF_CASH, si] + acc


@njit(cache=True)
def _pyramid_context(P, St, W):
    """The close valuation the adds read: long and short values at plain marks (never the
    OrderPrice values), the equity reference (the account equity, max(1, cash) when not
    finite or zero, then the effective capital) and, with capital sizing on separate
    accounts, each strategy's reference and long value."""
    S = P.S
    N = P.N
    k = 0
    for i in range(S):
        if P.TRK[i]:  # E.4: the real rows only, compacted, grouped as without trackers
            continue
        sd = float(P.SIDE[i])
        for j in range(N):
            m = (sd * St.F[F_SHARES, i, j]) * float(W.vclose[j])
            if m != m:
                m = 0.0
            v = m * _pv(P, j)
            W.longs[k] = v if v > 0.0 else 0.0
            W.shorts[k] = v if v < 0.0 else 0.0
            k += 1
    lv = npsum(W.longs, k)
    sv = npsum(W.shorts, k)
    eq = _account_equity(P, St, W, W.vclose)
    if not np.isfinite(eq) or eq == 0.0:
        eq = pymax(1.0, St.A[A_CASH])
    if P.CAP:
        eq = _eff_cap(P, eq)
    if P.CAP and not P.SHARED:
        for i in range(S):
            for j in range(N):
                v = ((float(P.SIDE[i]) * St.F[F_SHARES, i, j]) * float(W.vclose[j])) * _pv(P, j)
                W.row[j] = 0.0 if (v != v or P.TRK[i]) else v
            W.pyr_eq[i] = St.SF[SF_CASH, i] + npsum(W.row, N)
            for j in range(N):
                W.row[j] = W.row[j] if W.row[j] > 0.0 else 0.0
            W.pyr_lv[i] = npsum(W.row, N)
        _eff_cap_strat(P, W, W.pyr_eq, W.pyr_eq)
    return lv, sv, eq


@njit(cache=True)
def _sg_base(P, St, si, eq):
    """_stats_group_cap_base (CASH-8): a percent StatsGroup/Combined cap divides by the
    entering strategy's allocation (RealTest S.Alloc): the account ``eq`` with combined
    equity, else the strategy's own sizing base (zero counts as 1)."""
    if P.COMBINED and P.ALLOC_BASIS[si] == 0:
        return eq
    b = St.SF[SF_EQ_BASE, si]
    return b if b != 0.0 else 1.0


@njit(cache=True)
def _sg_add_blocked(P, St, t, si, side, added, eq):
    """_stats_group_cap_add_reason for one add: a position and a new position more, and
    the value caps (the ratios divide by the strategy's base, which the loop cannot do at
    zero)."""
    eq = _sg_base(P, St, si, eq)
    for g in range(P.G):
        if not P.CAP_MEM[g, si]:
            continue
        if eq == 0.0:
            _fail(St, t, np.int64(ST_VALUE_ERROR), np.int64(0))
            return True
        pos = St.CB[CB_POS, g] + 1.0
        new = St.CB[CB_NEW, g] + 1.0
        a = abs(added)
        lv = St.CB[CB_LV, g]
        sv = St.CB[CB_SV, g]
        if side > 0:
            lv = lv + a
        else:
            sv = sv - a
        gross = lv - sv
        net = lv + sv
        cv = P.CAP_VAL[g]
        if ((np.isfinite(cv[0]) and pos > cv[0]) or (np.isfinite(cv[1]) and new > cv[1])
                or (np.isfinite(cv[3]) and cap_breached_above(lv, cv[3]))
                or (np.isfinite(cv[4]) and cap_breached_above(-sv, cv[4]))
                or (np.isfinite(cv[2]) and cap_breached_above(gross, cv[2]))
                or (np.isfinite(cv[5]) and cap_breached_above(lv / eq, cv[5]))
                or (np.isfinite(cv[6]) and cap_breached_above(-sv / eq, cv[6]))
                or (side < 0 and np.isfinite(cv[7]) and cap_breached_below(net / eq, cv[7]))  # one-sided net band
                or (side > 0 and np.isfinite(cv[8]) and cap_breached_above(net / eq, cv[8]))
                or (np.isfinite(cv[9]) and cap_breached_above(gross / eq, cv[9]))):
            return True
    return False


@njit(cache=True)
def _pyramid_adds(P, St, W, t):
    """The adds size against holdings valued at this close, already executable marks: the bar's
    open-minus-decision-close offset (W.a3[0]) does not apply to them (R2)."""
    a3 = W.a3[0]
    W.a3[0] = 0.0
    _pyramid_adds_at_close(P, St, W, t)
    W.a3[0] = a3


@njit(cache=True)
def _pyramid_adds_at_close(P, St, W, t):
    """Pyramid adds after the main fills: a held position adds at this bar's close when its
    setup fires again, up to the strategy's levels, sized with the strategy's own counts
    against the close valuation, under the account, dollar, exposure-group and StatsGroup
    caps and the cash floor; the cost basis blends and the best fill ratchets."""
    I = St.I
    F = St.F
    lv, sv, eq = _pyramid_context(P, St, W)
    # the working orders, spill remainders and the ThisClose orders queued for this close
    # hold their reservation from creation, at the order price
    rl, rs = _reserved_orders(P, St)
    rl, rs = _queued_close_reserved(P, St, W, t, rl, rs, 2)
    afee = np.zeros(P.S)  # this close's add commissions: a later add's sizing budget subtracts them
    for si in range(P.S):
        if not P.PYR_ON[si]:
            continue
        trk = P.TRK[si]
        if _blocked(P, St, si):
            continue
        side = P.SIDE[si]
        pc = _count(I, I_ACTIVE, si, P.N)
        pdc = _count(I, I_PEND, si, P.N)
        for j in range(P.N):
            if I[I_ACTIVE, si, j] == 0 or I[I_ENTRY_BAR, si, j] == t or I[I_PYR_LVL, si, j] >= P.PYR_MAX[si]:
                continue
            # PYR-6: no add while the exit is queued or after one fired on the position this bar
            if (I[I_P_EXIT, si, j] != 0 or (P.XVP > 0.0 and F[F_XDRAIN, si, j] > 0.0)
                    or I[I_EXIT_NUM, si, j] != W.pyr_xn[si, j]):
                continue
            if not (_signal(P, W, si, t, j) and P.UNIV[t, j]):
                continue
            if P.ER and _er_blocked(P, St, t, j, side, np.bool_(True)):
                if St.AI[AI_STATUS] != ST_OK:
                    return
                continue
            if St.AI[AI_STATUS] != ST_OK:
                return
            if not trk and not _volume_ok(P, t, si, j):  # PYR-5: the entry volume gate
                continue
            px = float(P.PXC[t, j])
            if not (np.isfinite(px) and px > 0.0):
                continue
            # a slip formula's FillPrice is the close the add fills at; QtyPrice: OrderPrice keeps the order price
            add_opx = NAN if P.ORDER_PRICE[si] else px
            ex = _exec_price(P, St, t, si, j, px, side, np.bool_(True), np.int64(KIND_MARKET), 0, px, 0.0, 1, add_opx)
            if St.AI[AI_STATUS] != ST_OK:
                return
            if not (np.isfinite(ex) and ex > 0.0):
                continue
            if P.SHARED or not P.CAP:
                W.lvrun[0] = lv + npsum(afee, P.S)
                W.lvrun[1] = eq
            else:
                W.lvrun[0] = W.pyr_lv[si] + afee[si]
                W.lvrun[1] = W.pyr_eq[si]
            sh = _size_entry(P, St, W, t, si, j, px, ex, pc, pdc, np.bool_(False))
            if St.AI[AI_STATUS] != ST_OK:
                return
            if P.MVP > 0.0 and not trk and np.isfinite(sh) and sh > 0.0:
                vol = P.VOL[t, j]
                if not (np.isfinite(vol) and vol > 0.0):
                    vol = 0.0  # SPILL-10: zero or NaN volume is a zero budget
                sh = pymin(sh, (vol * P.MVP) if not P.SPILL else pymax(0.0, vol * P.MVP - W.vcons[j]))
            if not (np.isfinite(sh) and sh > 0.0):
                W.lvrun[0] = NAN
                W.lvrun[1] = NAN
                continue
            if P.ER or P.RT_SLIP or P.SLIP_MODEL == SM_SQRT:
                e1 = _exec_price(P, St, t, si, j, px, side, np.bool_(True), np.int64(KIND_MARKET), 0, px, sh, 1, add_opx)
                if St.AI[AI_STATUS] != ST_OK:
                    return
                if np.isfinite(e1) and not (abs(e1 - ex) <= 1e-12):
                    ex = e1
                    if ex <= 0.0:
                        W.lvrun[0] = NAN
                        W.lvrun[1] = NAN
                        continue
                    sh = _size_entry(P, St, W, t, si, j, px, ex, pc, pdc, np.bool_(False))
                    if St.AI[AI_STATUS] != ST_OK:
                        return
                    if P.MVP > 0.0 and not trk and np.isfinite(sh) and sh > 0.0:
                        vol = P.VOL[t, j]
                        if not (np.isfinite(vol) and vol > 0.0):
                            vol = 0.0  # SPILL-10
                        sh = pymin(sh, (vol * P.MVP) if not P.SPILL else pymax(0.0, vol * P.MVP - W.vcons[j]))
                    if not (np.isfinite(sh) and sh > 0.0):
                        W.lvrun[0] = NAN
                        W.lvrun[1] = NAN
                        continue
            if (not trk and side > 0 and (P.LEV or P.CAP) and P.FEE_COMMISSION
                    and (P.COMM_AST[si] or P.FIXED[si] != 0.0 or P.ENTRY_RATE[si] != 0.0)):
                # the add's principal and commission fit the budget its sizing used
                budget = _cap_budget(P, St, W, si) if P.CAP else _lev_budget(P, St, W, np.bool_(False))
                context = (P, St, t, si, j, ex, _sl_kind(np.int64(KIND_MARKET)), np.bool_(False), np.bool_(False))
                fee = _entry_fee_quote(sh, context, False)
                if fee != 0.0 and budget - sh * ex * _pv(P, j) < fee:
                    sh, _ = _entry_cash_clip(sh, budget, ex, _pv(P, j), _qty_step(P, si, t, j), P.QMIN, context)
                    if not (sh > 0.0):
                        W.lvrun[0] = NAN
                        W.lvrun[1] = NAN
                        continue
            W.lvrun[0] = NAN
            W.lvrun[1] = NAN
            val = ((float(side) * sh) * ex) * _pv(P, j)
            if not trk:
                if _expo_blocked(P, lv + rl + (val if val > 0.0 else 0.0), sv + rs + (val if val < 0.0 else 0.0), eq, val):
                    continue
                if np.isfinite(P.SYMCAP):  # PYR-4: the symbol cap on the post-add value
                    m = 0
                    for k in range(P.S):
                        if not P.TRK[k]:
                            W.symbuf[m] = _eside(P, St, k, j) * St.F[F_SHARES, k, j]
                            m += 1
                    q = npsum(W.symbuf, m)
                    if abs(((q + float(side) * sh) * ex) * _pv(P, j)) > pymax(0.0, eq) * P.SYMCAP + 1e-12:
                        continue
                grp = False
                for g in range(P.EG_N):
                    if P.EG_MEM[g, si] and _eg_breach(P, St.EG[EG_L, g], St.EG[EG_S, g], g, val):
                        grp = True
                        break
                if grp:
                    continue
            if P.CAP_ON:
                if _sg_add_blocked(P, St, t, si, side, val, eq):
                    if St.AI[AI_STATUS] != ST_OK:
                        return
                    if P.REFUSED:
                        reason = _tgt_sg_add_reason(P, St, W, si, side, val, eq, 1.0, 1.0)
                        _refuse(P, St, t, si, j, REJ_CAPACITY, RT_GROUP_CAP_FIELDS[reason - 1], W.ref_owner[0])
                    continue
            cost = abs(sh * ex) * _pv(P, j)
            comm = 0.0
            if P.FEE_COMMISSION:
                comm = _fill_commission(P, St, t, si, j, sh, ex, np.bool_(False), 0, t)
                if St.AI[AI_STATUS] != ST_OK:
                    return
                cost += comm
            if (not trk and cost > 0.0 and not P.LEV and (not P.CAP or P.MIN_FREE_CASH > 0.0)
                    and (not P.ALLOW_NEG_CASH or P.MIN_FREE_CASH > 0.0)
                    and _strat_cash(P, St, si) - cost < P.MIN_FREE_CASH):
                continue
            old = F[F_SHARES, si, j]
            new = old + sh
            if new <= 0.0:
                continue
            if P.ACCOUNT_CHECK and not trk and not np.isfinite(new):
                _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_NAN_SHARES))
                return
            old_fp = F[F_FILL, si, j]
            old_ex = F[F_FILL_EXEC, si, j]
            old_raw = F[F_E_RAW, si, j]
            basis = px if P.FILL_PRE_FEE else ex
            if St.FCM.size:
                unit = _futures_margin(P, St, W, t, si, j, False)
                St.FCM[0, si, j] = _blend_futures_margin(old, St.FCM[0, si, j], sh, unit)
            F[F_SHARES, si, j] = new
            if np.isfinite(old_fp):
                F[F_FILL, si, j] = ((old * old_fp) + (sh * basis)) / new
            if np.isfinite(old_ex):
                F[F_FILL_EXEC, si, j] = ((old * old_ex) + (sh * ex)) / new
            if np.isfinite(old_raw):
                F[F_E_RAW, si, j] = ((old * old_raw) + (sh * px)) / new
            F[F_ENTRY_QTY, si, j] = new
            F[F_E_COMM, si, j] = F[F_E_COMM, si, j] + comm
            if P.FEE_COMMISSION:
                St.SF[SF_CUM_COMM, si] += comm
            if not trk:
                cash_d = -(((float(side) * sh) * ex) * _pv(P, j))
                St.A[A_CASH] = St.A[A_CASH] + cash_d
                if P.LEDGER or P.PNL:
                    _ledger(P, St, t, LEDGER_PRINCIPAL, cash_d, 0.0, 0.0, si, j)
                if not P.SHARED:
                    St.SF[SF_CASH, si] = St.SF[SF_CASH, si] + cash_d
                if P.FEE_COMMISSION and comm != 0.0:
                    St.A[A_CASH] = St.A[A_CASH] - comm
                    afee[si] += comm
                    if P.LEDGER or P.PNL:
                        _ledger(P, St, t, LEDGER_FEE, -comm, -comm, 0.0, si, j)
                    if not P.SHARED:
                        St.SF[SF_CASH, si] = St.SF[SF_CASH, si] - comm
            if I[I_PYR_LVL, si, j] == 0:
                prev = old_fp if np.isfinite(old_fp) else basis
            else:
                prev = F[F_PYR_BEST, si, j]
            F[F_PYR_BEST, si, j] = pymax(prev, basis) if side > 0 else pymin(prev, basis)
            I[I_PYR_LVL, si, j] += 1
            if not trk:
                if val > 0.0:
                    lv = lv + val
                    if P.CAP and not P.SHARED:
                        W.pyr_lv[si] = W.pyr_lv[si] + val
                    St.A[A_LONG_OPEN] = St.A[A_LONG_OPEN] + val  # PYR-1: the open book
                else:
                    sv = sv + val
                    St.A[A_SHORT_OPEN] = St.A[A_SHORT_OPEN] + val
                if P.SPILL and P.MVP > 0.0:
                    W.vcons[j] += abs(sh)  # SPILL-11
                for g in range(P.EG_N):
                    if P.EG_MEM[g, si]:
                        if val > 0.0:
                            St.EG[EG_L, g] += val
                        else:
                            St.EG[EG_S, g] += val
            if P.CAP_ON:
                signed = abs(val) if side >= 0 else -abs(val)
                for g in range(P.G):
                    if not P.CAP_MEM[g, si]:
                        continue
                    St.CB[CB_POS, g] += 1.0
                    St.CB[CB_NEW, g] += 1.0
                    if signed > 0.0:
                        St.CB[CB_LV, g] += signed
                    else:
                        St.CB[CB_SV, g] += signed


@njit(cache=True)
def _pyramid_trail(P, St, W, t):
    """The pyramid trailing stop: a pyramided position closes at the raw close once the
    close has fallen back further than the percentage from its best fill."""
    thr = P.PYR_TRAIL / 100.0
    for si in range(P.S):
        if not P.PYR_ON[si]:
            continue
        side = float(P.SIDE[si])
        for j in range(P.N):
            if St.I[I_ACTIVE, si, j] == 0 or St.I[I_PYR_LVL, si, j] <= 0:
                continue
            ref = St.F[F_PYR_BEST, si, j]
            if not (np.isfinite(ref) and ref > 0.0):
                continue
            cl = float(P.PXC1[t, j])
            if not (np.isfinite(cl) and cl > 0.0):
                continue
            if ((cl / ref) - 1.0) * side < -thr:
                _close(P, St, W, t, si, j, cl, np.int64(KIND_PYR_TRAIL), np.bool_(True), 1.0, np.bool_(False), 1)
                if St.AI[AI_STATUS] != ST_OK:
                    return


@njit(cache=True)
def _lat_blocked(P, St, si, j):
    """pending_entry_latency_blocked: a resting order is dormant on its creation bar and
    until it has aged the latency."""
    if P.SPILL and St.F[F_P_UNFILLED, si, j] != 0.0:  # a spill remainder is never dormant
        return False
    if St.I[I_PEND_WAS, si, j] == 0:
        return True
    return St.I[I_PEND_AGE, si, j] < P.LAT


@njit(cache=True)
def _lat_defer(P, St, t, si, j, sh, qref):
    """A market entry goes to the latent queue instead of filling; a slot that already
    holds a latent order skips the new entry (True: not filled either way). ``qref``: the
    order's QtyPrice reference."""
    if St.I[I_LAT, si, j] != 0:
        return True
    St.F[F_E_FRAC_ALLOC, si, j] = _qf_nc_bases(P, St, t, si, j, _strat_cash(P, St, si))[0]
    St.I[I_LAT, si, j] = 1
    St.I[I_LAT_AGE, si, j] = 1
    St.F[F_LAT_SH, si, j] = sh
    St.I[I_LAT_SIG, si, j] = t
    St.F[F_LAT_QREF, si, j] = qref
    return True


@njit(cache=True)
def _latent_order_price(P, St, si, j):
    """F1 (_latent_order_price): a latent market order's own price, frozen at its signal bar (the
    order anchor there, NaN when it has none), not re-read at its later fill bar."""
    return _anchor(P, St, St.I[I_LAT_SIG, si, j], si, j, NAN)


@njit(cache=True)
def _clear_latent(St, si, j):
    St.I[I_LAT, si, j] = 0
    St.I[I_LAT_AGE, si, j] = 0
    St.F[F_LAT_SH, si, j] = 0.0
    St.I[I_LAT_SIG, si, j] = -1
    St.F[F_LAT_QREF, si, j] = NAN


@njit(cache=True)
def _fill_latent(P, St, W, t):
    """_fill_latent_pending_orders: latent orders that have waited the latency fill,
    row-major, at this bar's open before the allocation, under the full commit
    constraints (every mode). Any order that cannot fill is dropped. True when any
    order was ready (the open context is redone)."""
    I = St.I
    ready = False
    for si in range(P.S):
        side = P.SIDE[si]
        for j in range(P.N):
            if I[I_LAT, si, j] == 0 or I[I_LAT_AGE, si, j] < P.LAT + 1:
                continue
            ready = True
            sh = St.F[F_LAT_SH, si, j]
            if I[I_ACTIVE, si, j] != 0 or sh <= 0.0:
                _clear_latent(St, si, j)
                continue
            if not P.UNIV[t, j]:
                _fill_refuse(P, St, t, si, j, "not_in_universe")
                _clear_latent(St, si, j)
                continue
            raw = float(P.PXO[t, j])
            if not (np.isfinite(raw) and raw > 0.0):
                _fill_refuse(P, St, t, si, j, "nonfinite_open")
                _clear_latent(St, si, j)
                continue
            if P.ER and _er_blocked(P, St, t, j, side, np.bool_(True)):
                if St.AI[AI_STATUS] != ST_OK:
                    return ready
                _er_refuse(P, St, t, si, j)
                _clear_latent(St, si, j)
                continue
            if St.AI[AI_STATUS] != ST_OK:
                return ready
            ex = _exec_price(P, St, t, si, j, raw, side, np.bool_(True), np.int64(KIND_MARKET), 0, raw, _entry_fill_qty(P, W, t, si, j, sh), 0,
                             _latent_order_price(P, St, si, j))
            if St.AI[AI_STATUS] != ST_OK:
                return ready
            if not (np.isfinite(ex) and ex > 0.0):
                _fill_refuse(P, St, t, si, j, "nonfinite_exec_px")
                _clear_latent(St, si, j)
                continue
            sig = I[I_LAT_SIG, si, j]
            sh = _reclip_frozen(P, St, W, si, j, sh, ex, sig)  # budget only, on its signal bar's grid
            if sh <= 0.0:  # the binding limit: buying power under leverage or capital sizing, else the cash
                _fill_refuse(P, St, t, si, j, "leverage_buying_power_exhausted" if P.CAP or P.LEV else "cash_exhausted")
                _clear_latent(St, si, j)
                continue
            _commit_entry(P, St, W, t, si, j, sh, raw, ex, np.int64(KIND_MARKET), St.F[F_LAT_QREF, si, j],
                          np.bool_(True), sig)  # the signal bar's order price and grid
            if St.AI[AI_STATUS] != ST_OK:
                return ready
            _clear_latent(St, si, j)
    return ready


@njit(cache=True)
def _age_latent(P, St):
    """The resting latent orders age at the end of the bar."""
    I = St.I
    for si in range(P.S):
        for j in range(P.N):
            if I[I_LAT, si, j] != 0:
                I[I_LAT_AGE, si, j] += 1


@njit(cache=True)
def _entry_slip_route(P, St, t, si, j, raw, kind, cls):
    if not P.RT_SLIP:
        return -1
    if kind == KIND_MARKET:
        return 1 if cls == CLS_CLOSE else 0
    if St.I[I_PEND, si, j]:
        trigger = St.F[F_P_STOP, si, j] if kind == KIND_STOP else St.F[F_P_LIMIT, si, j]
    else:
        stop, limit, _ = _entry_rows(P, si, t, j)
        trigger = _olevel(P, St, t, si, j, stop if kind == KIND_STOP else limit, P.SIDE[si], kind == KIND_STOP)
    return route_slippage_slot(P.SIDE[si], 2 if kind == KIND_STOP else 1,
                               0 if cls == CLS_OPEN else 2 if cls == CLS_CLOSE else 1, raw, trigger)


@njit(cache=True)
def _fill_scheduled_py(P, St, W, t, si, j, raw, kind, cls):
    """_fill_one_entry with no allocator shares: sized at the order anchor (QtyPrice:
    FillPrice at the fill price) and committed under the full constraints; no reduced flag."""
    W.qnf[si, j] = False  # only this fill's own sizing labels its zero-share refusal
    side = P.SIDE[si]
    exec_raw = raw
    if (P.RTC_FLAGS.size and P.RTC_FLAGS[si] and kind == KIND_MARKET
            and P.ENTRY_TIME[si] == ET_NEXT_OPEN):
        exec_raw = P.RTC_PRICES[t, j]
        if not np.isfinite(exec_raw) or exec_raw <= 0.0:
            return
    ex = _exec_price(P, St, t, si, j, exec_raw, side, np.bool_(True), kind, 0, exec_raw, 0.0, _entry_slip_route(P, St, t, si, j, raw, kind, cls))
    anc = ex if P.QP_FILL[si] else _anchor(P, St, t, si, j, raw)
    sh = _size_entry(P, St, W, t, si, j, anc, ex, W.cnt[0, si], W.cnt[1, si],
                     np.bool_(True))
    if St.AI[AI_STATUS] != ST_OK:
        return
    qe, qc = _qf_nc_bases(P, St, t, si, j, _strat_cash(P, St, si))  # NC-4
    sh = _qty_final_eq(P, St, W, t, si, j, sh, W.cnt[0, si], W.cnt[1, si], ex, t, qc, qe)
    if St.AI[AI_STATUS] != ST_OK:
        return
    if (P.ER or P.RT_SLIP or P.SLIP_MODEL == SM_SQRT) and sh > 0.0:
        # event realism prices the entry again with its size and re-sizes once
        ex1 = _exec_price(P, St, t, si, j, exec_raw, side, np.bool_(True), kind, 0, exec_raw, _entry_fill_qty(P, W, t, si, j, sh), _entry_slip_route(P, St, t, si, j, raw, kind, cls))
        if St.AI[AI_STATUS] != ST_OK:
            return
        if not (abs(ex1 - ex) <= 1e-12):
            ex = ex1
            sh = _size_entry(P, St, W, t, si, j, anc, ex, W.cnt[0, si], W.cnt[1, si], np.bool_(True))
            sh = _qty_final_eq(P, St, W, t, si, j, sh, W.cnt[0, si], W.cnt[1, si], ex, t, qc, qe)
            if St.AI[AI_STATUS] != ST_OK:
                return
    if sh != sh:  # the loop would commit NaN shares; leave such runs to it
        _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_NAN_SHARES))
        return
    if sh <= 0.0:
        _zero_size_refuse(P, St, W, t, si, j, "qty_zero_after_sizing")
        return
    if P.LAT > 0 and kind == KIND_MARKET and _lat_defer(P, St, t, si, j, sh, anc):
        return
    ok = _commit_entry(P, St, W, t, si, j, sh, exec_raw, ex, kind, anc, np.bool_(True))
    if P.SPILL and St.F[F_P_UNFILLED, si, j] != 0.0:  # SPILL-8
        _spill_keep_prices(P, St, t, si, j)
    _spill_stamp(P, St, t, si, j, anc, ok)


@njit(cache=True)
def _guard_cap_warnings(P, St, t, guard, bad, raw, handler):
    """_rt_allocator_setup_skip_cap_ratios_for_bar's warnings: an invalid cap cell warns
    once per distinct cap row, in the order the loop resolves the rows: strategy order,
    then each strategy's distinct rows ascending (its setup row, or a clocked strategy's
    per-symbol source rows)."""
    seen = np.empty(P.S * P.N, np.int64)  # the invalid rows already warned
    n_seen = 0
    for si in range(P.S):
        if not guard[si]:
            continue
        # the candidate rows: ascending, each visited once (a symbol-invariant row
        # gives one row, a clocked strategy up to N)
        last = -1
        while True:
            r = -1
            for j in range(P.N if P.HAS_ENTRY_SRC[si] else 1):
                rj = entry_formula_bar(P, si, t, t, j)
                if rj > last and (r < 0 or rj < r):
                    r = rj
            if r < 0:
                break
            last = r
            if not bad[r]:
                continue
            known = False
            for k in range(n_seen):
                if seen[k] == r:
                    known = True
                    break
            if not known:
                seen[n_seen] = r
                n_seen += 1
                _warn(St, np.int64(handler), -1, P.GUARD_WJ, r, raw[r])


@njit(cache=True)
def _bounded_headroom(P, St, W, t, si, j, side, sh, px, eq, check_min_net_inv=True):
    result = INF
    value = (sh * px) * _pv(P, j)
    commission = 0.0
    if P.BND_CASH:
        fbar = entry_formula_bar(P, si, t, t, j)
        commission = _fill_commission(P, St, t, si, j, sh, px, np.bool_(False), 0, fbar)
    unit = _futures_margin(P, St, W, t, si, j)
    category_index = 0
    if P.BND_CAT:
        category_index = np.searchsorted(P.BND_KEYS, _cat(P, si, t, j))
    for g in range(P.G):
        if not P.CAP_MEM[g, si]:
            continue
        new_value = St.BN[g] if P.BND_NEW else 0.0
        symbol_value = St.BY[g, j] if P.BND_SYM else 0.0
        category_value = St.BC[g, category_index] if P.BND_CAT else 0.0
        cash = St.BF[g] if P.BND_CASH else INF
        headroom, field = bounded_group_cap_headroom(
            side, eq, St.CB[CB_LV, g], St.CB[CB_SV, g], new_value,
            P.BND_VAL[g], value, cash, symbol_value, category_value, commission,
            check_min_net_inv, sh * unit if unit != 0.0 else NAN)
        if P.REFUSED and headroom < result:
            W.ref_cap[0] = RT_BOUNDED_GROUP_CAP_FIELDS[field]
            W.ref_owner[0] = g
        result = pymin(result, headroom)
    return result


@njit(cache=True)
def _bounded_reserve(P, St, W, t, si, j, side, sh, px, value):
    commission = 0.0
    if P.BND_CASH:
        fbar = entry_formula_bar(P, si, t, t, j)
        commission = _fill_commission(P, St, t, si, j, sh, px, np.bool_(False), 0, fbar)
    unit = _futures_margin(P, St, W, t, si, j)
    category_index = 0
    if P.BND_CAT:
        category_index = np.searchsorted(P.BND_KEYS, _cat(P, si, t, j))
    cash = sh * unit - commission if unit != 0.0 else float(side) * value - commission
    for g in range(P.G):
        if not P.CAP_MEM[g, si]:
            continue
        if P.BND_NEW:
            St.BN[g] += value
        if P.BND_SYM:
            St.BY[g, j] += value
        if P.BND_CAT:
            St.BC[g, category_index] += value
        if P.BND_CASH:
            St.BF[g] -= cash
    return cash


@njit(cache=True)
def _sg_expo_blocked(P, St, W, t, si, j, side, sh, px, pos_val, eq):
    """The StatsGroup cap book's exposure and dollar caps for one candidate (percent caps
    over the strategy's base, CASH-8)."""
    eq = _sg_base(P, St, si, eq)
    b = False
    if P.REFUSED:
        W.ref_cap[0] = "capacity"
        W.ref_owner[0] = -1
    for g in range(P.G):
        if not P.CAP_MEM[g, si]:
            continue
        gl = St.CB[CB_LV, g]
        gs = St.CB[CB_SV, g]
        if side > 0:
            first = gl + pos_val
            net_a = gl + gs + pos_val
            gross_a = gl - gs + pos_val
            first_idx = 3
            expo_idx = 5
        else:
            first = abs(gs) + pos_val
            net_a = gl + gs - pos_val
            gross_a = gl - gs + pos_val
            first_idx = 4
            expo_idx = 6
        cv = P.CAP_VAL[g, first_idx]
        if np.isfinite(cv) and cap_breached_above(first, cv):
            b = True
            if P.REFUSED:
                W.ref_cap[0] = "max_long_invested" if side > 0 else "max_invested"
                W.ref_owner[0] = g
        if not b:
            cv = P.CAP_VAL[g, 2]
            if np.isfinite(cv) and cap_breached_above(gross_a, cv):
                b = True
                if P.REFUSED:
                    W.ref_cap[0] = "max_invested"
                    W.ref_owner[0] = g
        if not b:
            cv = P.CAP_VAL[g, expo_idx]
            if np.isfinite(cv) and cap_breached_above(first / eq, cv):
                b = True
                if P.REFUSED:
                    W.ref_cap[0] = "max_long_exposure" if side > 0 else "max_short_exposure"
                    W.ref_owner[0] = g
        if not b and side < 0:  # one-sided net band
            cv = P.CAP_VAL[g, 7]
            if np.isfinite(cv) and cap_breached_below(net_a / eq, cv):
                b = True
                if P.REFUSED:
                    W.ref_cap[0] = "min_net_exposure"
                    W.ref_owner[0] = g
        if not b and side > 0:
            cv = P.CAP_VAL[g, 8]
            if np.isfinite(cv) and cap_breached_above(net_a / eq, cv):
                b = True
                if P.REFUSED:
                    W.ref_cap[0] = "max_net_exposure"
                    W.ref_owner[0] = g
        if not b:
            cv = P.CAP_VAL[g, 9]
            if np.isfinite(cv) and cap_breached_above(gross_a / eq, cv):
                b = True
                if P.REFUSED:
                    W.ref_cap[0] = "max_gross_exposure"
                    W.ref_owner[0] = g
        if b:
            break
    if not b and P.BND_CASH:
        unit = _futures_margin(P, St, W, t, si, j)
        if unit != 0.0:
            fbar = entry_formula_bar(P, si, t, t, j)
            commission = _fill_commission(P, St, t, si, j, sh, px, np.bool_(False), 0, fbar)
            for g in range(P.G):
                if P.CAP_MEM[g, si] and np.isfinite(P.BND_VAL[g, 4]) and sh * unit + commission > St.BF[g] - P.BND_VAL[g, 4]:
                    b = True
                    if P.REFUSED:
                        W.ref_cap[0] = "min_free_cash"
                        W.ref_owner[0] = g
    if not b and P.BND:
        b = pos_val > _bounded_headroom(P, St, W, t, si, j, side, sh, px, eq, np.bool_(True))
    return b


@njit(cache=True)
def _reduce_shares(P, St, W, t, si, j, side, px, full_sh, eq, lv, sv, cap_long, cap_short, min_net, max_net,
                   cap_gross):
    """allocator._compute_reduce_shares: the most shares that fit every continuous cap (the
    smallest dollar headroom over the contract notional), floored to the Reduce step; 0.0
    below QtyMin. Headrooms are clipped at zero (Python's max(0.0, nan) is 0.0 too). The net
    band is one-sided; a short's MinNetExp is rechecked by the caller."""
    fv = (full_sh * px) * _pv(P, j)
    lim = INF
    n_lim = 0
    if not P.TRK[si]:
        if np.isfinite(P.SYMCAP):
            lim = pymin(lim, pymax(0.0, pymax(0.0, eq) * P.SYMCAP
                                   - ((float(side) * W.symq[j]) * px) * _pv(P, j)))
            n_lim += 1
        if side > 0:
            if cap_long * eq < INF:
                lim = pymin(lim, pymax(0.0, cap_long * eq - lv))
                n_lim += 1
            if max_net * eq < INF:
                lim = pymin(lim, pymax(0.0, max_net * eq - lv - sv))
                n_lim += 1
            if cap_gross * eq < INF:
                lim = pymin(lim, pymax(0.0, cap_gross * eq - lv + sv))
                n_lim += 1
            if P.MAX_LINV < INF:
                lim = pymin(lim, pymax(0.0, P.MAX_LINV - lv))
                n_lim += 1
            if P.MAX_INV < INF:
                lim = pymin(lim, pymax(0.0, P.MAX_INV - lv + sv))
                n_lim += 1
        else:
            if abs(cap_short) * eq < INF:
                lim = pymin(lim, pymax(0.0, abs(cap_short) * eq - abs(sv)))
                n_lim += 1
            if cap_gross * eq < INF:
                lim = pymin(lim, pymax(0.0, cap_gross * eq - lv + sv))
                n_lim += 1
            if P.MAX_SINV < INF:
                lim = pymin(lim, pymax(0.0, P.MAX_SINV - abs(sv)))
                n_lim += 1
            if P.MAX_INV < INF:
                lim = pymin(lim, pymax(0.0, P.MAX_INV - lv + sv))
                n_lim += 1
    if P.EG_N > 0 and not P.TRK[si]:  # exposure groups (tracker rows are not members)
        for g in range(P.EG_N):
            if not P.EG_MEM[g, si]:
                continue
            gl = W.egl[g]
            gs = W.egs[g]
            if side > 0:
                if P.EG_CAP[g, 0] < INF:
                    lim = pymin(lim, pymax(0.0, P.EG_CAP[g, 0] - gl))
                    n_lim += 1
                if P.EG_CAP[g, 2] < INF:
                    lim = pymin(lim, pymax(0.0, P.EG_CAP[g, 2] - gl - gs))
                    n_lim += 1
                if P.EG_CAP[g, 3] < INF:
                    lim = pymin(lim, pymax(0.0, P.EG_CAP[g, 3] - gl + gs))
                    n_lim += 1
            else:
                if P.EG_CAP[g, 1] < INF:
                    lim = pymin(lim, pymax(0.0, P.EG_CAP[g, 1] - abs(gs)))
                    n_lim += 1
                if P.EG_CAP[g, 2] < INF:
                    lim = pymin(lim, pymax(0.0, P.EG_CAP[g, 2] + gl + gs))
                    n_lim += 1
                if P.EG_CAP[g, 3] < INF:
                    lim = pymin(lim, pymax(0.0, P.EG_CAP[g, 3] - gl + gs))
                    n_lim += 1
    sg_eq = _sg_base(P, St, si, eq)  # CASH-8: percent caps over the strategy's base
    for g in range(P.G):  # StatsGroup caps: finite headrooms only
        if not P.CAP_MEM[g, si]:
            continue
        gl = St.CB[CB_LV, g]
        gs = St.CB[CB_SV, g]
        for k in range(5):
            if side > 0:
                if k == 0:
                    h = P.CAP_VAL[g, 2] - gl + gs
                elif k == 1:
                    h = P.CAP_VAL[g, 3] - gl
                elif k == 2:
                    h = P.CAP_VAL[g, 8] * sg_eq - gl - gs
                elif k == 3:
                    h = P.CAP_VAL[g, 9] * sg_eq - gl + gs
                else:
                    h = P.CAP_VAL[g, 5] * sg_eq - gl
            else:
                if k == 0:
                    h = P.CAP_VAL[g, 2] - gl + gs
                elif k == 1:
                    h = P.CAP_VAL[g, 4] - abs(gs)
                elif k == 2:
                    continue  # MinNetExp never reduces shorts; recheck after other caps.
                elif k == 3:
                    h = P.CAP_VAL[g, 9] * sg_eq - gl + gs
                else:
                    h = P.CAP_VAL[g, 6] * sg_eq - abs(gs)
            if np.isfinite(h):
                lim = pymin(lim, pymax(0.0, h))
                n_lim += 1
    if P.BND:
        headroom = _bounded_headroom(P, St, W, t, si, j, side, full_sh, px, sg_eq, np.bool_(False))
        if np.isfinite(headroom):
            lim = pymin(lim, headroom)
            n_lim += 1
    if n_lim == 0:
        return full_sh
    cpx = px * _pv(P, j)
    max_sh = lim / cpx if cpx > 0.0 else 0.0
    step = P.RED_STEP[si]
    if step > 0.0:
        max_sh = round_to_step(max_sh, step)
    if max_sh < P.QMIN:
        return 0.0
    if P.BND_CASH:
        unit = _futures_margin(P, St, W, t, si, j)
        if unit != 0.0:
            fbar = entry_formula_bar(P, si, t, t, j)
            commission = _fill_commission(P, St, t, si, j, full_sh, px, np.bool_(False), 0, fbar)
            floor_blocked = False
            for g in range(P.G):
                if P.CAP_MEM[g, si] and np.isfinite(P.BND_VAL[g, 4]) and full_sh * unit + commission > St.BF[g] - P.BND_VAL[g, 4]:
                    floor_blocked = True
            if floor_blocked and max_sh > full_sh + 1e-12:
                raise ValueError("MinFreeCash Reduce requires native quantity enlargement; unsupported")
            reduced = pymin(max_sh, full_sh)
            commission = _fill_commission(P, St, t, si, j, reduced, px, np.bool_(False), 0, fbar)
            for g in range(P.G):
                if floor_blocked and P.CAP_MEM[g, si] and np.isfinite(P.BND_VAL[g, 4]) and reduced * unit + commission > St.BF[g] - P.BND_VAL[g, 4]:
                    raise ValueError("MinFreeCash Reduce still breaches futures collateral floor; unsupported")
    return pymin(max_sh, full_sh)


@njit(cache=True)
def _beta_exposure(P, St, W, row, px, eq, pend):
    """beta_policy.beta_exposure of the account book as the loop builds it: per symbol the weight
    is (signed quantity [+ pending-only working quantity]) * price * point value / eq, each
    quantity NumPy's axis-0 sum over every strategy row (a tracker row adds x * 0.0): from 0.0,
    sequential, pairwise when N == 1. The betas are BETA_V[row] (NaN when row < 0). Returns
    (net, gross, unknown weight): pairwise sums over the finite weights with and without a
    finite beta; the unknown weight is NaN when a held symbol (non-zero quantity) has no finite
    weight (BETA-3), as with eq == 0 (NumPy divides; a numba float division raises)."""
    F = St.F
    I = St.I
    S = P.S
    N = P.N
    B = W.bw
    pv = P.PV
    m = 0
    u = 0
    unk_nan = False
    for j in range(N):
        if N == 1:
            for si in range(S):
                B[3, si] = (float(P.SIDE[si]) * F[F_SHARES, si, j]) * (0.0 if P.TRK[si] else 1.0)
            q = npsum(B[3], S)
        else:
            q = 0.0
            for si in range(S):
                q += (float(P.SIDE[si]) * F[F_SHARES, si, j]) * (0.0 if P.TRK[si] else 1.0)
        if pend:
            if N == 1:
                for si in range(S):
                    live = I[I_PEND, si, j] != 0 and I[I_ACTIVE, si, j] == 0 and not P.TRK[si]
                    B[3, si] = F[F_P_SHARES, si, j] if live else 0.0  # stored signed
                p = npsum(B[3], S)
            else:
                p = 0.0
                for si in range(S):
                    live = I[I_PEND, si, j] != 0 and I[I_ACTIVE, si, j] == 0 and not P.TRK[si]
                    p += F[F_P_SHARES, si, j] if live else 0.0
            qty = q + p
        else:
            qty = q
        if eq == 0.0:
            if qty != 0.0:
                unk_nan = True
            continue
        w = ((qty * px[j]) * _pv(P, j)) / eq
        if not np.isfinite(w):
            if qty != 0.0:
                unk_nan = True
            continue
        b = P.BETA_V[row, j] if row >= 0 else NAN
        if np.isfinite(b):
            c = w * b
            B[1, m] = c
            B[2, m] = abs(c)
            m += 1
        else:
            B[0, u] = abs(w)
            u += 1
    return npsum(B[1], m), npsum(B[2], m), NAN if unk_nan else npsum(B[0], u)


@njit(cache=True)
def _beta_dist(v, lo, hi):
    """beta_policy.distance_from_interval (a NaN bound is None)."""
    if lo == lo and v < lo:
        return lo - v
    if hi == hi and v > hi:
        return v - hi
    return 0.0


@njit(cache=True)
def _beta_max(scale, before, delta, bound):
    """beta_capacity_scale's apply_maximum (a NaN bound is None)."""
    if bound != bound or delta <= 0.0:
        return scale
    if before > bound + 1e-12:
        return 0.0
    return pymin(scale, pymax(0.0, (bound - before) / delta))


@njit(cache=True)
def _beta_min(scale, before, delta, bound):
    """beta_capacity_scale's apply_minimum (a NaN bound is None)."""
    if bound != bound or delta >= 0.0:
        return scale
    if before < bound - 1e-12:
        return 0.0
    return pymin(scale, pymax(0.0, (before - bound) / -delta))


@njit(cache=True)
def _beta_scale(cn, cg, nd, gd, unk, B):
    """beta_policy.beta_capacity_scale; B = (min_net, max_net, max_gross), NaN for None."""
    mn = B[0]
    mx = B[1]
    mg = B[2]
    na = cn + nd
    ga = cg + gd
    full = True
    if mg == mg and ga > mg + 1e-12:
        full = cg > mg + 1e-12 and ga <= cg + 1e-12
    if full and mx == mx and na > mx + 1e-12:
        full = cn > mx + 1e-12 and na <= cn + 1e-12
    if full and mn == mn and na < mn - 1e-12:
        full = cn < mn - 1e-12 and na >= cn - 1e-12
    unk_on = not unk <= 1e-12  # BETA-3: NaN is unknown exposure present
    if full and unk_on:
        full = ga <= cg + 1e-12 and _beta_dist(na, mn, mx) <= _beta_dist(cn, mn, mx) + 1e-12
    if full:
        return 1.0
    scale = _beta_max(1.0, cg, gd, mg)
    scale = _beta_max(scale, cn, nd, mx)
    scale = _beta_min(scale, cn, nd, mn)
    if unk_on:
        scale = _beta_max(scale, cg, gd, cg)
        d = _beta_dist(cn, mn, mx)
        scale = _beta_max(scale, cn, nd, mx + d)  # a NaN bound stays None
        scale = _beta_min(scale, cn, nd, mn - d)
    return 0.0 if scale <= 1e-10 else pymin(1.0, scale)


@njit(cache=True)
def _cand_order(P, St, W, t, si, j, lv):
    """The candidate's order as the allocation below sizes it: (shares, signed value at the
    order price), or (NaN, 0) when it makes no order."""
    px = float(P.PXO[t, j])
    if not np.isfinite(px) or px <= 0.0:
        return NAN, 0.0
    pclip = px
    if P.ENTRY_TIME[si] == ET_THIS_CLOSE or P.ENTRY_TIME[si] == ET_NEXT_CLOSE:
        pc_ = float(P.PXC[t, j])
        if np.isfinite(pc_) and pc_ > 0.0:
            pclip = pc_
    anc = _anchor(P, St, t, si, j, pclip)
    W.cpx[si, j] = anc  # the candidate's OrderSum price (V_SCHED_ANCHOR)
    if P.LEV:
        W.lvrun[0] = lv
    sh = _size_entry(P, St, W, t, si, j, anc, pclip, -1, -1, np.bool_(True))
    W.lvrun[0] = NAN
    if not (sh > 0.0):
        return NAN, 0.0
    cpx = anc
    if not np.isfinite(cpx) or cpx <= 0.0:
        cpx = px
    return sh, float(P.SIDE[si]) * ((sh * cpx) * _pv(P, j))


@njit(cache=True)
def _first_cand(P, St, W, si, t, reentry, real_due):
    """The first symbol (ascending) that is an allocation candidate of ``si``, else -1."""
    if _sig_sparse(P, si):
        for b in range(P.SIG.shape[2]):
            byte = P.SIG[si, t, b]
            if byte == 0:
                continue
            for bit in range(8):
                if (byte >> (7 - bit)) & 1 and _cand(P, St, W, si, t, b * 8 + bit, reentry, real_due):
                    return b * 8 + bit
        return -1
    for j in range(P.N):
        if _cand(P, St, W, si, t, j, reentry, real_due):
            return j
    return -1


@njit(cache=True, inline="always")
def _cand_push(P, St, W, si, t, j, reentry, real_due, n_c):
    """Append (t, j) to strategy ``si``'s candidate list when it is a candidate in the
    universe with a finite score; returns the new length."""
    if not _cand(P, St, W, si, t, j, reentry, real_due):
        return n_c
    univ = P.UNIV[t, j]
    if not univ and P.SHIFTED[si] and t >= 1 and P.UNIV[t - 1, j]:
        univ = True
    if not univ:
        return n_c
    sc = _score(P, W, si, t, j)
    if not np.isfinite(sc):
        return n_c
    W.cand[si, n_c] = j
    W.cscore[n_c] = -sc
    return n_c + 1


@njit(cache=True)
def _allocate(P, St, W, t, reentry):
    """_allocate_sched_mask('main' | 'reentry') on the RealTest Turns path.

    Fills W.sched / W.sched_sh / W.order[:n]; returns (n_scheduled, ran) where
    ``ran`` is False for the early return that leaves sched_shares None.
    """
    I = St.I
    F = St.F
    N = P.N
    S = P.S
    pv = P.PV
    real_qty_round = False
    if P.ANY_QTY_ROUND:
        for si in range(S):
            if P.QR_DECLARED[si] and not P.TRK[si]:
                real_qty_round = True
    for si in range(S):
        W.oo_own[si] = 0.0
        for j in range(N):
            W.sched[si, j] = False
            W.sched_sh[si, j] = 0.0
            W.sched_reduced[si, j] = False
            if P.SS_SETUPSUM:
                W.setup_mat[si, j] = False
    real_due = _real_reentry_due(P, St, reentry)
    any_cand = False
    for si in range(S):
        if _first_cand(P, St, W, si, t, reentry, real_due) >= 0:
            any_cand = True
            break
    _build_occ(P, St, W)  # nothing in this pass changes it; a resting order is occupied
    any_pend = False
    for si in range(S):
        for q in range(W.occ_n[si]):
            if I[I_PEND, si, W.occ[si, q]] != 0:
                any_pend = True
                break
        if any_pend:
            break
    if not any_cand and not any_pend:
        return 0, False
    eq = St.A[A_EQ_MTM]
    if P.WEIGHT:
        cap_long = P.CAP_LONG
        cap_short = P.CAP_SHORT
        min_net = P.MIN_NET
        max_net = P.MAX_NET
        cap_gross = P.CAP_GROSS
    else:
        ceq = eq if (np.isfinite(eq) and eq > 0.0) else 1.0
        cap_long = P.CAP_LONG / ceq
        cap_short = P.CAP_SHORT / ceq
        min_net = P.MIN_NET / ceq
        max_net = P.MAX_NET / ceq
        cap_gross = P.CAP_GROSS / ceq
    if St.AI[AI_EQ_ZERO] != 0:
        # Zero decision equity leaves no gross room, an unset (+inf) MaxGrossExp included: no real
        # entry, as below zero (inf x a negative equity). eq is the 1.0 guard (allocator loop alike).
        cap_gross = 0.0
    lv = St.A[A_LONG_OPEN]
    sv = St.A[A_SHORT_OPEN]
    # the money caps also hold the working orders and spill remainders (reservation contract)
    rl, rs = _reserved_orders(P, St)
    # benchmark-beta book before the pass: positions plus pending-only orders at the open, the
    # previous row's betas; the running values grow with every accepted real entry
    bnet = 0.0
    bgross = 0.0
    bunk = 0.0
    if P.BETA:
        bnet, bgross, bunk = _beta_exposure(P, St, W, t - 1, W.vexp, eq, np.bool_(True))
    for si in range(S):
        W.sched_cnt[si] = 0
        W.cursor[si] = 0
        slots = 0
        W.pcat[si, :] = False  # an unoccupied cell has no resting order
        W.po[si, :] = False
        for q in range(W.occ_n[si]):
            j = W.occ[si, q]
            ps = F[F_P_SHARES, si, j]
            # resting orders hold a slot and count in the category caps; a spill remainder's
            # position already holds its slot
            pcat = I[I_PEND, si, j] != 0 and np.isfinite(ps) and abs(ps) > 0.0
            W.pcat[si, j] = pcat
            po = pcat and I[I_ACTIVE, si, j] == 0
            W.po[si, j] = po
            if po:
                slots += 1
        W.slots[si] = slots
    # MaxSetups per phase, for strategies with a signal; resting orders already hold slots
    if not _max_setups(P, St, W, t, reentry, real_due):
        return 0, False
    _max_positions(P, St, W, t, reentry)
    ex_held = reentry and P.SGX == 1
    # running copies of the MaxSameCat and exposure-group books; MaxSameCat keeps every
    # accept in row 0 (what a tracker checks) and the real accepts in row 1 (what a real
    # candidate checks, E.4: the allocator's _cc_real)
    for c in range(W.cc.shape[1]):
        W.cc[0, c] = St.CC[c]
        W.cc[1, c] = St.CC[c]
    for g in range(P.EG_N):
        W.egl[g] = St.EG[EG_L, g]
        W.egs[g] = St.EG[EG_S, g]
    if P.MSC > 0 or P.EG_N > 0:
        # CAT-1: the real resting orders count in both books (category, and the notional
        # at the book's prices), row-major; a spill remainder adds its notional only (its
        # position holds the category)
        for si in range(S):
            if P.TRK[si]:
                continue
            for j in range(N):
                ps = F[F_P_SHARES, si, j]
                if I[I_PEND, si, j] == 0 or not np.isfinite(ps) or not abs(ps) > 0.0:
                    continue
                if P.MSC > 0 and I[I_ACTIVE, si, j] == 0:
                    W.cc[0, P.CAT_IDS[j]] += 1
                    W.cc[1, P.CAT_IDS[j]] += 1
                if P.EG_N > 0:
                    v = (abs(ps) * _pending_cap_anchor(P, St, si, j, float(W.vexp[j]))) * _pv(P, j)
                    if not np.isfinite(v):
                        continue
                    for g in range(P.EG_N):
                        if not P.EG_MEM[g, si]:
                            continue
                        if P.SIDE[si] > 0:
                            W.egl[g] += v
                        else:
                            W.egs[g] -= v
    if P.ANY_SSF:
        # the loop's snapshot pass runs here too: its values are discarded, its warnings kept
        for si in range(S):
            if P.SSF_FLAG[si]:
                _ss_flat_snapshot(P, St, W, t, si, reentry, np.bool_(False))
                if St.AI[AI_STATUS] != ST_OK:
                    return 0, True
    # the stripped SetupSkip guards' caps for the bar (an invalid cell warns, every call)
    if P.ANY_GUARD_L:
        _guard_cap_warnings(P, St, t, P.GUARD_L, P.GBAD_L, P.GRAW_L, H_GUARD_CAP_LONG)
    if P.ANY_GUARD_S:
        _guard_cap_warnings(P, St, t, P.GUARD_S, P.GBAD_S, P.GRAW_S, H_GUARD_CAP_SHORT)
    # FTC-1: a re-entry pass counts the main pass's deferred ThisClose cells as held
    dx = reentry and P.DEFER
    if dx:
        # D14: and they hold their money-cap reservation at their order price, as working orders do
        rl, rs = _queued_close_reserved(P, St, W, t, rl, rs, 3)
    lat = P.LAT > 0  # a latent market order holds its slot
    for j in range(N):
        W.taken[j] = False
    # StatsGroup occupancy per symbol, member rows outer so the symbol loop runs contiguous
    for g in range(P.GS):
        for j in range(N):
            W.sgc[g, j] = 0
        for si in range(S):
            if not P.SG_MEM[g, si]:
                continue
            for q in range(W.occ_n[si]):
                j = W.occ[si, q]
                act = I[I_ACTIVE, si, j] != 0
                held = (dx and W.dc_union[si, j]) or (lat and I[I_LAT, si, j] != 0)
                c = 0
                if (act and not W.rel[si, j]) or held:
                    c += 1
                if W.po[si, j] and not act and not held:
                    c += 1
                if ex_held and I[I_EXITED, si, j] != 0:
                    c += 1
                W.sgc[g, j] += c
    # Symbol cap: signed quantity per symbol from live positions (minus released
    # slots) plus working orders, each summed as NumPy's axis-0 sum does.
    sym_on = np.isfinite(P.SYMCAP)
    if sym_on:
        for j in range(N):
            if N == 1:
                # a pairwise sum: real rows only, packed in order (E.4)
                m = 0
                for si in range(S):
                    if not P.TRK[si]:
                        W.symbuf[m] = (_eside(P, St, si, j) * F[F_SHARES, si, j]
                                       if (I[I_ACTIVE, si, j] != 0 and not W.rel[si, j]) else 0.0)
                        m += 1
                qa = npsum(W.symbuf, m)
                m = 0
                for si in range(S):
                    if not P.TRK[si]:
                        W.symbuf[m] = F[F_P_SHARES, si, j] if I[I_PEND, si, j] != 0 else 0.0
                        m += 1
                qp = npsum(W.symbuf, m)
            else:
                # row by row: a tracker row adds an exact zero
                qa = (_eside(P, St, 0, j) * F[F_SHARES, 0, j]
                      if (I[I_ACTIVE, 0, j] != 0 and not W.rel[0, j] and not P.TRK[0]) else 0.0)
                qp = F[F_P_SHARES, 0, j] if (I[I_PEND, 0, j] != 0 and not P.TRK[0]) else 0.0
                for si in range(1, S):
                    qa += (_eside(P, St, si, j) * F[F_SHARES, si, j]
                           if (I[I_ACTIVE, si, j] != 0 and not W.rel[si, j] and not P.TRK[si]) else 0.0)
                    qp += F[F_P_SHARES, si, j] if (I[I_PEND, si, j] != 0 and not P.TRK[si]) else 0.0
            W.symq[j] = qa + qp
    # Candidate lists: universe, finite score, then a stable descending score sort.
    max_rounds = 0
    for si in range(S):
        n_c = 0
        if _sig_sparse(P, si):
            for b in range(P.SIG.shape[2]):
                byte = P.SIG[si, t, b]
                if byte == 0:
                    continue
                for bit in range(8):
                    if (byte >> (7 - bit)) & 1:
                        n_c = _cand_push(P, St, W, si, t, b * 8 + bit, reentry, real_due, n_c)
        else:
            for j in range(N):
                n_c = _cand_push(P, St, W, si, t, j, reentry, real_due, n_c)
        if n_c > 1:
            order = np.argsort(W.cscore[:n_c], kind="mergesort")
            for k in range(n_c):
                W.tmp[k] = W.cand[si, order[k]]
            for k in range(n_c):
                W.cand[si, k] = W.tmp[k]
        W.cand_len[si] = n_c
        if n_c > max_rounds:
            max_rounds = n_c
    n_sched = 0
    new_total = 0
    # Turns: round-robin, one strategy turn takes up to MaxPerTurn entries from its cursor.
    # Default: one pass, each strategy scans its whole list once.
    rounds = max_rounds if P.TURNS else min(max_rounds, 1)
    # Native places ordinary orders before ThisClose: exhaust their Turns first, while
    # retaining every running reservation counter for the close cohort.
    # A strategy's held count reads only occupancy this pass never changes: count it once.
    base_of = np.full(S, -1, np.int64)
    for rnd in range(rounds * (2 if P.DEFER else 1)):
        for k_ord in range(S):
            si = W.sord[k_ord]  # StrategyScore order (identity without scores)
            if P.DEFER and (P.ENTRY_TIME[si] == ET_THIS_CLOSE) != (rnd >= rounds):
                continue
            if W.cand_len[si] == 0:
                continue
            if P.TURNS and (P.MPT[si] <= 0 or W.cursor[si] >= W.cand_len[si]):
                continue
            side = P.SIDE[si]
            ent = 0
            mpt = P.MPT[si]
            base = base_of[si]
            if base < 0:
                base = 0
                for q in range(W.occ_n[si]):
                    j = W.occ[si, q]
                    if (I[I_ACTIVE, si, j] != 0 and not W.rel[si, j]) or ((dx and W.dc_union[si, j]) or (lat and I[I_LAT, si, j] != 0)):
                        base += 1
                    if W.po[si, j]:
                        base += 1
                    if ex_held and I[I_EXITED, si, j] != 0:
                        base += 1
                base_of[si] = base
            start = W.cursor[si] if P.TURNS else 0
            for k in range(start, W.cand_len[si]):
                j = W.cand[si, k]
                if P.TURNS:
                    if ent >= (mpt if mpt > 0 else 0):
                        break
                    W.cursor[si] = k + 1
                if P.SS_SETUPSUM:  # the loop's materialized setup mask (SetupSkip's SetupSum)
                    W.setup_mat[si, j] = True
                # G1 runtime SetupSkip, live exposure, then the stripped NetExp guards. The
                # candidate's order is sized first: OrderSum (Combined or not) and NetExp count
                # it; the order_only NetExp is the strategy's orders accepted so far in this
                # pass plus the candidate's, not its positions (native o10_* cases)
                frozen = W.tc_reserved[0, si, j] if W.tc_on[0] != 0 else 0.0
                # A queued ThisClose order already passed SetupSkip and the re-entry block.
                if frozen == 0.0:
                    csh = NAN
                    cval = 0.0
                    if P.SS_CAND[si]:
                        csh, cval = _cand_order(P, St, W, t, si, j, lv + rl)
                        if St.AI[AI_STATUS] != ST_OK:
                            return 0, True
                    eqs = St.A[A_SS_EQ_MTM]
                    oo = (W.oo_own[si] + cval) / eqs
                    cne = cval / eqs
                    if P.SS_FLAG[si]:
                        skip = eval_setup_skip(P, St, W, t, si, j, lv, sv, np.bool_(True), oo, csh, cne)
                    elif P.SSF_FLAG[si]:
                        fb = entry_formula_bar(P, si, t, t, j)
                        skip = _ss_flat(P, St, W, t, si, j, j, fb, fb, lv, sv,
                                        _count(I, I_PEND, si, N) + W.sched_cnt[si], np.bool_(True), np.bool_(True),
                                        oo, cne)
                    else:  # SSG-3: a static (matrix) SetupSkip
                        skip = (P.SS_MAT[0, 0, 0] if P.SS_MAT.size == 1
                                else P.SS_MAT[si, t, j])
                    if not skip and (P.GUARD_L[si] or P.GUARD_S[si]):
                        # the guards' cap data items at the symbol's setup (source) row (_setupskip_cap_row)
                        cr = entry_formula_bar(P, si, t, t, j)
                        gnet = W.oo_own[si] + cval if P.SS_ORDER_ONLY else lv + sv + cval
                        if P.GUARD_L[si]:
                            c = P.GCAP_L[cr]
                            skip = np.isfinite(c) and gnet > c * eq
                        if not skip and P.GUARD_S[si]:
                            c = P.GCAP_S[cr]
                            skip = np.isfinite(c) and gnet < -c * eq
                    if skip:
                        _refuse(P, St, t, si, j, REJ_SETUP_SKIP, "setup_skip")
                        if _latest_reason_unsettled(St, t):
                            return 0, True
                        continue
                if ent >= mpt:
                    _refuse(P, St, t, si, j, REJ_CAPACITY, "max_per_turn")
                    break
                if (I[I_ACTIVE, si, j] != 0 and not W.rel[si, j]) or W.po[si, j] or ((dx and W.dc_union[si, j]) or (lat and I[I_LAT, si, j] != 0)):
                    continue
                if frozen == 0.0 and P.BLOCK_REENTRY and I[I_EXITED, si, j] != 0:
                    _refuse(P, St, t, si, j, REJ_SAME_BAR_REENTRY, "same_bar_reentry")
                    continue
                if P.REQ_FLAT_PREV and I[I_WAS_ACTIVE, si, j] != 0:
                    _refuse(P, St, t, si, j, REJ_HELD_PREV_CLOSE, "flat_prev_close")
                    continue
                if not P.ALLOW_OPP and not P.TRK[si]:
                    opp = False
                    for k2 in range(S):
                        if k2 == si or P.TRK[k2]:
                            continue
                        occ = ((I[I_ACTIVE, k2, j] != 0 and not W.rel[k2, j])
                               or W.sched[k2, j] or W.po[k2, j] or ((dx and W.dc_union[k2, j]) or (lat and I[I_LAT, k2, j] != 0)))
                        # a target slot's own side (a side="long" target owner may be short)
                        held = St.I[I_TSIDE, k2, j] if P.TGT[k2] and St.I[I_TSIDE, k2, j] != 0 else P.SIDE[k2]
                        if occ and held != side:
                            opp = True
                            break
                    if opp:
                        _refuse(P, St, t, si, j, REJ_OPPOSITE_HELD, "opposite_held", -1)
                        continue
                if P.HAS_PRICE_ORDER[si]:
                    # no finite stop or limit price: no order, so no slot, cap or symbol count
                    if not (np.isfinite(_row_value(P.HAS_STOP_ROWS, P.STOP_ROWS, P.STOP_B2R, si, t, j))
                            or np.isfinite(_row_value(P.HAS_LIMIT_ROWS, P.LIMIT_ROWS, P.LIMIT_B2R, si, t, j))):
                        continue
                if W.slots[si] >= W.maxsetups[si]:
                    _refuse(P, St, t, si, j, REJ_CAPACITY, "max_setups")
                    if _latest_reason_unsettled(St, t):
                        return 0, True
                    continue
                W.slots[si] += 1
                if W.taken[j] and not P.ALLOW_MULTI and not P.TRK[si]:
                    _refuse(P, St, t, si, j, REJ_MAX_SAME_SYMBOL, "max_same_symbol", -1)
                    if _latest_reason_unsettled(St, t):
                        return 0, True
                    continue
                if P.GS > 0 and base + W.sched_cnt[si] < W.maxpos[si]:
                    blocked = False
                    for g in range(P.GS):
                        if P.SG_MEM[g, si] and P.SG_MSS[g] > 0 and W.sgc[g, j] >= P.SG_MSS[g]:
                            blocked = True
                            break
                    if blocked:
                        _refuse(P, St, t, si, j, REJ_MAX_SAME_SYMBOL, "max_same_symbol", g)
                        if _latest_reason_unsettled(St, t):
                            return 0, True
                        continue
                if base + W.sched_cnt[si] >= W.maxpos[si]:
                    _refuse(P, St, t, si, j, REJ_CAPACITY, "max_positions")
                    if _latest_reason_unsettled(St, t):
                        return 0, True
                    continue
                if P.MSC > 0 and W.cc[0 if P.TRK[si] else 1, P.CAT_IDS[j]] >= P.MSC:  # B.2, the slot stays used
                    _refuse(P, St, t, si, j, REJ_MAX_SAME_CATEGORY, "max_same_cat", -1)
                    if _latest_reason_unsettled(St, t):
                        return 0, True
                    continue
                if P.CAT_ON and _cat_blocked(P, St, W, t, si, j, dx):
                    if _latest_reason_unsettled(St, t):
                        return 0, True
                    W.slots[si] -= 1
                    continue
                if new_total >= P.MAX_NEW and not P.TRK[si]:
                    _refuse(P, St, t, si, j, REJ_CAPACITY, "max_new_entries", -1)
                    if _latest_reason_unsettled(St, t):
                        return 0, True
                    break
                px = float(P.PXO[t, j])
                if not np.isfinite(px) or px <= 0.0:
                    _refuse(P, St, t, si, j, REJ_SETUP_SKIP, "invalid_price")
                    W.slots[si] -= 1
                    continue
                pclip = px  # TCL-1, NC-6: a close-filled entry clips (and anchors) at the close
                if P.ENTRY_TIME[si] == ET_THIS_CLOSE or P.ENTRY_TIME[si] == ET_NEXT_CLOSE:
                    pc_ = float(P.PXC[t, j])
                    if np.isfinite(pc_) and pc_ > 0.0:
                        pclip = pc_
                anc = _anchor(P, St, t, si, j, pclip)
                W.cpx[si, j] = anc
                # the size freezes at the anchor (the order price)
                if P.LEV:  # D15: buying power less the running long value and the long reservations
                    W.lvrun[0] = lv + rl
                sh = frozen if frozen > 0.0 else _size_entry(P, St, W, t, si, j, anc, pclip, -1, -1, np.bool_(True))
                W.lvrun[0] = NAN
                if St.AI[AI_STATUS] != ST_OK:
                    return 0, True
                if sh <= 0.0:
                    _zero_size_refuse(P, St, W, t, si, j, "zero_sizing")
                    W.slots[si] -= 1
                    continue
                if sh != sh:
                    _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_NAN_SHARES))
                    return 0, True
                cpx = anc
                if not np.isfinite(cpx) or cpx <= 0.0:
                    cpx = px
                pos_val = (sh * cpx) * _pv(P, j)
                b = False
                reject_cap = "capacity"
                reject_owner = -1
                # benchmark-beta capacity (real strategies): 1 a missing beta, 2 over a bound;
                # Reduce is refused, so a scale below one rejects the candidate
                bblock = 0
                dnet = 0.0
                dgross = 0.0
                if P.BETA and not P.TRK[si]:
                    rb = P.BETA_V[t - 1, j] if t > 0 else NAN
                    if not np.isfinite(rb):
                        bblock = 1
                    else:
                        if eq == 0.0:
                            _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_BETA_ZERO_EQ))
                            return 0, True
                        dnet = float(side) * pos_val / eq * rb
                        dgross = abs(dnet)
                        if _beta_scale(bnet, bgross, dnet, dgross, bunk, P.BETA_B) < 1.0 - 1e-12:
                            bblock = 2
                    b = bblock != 0
                    if b:
                        reject_cap = "missing_beta" if bblock == 1 else "beta_capacity"
                if P.TRK[si]:
                    pass  # trackers skip the account's exposure and dollar caps
                elif side > 0:
                    lvc = lv + rl
                    svc = sv + rs
                    if cap_breached_above(lvc + pos_val, cap_long * eq):
                        b = True
                        if bblock == 0:
                            reject_cap = "max_long_exposure"
                    net_after = lvc + pos_val + svc
                    if cap_breached_above(net_after, max_net * eq):  # one-sided: a long never meets MinNetExp
                        b = True
                        if bblock == 0:
                            reject_cap = "max_net_exposure"
                    if cap_breached_above(lvc + pos_val - svc, cap_gross * eq):
                        b = True
                        if bblock == 0:
                            reject_cap = "max_gross_exposure"
                    if cap_breached_above(lvc + pos_val, P.MAX_LINV):
                        b = True
                        if bblock == 0:
                            reject_cap = "max_long_invested"
                    if cap_breached_above(lvc + pos_val - svc, P.MAX_INV):
                        b = True
                        if bblock == 0:
                            reject_cap = "max_invested"
                else:
                    lvc = lv + rl
                    svc = sv + rs
                    if cap_breached_above(abs(svc) + pos_val, abs(cap_short) * eq):
                        b = True
                        if bblock == 0:
                            reject_cap = "max_short_exposure"
                    net_after = lvc + svc - pos_val
                    if cap_breached_below(net_after, min_net * eq):  # one-sided: a short never meets MaxNetExp
                        b = True
                        if bblock == 0:
                            reject_cap = "min_net_exposure"
                    if cap_breached_above(lvc - svc + pos_val, cap_gross * eq):
                        b = True
                        if bblock == 0:
                            reject_cap = "max_gross_exposure"
                    if cap_breached_above(abs(svc) + pos_val, P.MAX_SINV):
                        b = True
                        if bblock == 0:
                            reject_cap = "max_short_invested"
                    if cap_breached_above(lvc - svc + pos_val, P.MAX_INV):
                        b = True
                        if bblock == 0:
                            reject_cap = "max_invested"
                count_b = False  # StatsGroup count caps are not reducible
                if P.G > 0:
                    for g in range(P.G):
                        if not P.CAP_MEM[g, si]:
                            continue
                        cap = P.CAP_VAL[g, 0]
                        if np.isfinite(cap) and St.CB[CB_POS, g] + 1.0 > cap:
                            b = True
                            count_b = True
                            reject_cap = "max_positions"
                            reject_owner = g
                            break
                        cap = P.CAP_VAL[g, 1]
                        if np.isfinite(cap) and St.CB[CB_NEW, g] + 1.0 > cap:
                            b = True
                            count_b = True
                            reject_cap = "max_new_positions"
                            reject_owner = g
                            break
                if St.FCM.size:
                    St.FCM[1, si, j] = _futures_margin(P, St, W, t, si, j, False, True)
                    if St.FCM[1, si, j] != St.FCM[1, si, j]:
                        # FuturesMargin n/a at the decision drops the setup (native, no Skip row)
                        _refuse(P, St, t, si, j, REJ_SETUP_SKIP, "futures_margin_unavailable")
                        W.slots[si] -= 1
                        continue
                if not b and P.G > 0:
                    b = _sg_expo_blocked(P, St, W, t, si, j, side, sh, cpx, pos_val, eq)
                    if b:
                        reject_cap = W.ref_cap[0]
                        reject_owner = W.ref_owner[0]
                if not b and P.EG_N > 0 and not P.TRK[si]:  # B.1 on the running book
                    for g in range(P.EG_N):
                        if not P.EG_MEM[g, si]:
                            continue
                        gl = W.egl[g]
                        gs = W.egs[g]
                        if side > 0:
                            b = (cap_breached_above(gl + pos_val, P.EG_CAP[g, 0])
                                 or cap_breached_above(gl + pos_val + gs, P.EG_CAP[g, 2])
                                 or cap_breached_above(gl + pos_val - gs, P.EG_CAP[g, 3]))
                        else:
                            b = (cap_breached_above(abs(gs) + pos_val, P.EG_CAP[g, 1])
                                 or cap_breached_below(gl + gs - pos_val, -P.EG_CAP[g, 2])
                                 or cap_breached_above(gl - gs + pos_val, P.EG_CAP[g, 3]))
                        if b:
                            break
                if not b and sym_on and not P.TRK[si]:
                    proj = abs(((W.symq[j] + float(side) * sh) * cpx) * _pv(P, j))
                    if proj > pymax(0.0, eq) * P.SYMCAP + 1e-12:
                        b = True
                        reject_cap = "max_symbol_exposure"
                reduce_cut = False
                if b and not count_b and P.RED[si] and frozen == 0.0:
                    # C.6 Reduce: shrink to the smallest continuous headroom, then re-check
                    # the StatsGroup exposure caps at the reduced notional
                    red = _reduce_shares(P, St, W, t, si, j, side, cpx, sh, eq, lv + rl, sv + rs, cap_long, cap_short,
                                         min_net, max_net, cap_gross)
                    # W3 m: the dollar floor precedes declared QtyRound/lot.
                    if 0.0 < red < sh:
                        floor = P.RED_FLOOR[si]
                        if P.RED_AST[si]:
                            bar = entry_formula_bar(P, si, t, t, j)
                            fsh = abs(St.F[F_SHARES, si, j]) / _split_r(P, t, bar, j) if St.I[I_ACTIVE, si, j] != 0 else 0.0
                            floor = _entry_dollar_flat(P, St, W, t, si, j, bar, fsh,
                                                       P.RED_OPS[si], P.RED_VALS[si], P.RED_CH[si], P.RED_MIDS[si])
                            if not np.isfinite(floor) or floor <= 0.0:
                                red = 0.0
                        if (red * cpx) * _pv(P, j) < floor:
                            red = 0.0
                    if red > 0.0:
                        reduce_cut = red < sh
                        sh = red
                        pos_val = (sh * cpx) * _pv(P, j)
                        b = False
                        if not P.TRK[si]:
                            net_after = lv + rl + sv + rs + float(side) * pos_val
                            b = (cap_breached_below(net_after, min_net * eq) if side < 0
                                 else cap_breached_above(net_after, max_net * eq))
                            if b:  # the cap that rejects the reduced quantity (the allocator's)
                                reject_cap = "min_net_exposure" if side < 0 else "max_net_exposure"
                                reject_owner = -1
                        if not b and P.G > 0:
                            b = _sg_expo_blocked(P, St, W, t, si, j, side, sh, cpx, pos_val, eq)
                            if b:
                                reject_cap = W.ref_cap[0]
                                reject_owner = W.ref_owner[0]
                if not b and sym_on and not P.TRK[si]:
                    proj = abs(((W.symq[j] + float(side) * sh) * cpx) * _pv(P, j))
                    if proj > pymax(0.0, eq) * P.SYMCAP + 1e-12:
                        b = True
                        reject_cap = "max_symbol_exposure"
                if b:
                    _refuse(P, St, t, si, j, REJ_CAPACITY, reject_cap, reject_owner)
                    if _latest_reason_unsettled(St, t):
                        return 0, True
                    if bblock != 0:  # beta_constraint_counts: only a beta rejection counts
                        St.AI[AI_BETA_CON] += 1
                        if bblock == 1:
                            St.AI[AI_BETA_MISS] += 1
                    continue
                if sym_on and not P.TRK[si]:
                    W.symq[j] += float(side) * sh
                W.sched[si, j] = True
                W.sched_sh[si, j] = sh
                W.sched_reduced[si, j] = reduce_cut
                W.sched_cnt[si] += 1
                W.oo_own[si] += float(side) * pos_val
                ent += 1
                if not P.TRK[si]:
                    new_total += 1
                    bnet += dnet
                    bgross += dgross
                    if not P.ALLOW_MULTI:
                        W.taken[j] = True
                    if side > 0:
                        lv += pos_val
                    else:
                        sv -= pos_val
                    for g in range(P.EG_N):
                        if P.EG_MEM[g, si]:
                            if side > 0:
                                W.egl[g] += pos_val
                            else:
                                W.egs[g] -= pos_val
                if P.MSC > 0:
                    W.cc[0, P.CAT_IDS[j]] += 1
                    if not P.TRK[si]:
                        W.cc[1, P.CAT_IDS[j]] += 1
                if P.G > 0:
                    signed = abs(pos_val) if side >= 0 else -abs(pos_val)
                    for g in range(P.G):
                        if not P.CAP_MEM[g, si]:
                            continue
                        St.CB[CB_POS, g] += 1.0
                        St.CB[CB_NEW, g] += 1.0
                        if signed > 0.0:
                            St.CB[CB_LV, g] += signed
                        else:
                            St.CB[CB_SV, g] += signed
                reserved_cash = 0.0
                if P.BND:
                    reserved_cash = _bounded_reserve(P, St, W, t, si, j, side, sh, cpx, pos_val)
                if P.DEFER and P.ENTRY_TIME[si] == ET_THIS_CLOSE:
                    W.tc_reserved[0, si, j] = sh
                    W.tc_reserved[1, si, j] = pos_val
                    W.tc_reserved[2, si, j] = reserved_cash
                for g in range(P.GS):
                    if P.SG_MEM[g, si]:
                        W.sgc[g, j] += 1
                W.order[n_sched, 0] = si
                W.order[n_sched, 1] = j
                n_sched += 1
    if P.ANY_QTY_ROUND:
        # The post-allocation QtyRound pass walks the mask row-major. A real row
        # takes it only when a real strategy declares QtyRound (E.4).
        for si in range(S):
            if not (P.TRK[si] or real_qty_round):
                continue
            for j in range(N):
                if not W.sched[si, j]:
                    continue
                step = _qty_step(P, si, t, j)
                if step > 0.0:
                    q = W.sched_sh[si, j] / step
                    if q != q or not np.isfinite(q):
                        _fail(St, t, np.int64(ST_VALUE_ERROR), np.int64(0))
                        return 0, True
                    W.sched_sh[si, j] = round_to_step(W.sched_sh[si, j], step)
                    if W.sched_sh[si, j] <= 0.0:
                        W.sched[si, j] = False
        kept = 0
        for k in range(n_sched):
            if W.sched[W.order[k, 0], W.order[k, 1]]:
                W.order[kept, 0] = W.order[k, 0]
                W.order[kept, 1] = W.order[k, 1]
                kept += 1
        n_sched = kept
    base = St.AI[AI_ORDER_COUNTER]  # one creation counter through every pass of the bar
    for k in range(n_sched):
        W.sched_prio[W.order[k, 0], W.order[k, 1]] = t * 1_000_000 + base + k
    St.AI[AI_ORDER_COUNTER] += n_sched
    return n_sched, True


@njit(cache=True)
def _finalize_caps(P, St, W, t, n_sched, phase, close):
    """_finalize_stats_group_cap_scheduled_reservations (argwhere = row-major); ``close``:
    the close phase, where a filled cell is marked at the close valuation (TCL-7)."""
    I = St.I
    F = St.F
    pv = P.PV
    for si in range(P.S):
        for j in range(P.N):
            if not W.sched[si, j] or St.HANDLED[phase, si, j]:
                continue
            reserved = abs(W.sched_sh[si, j])
            if reserved <= 0.0:
                continue
            anc = _anchor(P, St, t, si, j, float(P.PXO[t, j]))
            if not np.isfinite(anc) or anc <= 0.0:
                anc = float(P.PXO[t, j])
            old = (abs(reserved) * anc) * _pv(P, j)
            mark = W.vexp[j]
            if I[I_ACTIVE, si, j] != 0:
                realized = abs(F[F_SHARES, si, j])
                if realized > 0.0:
                    fmark = W.vclose[j] if close else NAN
                    if not (np.isfinite(fmark) and fmark > 0.0):
                        fmark = mark
                    new = old if P.QF_FLAG[si] and realized + 1e-12 < reserved else (abs(realized) * fmark) * _pv(P, j)
                    _cap_adjust(P, St, si, 0.0, 0.0, old, new)
                else:
                    new = 0.0
                    _cap_adjust(P, St, si, -1.0, -1.0, old, 0.0)
            elif I[I_PEND, si, j] != 0 and abs(F[F_P_SHARES, si, j]) > 0.0:
                pend = abs(F[F_P_SHARES, si, j])
                new = (abs(pend) * _pending_cap_anchor(P, St, si, j, mark)) * _pv(P, j)  # still resting: order price
                _cap_adjust(P, St, si, 0.0, 0.0, old, new)
            elif St.ZM.size and St.ZM[phase, si, j]:
                new = 0.0
                _cap_adjust(P, St, si, -1.0, 0.0, old, 0.0)
            else:
                new = 0.0
                _cap_adjust(P, St, si, -1.0, -1.0, old, 0.0)
            if P.BND_SYM or P.BND_CAT:
                index = np.searchsorted(P.BND_KEYS, _cat(P, si, t, j)) if P.BND_CAT else 0
                for g in range(P.G):
                    if P.CAP_MEM[g, si]:
                        if P.BND_SYM:
                            St.BY[g, j] += new - old
                        if P.BND_CAT:
                            St.BC[g, index] += new - old
            St.HANDLED[phase, si, j] = True


# ---------------------------------------------------------------------------
# Creation-time materialization
# ---------------------------------------------------------------------------


@njit(cache=True)
def _clear_pending(St, si, j):
    if St.FCM.size:
        St.FCM[1, si, j] = NAN
    St.I[I_PEND, si, j] = 0
    St.I[I_PEND_AGE, si, j] = 0
    St.F[F_P_STOP, si, j] = NAN
    St.F[F_P_LIMIT, si, j] = NAN
    St.F[F_P_EXTRA, si, j] = NAN
    St.F[F_P_SHARES, si, j] = 0.0


@njit(cache=True)
def _create_pending(P, St, W, t, si, j, stop, limit, extra, frozen, prio):  # True: dropped for zero shares (D4)
    if _latest_reason_unsettled(St, t):
        return False
    I = St.I
    F = St.F
    side = P.SIDE[si]
    I[I_P_OWNER_EXP, si, j] = -1
    extra = 0.0 if not np.isfinite(extra) else pymax(0.0, extra)
    I[I_PEND, si, j] = 1
    if P.SCHED_PRICE[si]:
        if P.EXPIRY[si][t, j] < 0:
            _fail(St, t, np.int64(ST_VALUE_ERROR), np.int64(0))
            return False
        I[I_P_OWNER_EXP, si, j] = P.EXPIRY[si][t, j]
    I[I_PEND_AGE, si, j] = 1
    if P.SPILL:  # a new order, even when an exit cancelled a remainder in this slot on this bar
        I[I_PEND_WAS, si, j] = 0
    I[I_P_PRIO, si, j] = prio
    F[F_P_STOP, si, j] = stop
    F[F_P_LIMIT, si, j] = limit
    F[F_P_EXTRA, si, j] = extra
    px = limit if np.isfinite(limit) else stop
    if not (np.isfinite(px) and px > 0.0):
        _clear_pending(St, si, j)
        F[F_P_QREF, si, j] = NAN
        I[I_P_OWNER_EXP, si, j] = -1
        return False
    F[F_P_QREF, si, j] = px if P.ORDER_PRICE[si] else NAN
    if I[I_ACTIVE, si, j] == 0:
        F[F_E_FRAC_ALLOC, si, j] = _eq_base(P, St, si)
    sh = float(side) * pymax(0.0, frozen)
    if sh == 0.0:
        _clear_pending(St, si, j)
        F[F_P_QREF, si, j] = NAN
        I[I_P_OWNER_EXP, si, j] = -1
        _zero_size_refuse(P, St, W, t, si, j, "qty_zero_after_sizing")  # D4: a zero-share order is dropped and reported
        return True
    F[F_P_SHARES, si, j] = sh
    return False


@njit(cache=True)
def _fill_scheduled(P, St, W, t, si, j, raw, kind, live, cls, cap_phase):
    """_fill_one_entry with a resolved candidate and frozen allocator shares."""
    W.qnf[si, j] = False  # only this fill's own sizing labels its zero-share refusal
    side = P.SIDE[si]
    exec_raw = raw
    if (P.RTC_FLAGS.size and P.RTC_FLAGS[si] and kind == KIND_MARKET
            and P.ENTRY_TIME[si] == ET_NEXT_OPEN):
        exec_raw = P.RTC_PRICES[t, j]
        if not np.isfinite(exec_raw) or exec_raw <= 0.0:
            return
    # Keep raw for the order's causal sizing anchor; costs/FillPrice use exec_raw.
    ex = _exec_price(P, St, t, si, j, exec_raw, side, np.bool_(True), kind, 0, exec_raw, 0.0, _entry_slip_route(P, St, t, si, j, raw, kind, cls))
    anc = _anchor(P, St, t, si, j, raw)
    if P.NC_FREEZE[si] and not _nc_bases(P, St, t, si, j)[3]:
        return
    frozen = W.sched_sh[si, j] if W.sched_sh[si, j] > 0.0 else 0.0
    if not (frozen > 0.0):
        _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_NAN_SHARES))
        return
    # a deferred ThisClose fill's QtyFinal reads the cash before the bar's fills
    qe, qc = _qf_nc_bases(P, St, t, si, j, W.dc_cash[si] if live else _strat_cash(P, St, si))
    # frozen shares: the leverage clip, then QtyFinal (QTY-4)
    if P.QP_FILL[si]:  # QtyPrice: FillPrice: sized again at the fill price
        frozen = _size_entry(P, St, W, t, si, j, ex, ex, W.cnt[0, si], W.cnt[1, si], np.bool_(True))
        if St.AI[AI_STATUS] != ST_OK:
            return
    # For a latent market order this clip is the broker's submission-time check on an estimate (the
    # scheduled price); _fill_latent's clip is the second check, against the real cash at the fill.
    sh = _qty_final_eq(P, St, W, t, si, j, _cash_clip(P, St, t, si, j, _lev_clip(P, St, W, si, j, frozen, ex, t), ex),
                       W.cnt[0, si], W.cnt[1, si], ex, t, qc, qe)
    if St.AI[AI_STATUS] != ST_OK:
        return
    if (P.ER or P.RT_SLIP or P.SLIP_MODEL == SM_SQRT) and sh > 0.0:
        ex1 = _exec_price(P, St, t, si, j, exec_raw, side, np.bool_(True), kind, 0, exec_raw, _entry_fill_qty(P, W, t, si, j, sh), _entry_slip_route(P, St, t, si, j, raw, kind, cls))
        if St.AI[AI_STATUS] != ST_OK:
            return
        if not (abs(ex1 - ex) <= 1e-12):
            ex = ex1
            if not (P.LAT > 0 and kind == KIND_MARKET):  # a latent order is clipped at its delayed execution
                sh = _reclip_frozen(P, St, W, si, j, sh, ex, t)  # DRV1-00: the frozen size clipped again here
    if sh <= 0.0:
        _zero_size_refuse(P, St, W, t, si, j, "qty_zero_after_sizing")
        if St.ZM.size and P.QF_FLAG[si] and frozen > 0.0:
            St.ZM[cap_phase, si, j] = True
        return
    if P.LAT > 0 and kind == KIND_MARKET and _lat_defer(P, St, t, si, j, sh, anc):
        return
    ok = _commit_entry(P, St, W, t, si, j, sh, exec_raw, ex, kind, anc, np.bool_(False))
    # SPILL-8: a remainder keeps the plan's prices even when no slice filled
    if P.SPILL and St.F[F_P_UNFILLED, si, j] != 0.0:
        _spill_keep_prices(P, St, t, si, j)
    _spill_stamp(P, St, t, si, j, anc, ok)
    if not ok:
        return
    normal = _size_entry(P, St, W, t, si, j, anc, ex, -1, -1, np.bool_(True))  # NC-4
    if normal > sh + 0.01:
        St.I[I_REDUCED, si, j] = 1
        St.F[F_TARGET_SH, si, j] = normal


@njit(cache=True)
def _fill_pending(P, St, W, t, si, j, raw, kind, cls):
    """_fill_pending_creation_time_candidate: the frozen RealTest path, or (Python
    selectors) the order's shares with the cash clip and rounding at its creation bar,
    committed under the full constraints (an unfilled order stays)."""
    W.qnf[si, j] = False  # only this fill's own sizing labels its zero-share refusal
    I = St.I
    F = St.F
    tail = P.NONRT
    if I[I_PEND, si, j] == 0:
        return
    if P.HAS_EXEC_SRC[si] and P.OWNER[si][t, j] < 0:
        return
    if I[I_ACTIVE, si, j] != 0 and not (P.SPILL and F[F_P_UNFILLED, si, j] != 0.0):
        _clear_pending(St, si, j)
        return
    if not P.UNIV[t, j]:
        return
    side = P.SIDE[si]
    if P.ER and _er_blocked(P, St, t, j, side, np.bool_(True)):
        _er_refuse(P, St, t, si, j)
        return  # the order stays pending
    ex = _exec_price(P, St, t, si, j, raw, side, np.bool_(True), kind, 0, raw, 0.0, _entry_slip_route(P, St, t, si, j, raw, kind, cls))
    pend_sh = abs(F[F_P_SHARES, si, j])
    if not (pend_sh > 0.0):
        _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_NAN_SHARES))
        return
    sh = pend_sh
    prio = I[I_P_PRIO, si, j] // 1_000_000
    qr_row = 0 if prio < 0 else (P.D - 1 if prio > P.D - 1 else prio)
    # QtyPrice: FillPrice: sized at the fill price; a spill remainder fills what is left
    fill_priced = P.QP_FILL[si] and not (P.SPILL and F[F_P_UNFILLED, si, j] != 0.0)
    grid_row = t if fill_priced else qr_row  # the order's QtyRound grid: its creation row
    if fill_priced:
        pend_sh = _size_entry(P, St, W, t, si, j, ex, ex, -1, -1, np.bool_(False))
        if St.AI[AI_STATUS] != ST_OK:
            return
        sh = pend_sh if tail else _cash_clip(P, St, t, si, j, _lev_clip(P, St, W, si, j, pend_sh, ex, t), ex)
        # QtyFinal again on the re-sized order, at the order's setup row
        sh = _qty_final(P, St, W, t, si, j, sh, -1, -1, ex, qr_row, _strat_cash(P, St, si))
        if St.AI[AI_STATUS] != ST_OK:
            return
    else:
        sh = (_size_tail(P, St, W, si, j, pend_sh, ex, qr_row, True) if tail
              else _cash_clip(P, St, grid_row, si, j, _lev_clip(P, St, W, si, j, pend_sh, ex, grid_row), ex))
    if (P.ER or P.RT_SLIP or P.SLIP_MODEL == SM_SQRT) and sh > 0.0:
        ex1 = _exec_price(P, St, t, si, j, raw, side, np.bool_(True), kind, 0, raw, _entry_fill_qty(P, W, t, si, j, sh), _entry_slip_route(P, St, t, si, j, raw, kind, cls))
        if St.AI[AI_STATUS] != ST_OK:
            return
        if not (abs(ex1 - ex) <= 1e-12):
            ex = ex1
            if tail:  # a fill-priced order keeps its fill-price size (QtyFinal included), clipped again here
                sh = _size_tail(P, St, W, si, j, sh if fill_priced else pend_sh, ex, grid_row, True)
            else:  # DRV1-00: the frozen size clipped again at this price
                sh = _reclip_frozen(P, St, W, si, j, sh, ex, grid_row)
    if sh <= 0.0:
        _zero_size_refuse(P, St, W, t, si, j, "qty_zero_after_sizing")
        return
    qref = F[F_P_QREF, si, j]
    if not (P.ORDER_PRICE[si] and np.isfinite(qref) and qref > 0.0):
        if kind == KIND_LIMIT and np.isfinite(F[F_P_LIMIT, si, j]):
            qref = F[F_P_LIMIT, si, j]
        elif kind == KIND_STOP and np.isfinite(F[F_P_STOP, si, j]):
            qref = F[F_P_STOP, si, j]
        else:
            qref = raw
    if not _commit_entry(P, St, W, t, si, j, sh, raw, ex, kind, qref, tail, grid_row):
        return
    I[I_PEND, si, j] = 0
    I[I_PEND_AGE, si, j] = 0
    if F[F_P_UNFILLED, si, j] == 0.0:  # a new remainder keeps its stored prices
        F[F_P_STOP, si, j] = NAN
        F[F_P_LIMIT, si, j] = NAN
        F[F_P_EXTRA, si, j] = NAN
    F[F_P_SHARES, si, j] = 0.0


@njit(cache=True)
def _universe_allows(P, t, si, j):
    if P.UNIV[t, j]:
        return True
    if P.SHIFTED[si] and t >= 1:
        return P.UNIV[t - 1, j]
    return False


@njit(cache=True)
def _entry_skip(P, St, W, t, si, j, live):
    """_entry_skip_blocks at a fill; True means skip. FlatExpr: infinity warns and skips;
    missing values skip silently. AST non-finite values skip without a warning. ``live`` (the
    ThisClose phase) reads exposures of the live book at the valuation close instead
    of the P15 values."""
    ne = St.A[A_NE_OPEN]
    le = St.A[A_LE_OPEN]
    se = St.A[A_SE_OPEN]
    ge = St.A[A_GE_OPEN]
    if live:
        _exposure_context(P, St, W, W.vclose)
        ne = St.A[A_CTX_NE]
        le = St.A[A_CTX_LE]
        se = St.A[A_CTX_SE]
        ge = St.A[A_CTX_GE]
    fb = entry_formula_bar(P, si, t, t, j)
    pos = _count(St.I, I_ACTIVE, si, P.N)
    pend = _count(St.I, I_PEND, si, P.N)
    eq = _eq_base(P, St, si)
    if P.ES_KIND[si] == 1:
        v = eval_flatexpr_scalar(
            P.ES_OPS[si], P.ES_VALS[si], P.ES_CH[si], P.ES_MIDS[si],
            fb, j, 0, 0.0, P.MATRIX_STACK, ne, le, se, ge,
            pos, pend, eq, _strat_cash(P, St, si), St.A[A_CORE_PNL],
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            NAN, NAN, NAN, NAN, 0.0, fb, row_maps=P.ROW_MAPS,
        )
        if not np.isfinite(v):
            if not np.isnan(v):
                _warn(St, np.int64(H_ENTRY_SKIP), si, j, t, v)
            return True
        return v != 0.0
    o = W.ss_outer
    o[V_NETEXP] = ne
    o[V_LONGEXP] = le
    o[V_SHORTEXP] = se
    o[V_GROSSEXP] = ge
    o[V_POSCOUNT] = float(pos)
    o[V_PENDCOUNT] = float(pend)
    o[V_EQUITY] = eq
    o[V_CASH] = _strat_cash(P, St, si)
    o[V_BARS_HELD] = 0.0
    o[V_FILL_PRICE] = 0.0
    v = run_expr(P, St, W, P.ES_CODE[si], P.ES_CONST[si], si, j, fb, t)
    return v != 0.0


@njit(cache=True)
def _fill_creation_time(P, St, W, t, n_sched, reentry, sel, cap_phase=0, opening=False):
    """_fill_creation_time_entries: plans, pending re-evaluation, one queue. ``sel``
    filters the resting orders re-evaluated: 0 all, 1 all but ThisClose strategies
    (deferred bar), 2 ThisClose strategies only (the close phase). ``opening`` (the main pass):
    the held positions' resting levels are set before the first intrabar or close fill (Wave S),
    a later entry's attached ones right after its fill."""
    live = sel == 2
    I = St.I
    F = St.F
    N = P.N
    if P.ANY_ESC and n_sched > 1:
        # EntryScore: under the RealTest selector it ranks each strategy's own orders and the strategies then take
        # turns, one fill each, in creation order (native); a Python selector sorts all orders by score. The plans
        # take this call's creation priorities in that order.
        m = 0
        for k in range(n_sched):
            si = W.order[k, 0]
            j = W.order[k, 1]
            sc = P.ESC_MAT[si][t, j] if P.ESC_FLAG[si] else 0.0
            if not np.isfinite(sc):
                continue
            W.p_perm[m] = k
            W.p_key[m] = -sc
            W.q_prio[m] = W.sched_prio[si, j]
            m += 1
        by_creation = np.argsort(W.q_prio[:m], kind="mergesort")
        by_score = by_creation[np.argsort(W.p_key[:m][by_creation], kind="mergesort")]
        vals = np.sort(W.q_prio[:m])
        plans = W.p_perm[:m].copy()
        perm = by_score
        if not P.NONRT:
            first_plan = np.full(W.sched_prio.shape[0], -1, dtype=np.int64)
            taken = np.zeros(W.sched_prio.shape[0], dtype=np.int64)
            for place in range(m):
                si = W.order[plans[by_creation[place]], 0]
                if first_plan[si] < 0:
                    first_plan[si] = place
            turn_key = np.zeros(m, dtype=np.int64)
            for r in by_score:
                si = W.order[plans[r], 0]
                turn_key[r] = taken[si] * (m + 1) + first_plan[si]
                taken[si] += 1
            perm = np.argsort(turn_key, kind="mergesort")
        for r in range(m):
            k = plans[perm[r]]
            W.sched_prio[W.order[k, 0], W.order[k, 1]] = vals[r]
    # D15: under leverage a working order's frozen size reads the buying power less the book, the
    # reservations and the orders frozen before it in this pass (one budget, as the allocation)
    lev_res = 0.0
    if P.LEV:
        lev_res, _ = _reserved_orders(P, St)
        if reentry and P.DEFER:
            lev_res, _ = _queued_close_reserved(P, St, W, t, lev_res, 0.0, 3)
    # 1. plans, in creation order (the allocator's acceptance order)
    for k in range(n_sched):
        si = W.order[k, 0]
        j = W.order[k, 1]
        # a non-finite EntryScore drops the plan: no fill, no resting order, no sizing
        W.p_drop[k] = P.ANY_ESC and P.ESC_FLAG[si] and not np.isfinite(P.ESC_MAT[si][t, j])
        if W.p_drop[k]:
            W.p_has[k] = False
            continue
        side = P.SIDE[si]
        raw_stop, raw_limit, zero_market = _entry_rows(P, si, t, j)
        stop = _olevel(P, St, t, si, j, raw_stop, side, np.bool_(True)) if np.isfinite(raw_stop) else raw_stop
        limit = _olevel(P, St, t, si, j, raw_limit, side, np.bool_(False)) if np.isfinite(raw_limit) else raw_limit
        extra = _lx_row(P, si, t, j)
        px, kind, cls = _resolve(P, St, t, si, j, side, stop, limit, extra, raw_stop, raw_limit,
                                 P.ENTRY_TIME[si])
        W.p_stop[k] = stop
        W.p_limit[k] = limit
        W.p_frozen[k] = 0.0
        W.qnf[si, j] = False  # set again when the order is sized below
        W.p_has[k] = False
        defer = (P.LAT > 0 and (kind == KIND_STOP or kind == KIND_LIMIT) and P.ALLOW_WO
                 and (P.ENTRY_TIME[si] == ET_NONE or P.ENTRY_TIME[si] == ET_INTRADAY)
                 and not (P.ER and _er_blocked(P, St, t, j, side, np.bool_(True))))
        if St.AI[AI_STATUS] != ST_OK:
            return
        # Wave Q1: the re-entry pass follows the intrabar exits that freed its capacity, so it
        # fills only close executions; an open fill or an earlier H/L touch came before them.
        if reentry and kind != KIND_NONE and cls != CLS_CLOSE:
            kind = KIND_NONE
        if kind != KIND_NONE and not defer:  # latency: a same-bar trigger rests as a working order
            W.p_has[k] = True
            W.p_px[k] = px
            W.p_kind[k] = kind
            W.p_cls[k] = cls
        elif (not P.HAS_PRICE_ORDER[si] or zero_market) and (not np.isfinite(stop)) and (not np.isfinite(limit)):
            close = (P.ENTRY_TIME[si] == ET_THIS_CLOSE or P.ENTRY_TIME[si] == ET_NEXT_CLOSE
                     or (P.POM_CLOSE and P.ENTRY_TIME[si] == ET_NONE))
            mpx = float(P.PHC[t, j]) if close else float(P.PHO[t, j])
            if np.isfinite(mpx) and mpx > 0.0 and (close or not reentry):  # no fill at a missing price
                W.p_has[k] = True
                W.p_kind[k] = KIND_MARKET
                W.p_px[k] = mpx
                W.p_cls[k] = CLS_CLOSE if close else CLS_OPEN
            else:
                W.p_drop[k] = True  # the loop drops an unresolved ordinary market plan
        if P.LEV and W.p_has[k] and side > 0 and not P.TRK[si] and W.sched_sh[si, j] > 0.0:
            # D15: an immediate long the allocation accepted holds its executable value in the budget
            lev_res += (W.sched_sh[si, j] * W.p_px[k]) * _pv(P, j)
        if (not W.p_has[k] and (np.isfinite(stop) or np.isfinite(limit)) and P.ALLOW_WO
                and (P.ENTRY_TIME[si] == ET_NONE or P.ENTRY_TIME[si] == ET_INTRADAY)):  # NC-9
            anc = _anchor(P, St, t, si, j, float(P.PXO[t, j]))
            if np.isfinite(anc) and anc > 0.0:
                if P.LEV:
                    W.lvrun[0] = St.A[A_LONG_OPEN] + lev_res
                sh = _size_entry(P, St, W, t, si, j, anc, anc, W.cnt[0, si], W.cnt[1, si],
                                 np.bool_(False))
                W.lvrun[0] = NAN
                if sh > 0.0:
                    sh = pymax(0.0, _qty_final(P, St, W, t, si, j, sh, W.cnt[0, si], W.cnt[1, si], anc, t,
                                                 _strat_cash(P, St, si)))
                if W.sched_reduced[si, j]:
                    sh = pymin(sh, W.sched_sh[si, j])
                W.p_frozen[k] = sh if sh > 0.0 else 0.0
                if P.LEV and side > 0 and sh > 0.0 and not P.TRK[si]:
                    lev_res += (sh * anc) * _pv(P, j)
        if St.AI[AI_STATUS] != ST_OK:
            return
    # 2. pending candidates, row-major. E.4: a re-entry pass that only a tracker's
    # exit made due (no real exit as of the pass) re-evaluates tracker orders only;
    # the run without trackers has no such pass.
    trk_only = reentry and P.HAS_TRK
    if trk_only:
        for si in range(P.S):
            if P.TRK[si]:
                continue
            for j in range(N):
                if (W.xgs[si, j] != 0) if live else (St.X_ANY[j] != 0):
                    trk_only = False
    nq = 0
    for si in range(P.S):
        is_tc = P.ENTRY_TIME[si] == ET_THIS_CLOSE or P.ENTRY_TIME[si] == ET_NEXT_CLOSE
        if (sel == 1 and is_tc) or (sel == 2 and not is_tc):
            continue
        if trk_only and not P.TRK[si]:
            continue
        for j in range(N):
            if I[I_PEND, si, j] == 0:
                continue
            if P.HAS_EXEC_SRC[si] and P.OWNER[si][t, j] < 0:
                continue
            rem = P.SPILL and F[F_P_UNFILLED, si, j] != 0.0
            if I[I_ACTIVE, si, j] != 0 and not rem:
                _clear_pending(St, si, j)
                continue
            if P.LAT > 0 and _lat_blocked(P, St, si, j):
                continue
            if not P.UNIV[t, j]:
                if rem:  # SPILL-14: a remainder leaving the universe is cancelled
                    _spill_cancel(St, si, j)
                continue
            stop = F[F_P_STOP, si, j]
            limit = F[F_P_LIMIT, si, j]
            px, kind, cls = _resolve(P, St, t, si, j, P.SIDE[si], stop, limit,
                                     F[F_P_EXTRA, si, j], stop, limit, P.ENTRY_TIME[si])
            if kind == KIND_NONE and rem and not (np.isfinite(stop) or np.isfinite(limit)):
                if (P.ENTRY_TIME[si] == ET_THIS_CLOSE or P.ENTRY_TIME[si] == ET_NEXT_CLOSE
                        or (P.POM_CLOSE and P.ENTRY_TIME[si] == ET_NONE)):
                    px, kind, cls = float(P.PHC[t, j]), KIND_MARKET, CLS_CLOSE
                else:
                    px, kind, cls = float(P.PHO[t, j]), KIND_MARKET, CLS_OPEN
                if not (np.isfinite(px) and px > 0.0):  # no market fill at a missing price
                    continue
            if kind == KIND_NONE or (reentry and cls != CLS_CLOSE):
                continue
            sc = _score(P, W, si, t, j) if P.WOP == 2 else 0.0
            if P.WOP == 2 and not np.isfinite(sc):
                continue
            W.q_src[nq] = 0
            W.q_si[nq] = si
            W.q_j[nq] = j
            W.q_px[nq] = px
            W.q_kind[nq] = kind
            W.q_cls[nq] = cls
            W.q_prio[nq] = I[I_P_PRIO, si, j]
            W.q_score[nq] = sc
            nq += 1
    if St.AI[AI_STATUS] != ST_OK:
        return
    for k in range(n_sched):
        if not W.p_has[k]:
            continue
        sc = _score(P, W, W.order[k, 0], t, W.order[k, 1]) if P.WOP == 2 else 0.0
        if P.WOP == 2 and not np.isfinite(sc):
            continue
        W.q_score[nq] = sc
        W.q_src[nq] = 1
        W.q_si[nq] = W.order[k, 0]
        W.q_j[nq] = W.order[k, 1]
        W.q_px[nq] = W.p_px[k]
        W.q_kind[nq] = W.p_kind[k]
        W.q_cls[nq] = W.p_cls[k]
        W.q_prio[nq] = W.sched_prio[W.order[k, 0], W.order[k, 1]]
        nq += 1
    # 3. stable sort by (fill class, pending first, creation priority); working_order_priority
    # "creation" drops the pending-first term, "score" puts the descending score before it
    for k in range(nq):
        W.q_idx[k] = k
    for a in range(1, nq):
        cur = W.q_idx[a]
        b = a - 1
        while b >= 0:
            prev = W.q_idx[b]
            later = False
            if W.q_cls[prev] != W.q_cls[cur]:
                later = W.q_cls[prev] > W.q_cls[cur]
            elif P.WOP == 2 and -W.q_score[prev] != -W.q_score[cur]:
                later = -W.q_score[prev] > -W.q_score[cur]
            elif P.WOP == 0 and W.q_src[prev] != W.q_src[cur]:
                later = W.q_src[prev] > W.q_src[cur]
            else:
                later = W.q_prio[prev] > W.q_prio[cur]
            if later:
                W.q_idx[b + 1] = prev
                b -= 1
            else:
                break
        W.q_idx[b + 1] = cur
    # 4. fills
    # 8b B: the opening account, copied only when an entry of a strategy whose attached exit reads the account
    # (P.IB_OVR) may fill after the open phase
    ovr_wanted = False
    if opening:
        for a in range(nq):
            if P.IB_OVR[W.q_si[a]] and W.q_cls[a] != CLS_OPEN:
                ovr_wanted = True
    open_acct = _acct_empty(St)
    pre_acct = open_acct
    have_open = False
    for a in range(nq):
        q = W.q_idx[a]
        si = W.q_si[q]
        j = W.q_j[q]
        if opening and W.q_cls[q] != CLS_OPEN:
            _ib_open(P, St, W, t)
            if St.AI[AI_STATUS] != ST_OK:
                return
            if ovr_wanted and not have_open:
                open_acct = _acct_copy(St)
                have_open = True
        after_fill = opening and W.ib_at[0] == t and I[I_ACTIVE, si, j] == 0
        overlay = after_fill and have_open and P.IB_OVR[si]
        if overlay:
            pre_acct = _acct_copy(St)
        if W.q_src[q] == 0:
            _fill_pending(P, St, W, t, si, j, W.q_px[q], W.q_kind[q], W.q_cls[q])
        else:
            if reentry and not (W.xgs[si, j] != 0 if live else _reentry_ok(P, St, si, j)):
                _fill_refuse(P, St, t, si, j, "reentry_guard_blocked")
                continue
            if not _universe_allows(P, t, si, j):
                _fill_refuse(P, St, t, si, j, "out_of_universe_at_fill")
                continue
            if I[I_ACTIVE, si, j] != 0 or I[I_PEND, si, j] != 0:
                continue
            if P.NONRT and (P.SS_FLAG[si] or P.SSF_FLAG[si]) and _setup_skip_at_fill(P, St, W, t, si, j):
                _fill_refuse(P, St, t, si, j, "setup_skip_at_fill")
                continue
            if P.ES_KIND[si] != 0 and _entry_skip(P, St, W, t, si, j, live):
                _fill_refuse(P, St, t, si, j, "entry_skip_at_fill")
                if St.TV_REASON.size:
                    St.TV_REASON[si, j] = float(NATIVE_ENTRY_SKIP_REASON)
                continue
            if P.ER and _er_blocked(P, St, t, j, P.SIDE[si], np.bool_(True)):
                if St.AI[AI_STATUS] != ST_OK:
                    return
                _er_refuse(P, St, t, si, j)
                continue
            if P.NONRT:
                _fill_scheduled_py(P, St, W, t, si, j, W.q_px[q], W.q_kind[q], W.q_cls[q])
            else:
                _fill_scheduled(P, St, W, t, si, j, W.q_px[q], W.q_kind[q], live, W.q_cls[q], cap_phase)
        if St.AI[AI_STATUS] != ST_OK:
            return
        if after_fill and I[I_ACTIVE, si, j] != 0:
            if overlay:
                # 8b B: the opening account with only this fill's own changes (driver _set_attached_levels)
                live_acct, view_acct = _acct_view(St, open_acct, pre_acct)
                _ib_set(P, St, W, t, np.int64(si), np.int64(j))
                _acct_restore(St, live_acct, view_acct)
            else:
                _ib_set(P, St, W, t, np.int64(si), np.int64(j))
            if St.AI[AI_STATUS] != ST_OK:
                return
    if opening:
        _ib_open(P, St, W, t)
        if St.AI[AI_STATUS] != ST_OK:
            return
    # 5. working orders for plans without a fill candidate, in plan order: with an
    # EntryScore the loop orders plans by descending score (ties in creation order),
    # which EntrySkip can observe through the pending count
    if P.ANY_ESC:
        for k in range(n_sched):
            si = W.order[k, 0]
            W.p_key[k] = -float(P.ESC_MAT[si][t, W.order[k, 1]]) if P.ESC_FLAG[si] else -0.0
        perm = np.argsort(W.p_key[:n_sched], kind="mergesort")
        for k in range(n_sched):
            W.p_perm[k] = perm[k]
    else:
        for k in range(n_sched):
            W.p_perm[k] = k
    for kk in range(n_sched):
        k = W.p_perm[kk]
        if W.p_has[k] or W.p_drop[k]:
            continue
        si = W.order[k, 0]
        j = W.order[k, 1]
        if reentry and not (W.xgs[si, j] != 0 if live else _reentry_ok(P, St, si, j)):
            _fill_refuse(P, St, t, si, j, "reentry_guard_blocked")
            continue
        if not _universe_allows(P, t, si, j):
            _fill_refuse(P, St, t, si, j, "out_of_universe_at_fill")
            continue
        if I[I_ACTIVE, si, j] != 0 or I[I_PEND, si, j] != 0:
            continue
        if P.NONRT and (P.SS_FLAG[si] or P.SSF_FLAG[si]) and _setup_skip_at_fill(P, St, W, t, si, j):
            _fill_refuse(P, St, t, si, j, "setup_skip_at_fill")
            continue
        if P.ES_KIND[si] != 0 and _entry_skip(P, St, W, t, si, j, live):
            _fill_refuse(P, St, t, si, j, "entry_skip_at_fill")
            if St.TV_REASON.size:
                St.TV_REASON[si, j] = float(NATIVE_ENTRY_SKIP_REASON)
            continue
        if np.isfinite(W.p_stop[k]) or np.isfinite(W.p_limit[k]):
            mode = P.ENTRY_TIME[si]
            if P.ALLOW_WO and (mode == ET_NONE or mode == ET_INTRADAY):
                if _create_pending(P, St, W, t, si, j, W.p_stop[k], W.p_limit[k],
                                   _lx_row(P, si, t, j),
                                   W.p_frozen[k], W.sched_prio[si, j]):
                    W.tc_dropped[0] = 1  # E3: its slot is free for this bar's ThisClose release pass
                continue
            W.tc_dropped[0] = 1  # a price order that can neither fill nor rest is gone: its slot is free too
        _fill_refuse(P, St, t, si, j, "unresolved_order_no_working_order"
            if np.isfinite(W.p_stop[k]) or np.isfinite(W.p_limit[k]) else "no_entry_price_available")


# ---------------------------------------------------------------------------
# The bar
# ---------------------------------------------------------------------------


@njit(cache=True)
def _audit(P, St, W, t, eq_close):
    """audit_accounting_identity: returns False when the loop would raise."""
    F = St.F
    I = St.I
    N = P.N
    sparse = P.PV_FINITE  # a zero share count then marks a signed zero (or NaN, stored 0.0)
    k = 0
    m_n = 0
    for i in range(P.S):
        inc = 0.0 if P.TRK[i] else 1.0  # the audit covers the account (trackers times zero)
        if sparse and P.TRK[i]:
            k += N
            continue
        for j in range(N):
            if sparse and F[F_SHARES, i, j] == 0.0:
                k += 1
                continue
            m = ((_eside(P, St, i, j) * F[F_SHARES, i, j]) * W.vclose[j]) * inc
            v = 0.0 if m != m else point_value_term(m, P.PV_BY_SYMBOL, j)
            if not sparse:
                W.marks[k] = v
            elif v != 0.0:
                W.sp_pos[m_n] = k
                W.marks[m_n] = v
                m_n += 1
            k += 1
    marks = (npsum_sparse(W.sp_pos, W.marks, m_n, k) if sparse else npsum(W.marks, k)) * P.PV
    realized = 0.0
    for i in range(P.S):
        v = (St.SF[SF_REALIZED, i] - St.SF[SF_CUM_COMM, i]) * (0.0 if P.TRK[i] else 1.0)
        W.row[i] = 0.0 if v != v else v
    realized = npsum(W.row, P.S) + St.A[A_EXO]
    k = 0
    m_n = 0
    for i in range(P.S):
        inc = 0.0 if P.TRK[i] else 1.0
        if sparse and P.TRK[i]:
            k += N
            continue
        for j in range(N):
            if sparse and (I[I_ACTIVE, i, j] == 0 or F[F_SHARES, i, j] == 0.0):
                k += 1  # times a zero: a signed zero, or NaN stored as 0.0
                continue
            v = ((((W.vclose[j] - F[F_FILL_EXEC, i, j]) * F[F_SHARES, i, j]) * _eside(P, St, i, j))
                 * float(I[I_ACTIVE, i, j])) * inc
            w = 0.0 if v != v else point_value_term(v, P.PV_BY_SYMBOL, j)
            if not sparse:
                W.marks[k] = w
            elif w != 0.0:
                W.sp_pos[m_n] = k
                W.marks[m_n] = w
                m_n += 1
            k += 1
    unrl = (npsum_sparse(W.sp_pos, W.marks, m_n, k) if sparse else npsum(W.marks, k)) * P.PV
    cash = St.A[A_CASH]
    if not (np.isfinite(cash) and np.isfinite(marks) and np.isfinite(eq_close)
            and np.isfinite(realized) and np.isfinite(unrl)):
        return False
    tol = 1e-6 * pymax(1.0, abs(eq_close))
    if abs((cash + marks) - eq_close) > tol:
        return False
    if P.INIT_COVERED:
        if abs(((P.SIDE2_INIT + realized) + unrl) - eq_close) > tol:
            return False
    elif St.AI[AI_SIDE2_WARNED] == 0:
        # side 2 degrades to the trivial form; the loop warns once (a Python UserWarning)
        St.AI[AI_SIDE2_WARNED] = 1
        _warn(St, np.int64(H_SIDE2_DEGRADED), -1, -1, t, 0.0)
    return True


@njit(cache=True)
def _alloc_value(P, si, comb, net):
    """_alloc_basis_values for one strategy: its basis (the account ``comb``, its own net
    equity ``net`` from its start, or that start) times its scale."""
    code = P.ALLOC_BASIS[si]
    if code == 1:
        v = comb
    elif code == 2:
        v = net + P.ALLOC_OFF[si]
    else:
        v = P.INIT[si] + P.ALLOC_OFF[si]
    return v * P.ALLOC_K[si]


@njit(cache=True)
def _orders_notional(P, St, px, bases):
    """alloc_minus_orders: each strategy's base less its working orders' notional at ``px``;
    returns the real strategies' total (the account base's deduction)."""
    tot = 0.0
    for si in range(P.S):
        pn = 0.0
        for j in range(P.N):
            if St.I[I_PEND, si, j] != 0:
                pn += (abs(St.F[F_P_SHARES, si, j]) * px[j]) * _pv(P, j)
        bases[si] = bases[si] - pn
        if not P.TRK[si]:  # E.4: tracker orders stay off the account base
            tot += pn
    return tot


@njit(cache=True)
def _open_context(P, St, W, t, first, runtime_net_previous):
    """P13-P15: open equity, strategy equity bases, core PnL (first pass only),
    allocation bases, eq_mtm, open long/short values and the P15 exposures; under
    capital sizing also the entry budget and the ruin block, and effective bases."""
    A = St.A
    eq_open = _account_equity(P, St, W, W.vopen)
    if not np.isfinite(eq_open):
        eq_open = A[A_CASH]
    A[A_EQ_OPEN] = eq_open
    if P.CAP:
        _ruin_check(P, St, t, eq_open)
    _strategy_equity(P, St, W, W.vopen, W.eqs, W.pnls)
    if P.CAP:
        A[A_BUDGET] = _eff_cap(P, eq_open)
        _eff_cap_strat(P, W, W.eqs, St.SF[SF_BUDGET])
    # alloc_base_mode "cash": real strategies split cash among themselves, as without
    # trackers; a tracker keeps cash / S
    n_real = P.S
    if P.HAS_TRK:
        n_real = 0
        for si in range(P.S):
            if not P.TRK[si]:
                n_real += 1
    # S5-1: outside cash mode the allocation (RealTest S.Alloc) is the previous bar's close
    for si in range(P.S):
        St.SF[SF_EQ_BASE, si] = (
            (St.SF[SF_CASH, si] if not P.SHARED and not P.TRK[si]  # CASH-5: own bucket
             else A[A_CASH] / float(P.S if P.TRK[si] else n_real)) if P.BASE_CASH and not P.ALLOC_PREV
            else St.SF[SF_PREV_CLOSE_EQ, si]
        )
    if first:
        for si in range(P.S):
            St.SF[SF_PNL_OPEN, si] = W.pnls[si]
        m = 0
        for si in range(P.S):
            if not P.CORE_EXCL[si]:
                v = W.pnls[si]
                W.row[m] = 0.0 if v != v else v
                m += 1
        A[A_CORE_PNL] = npsum(W.row, m)
    A[A_EQ_BASE] = A[A_CASH] if P.BASE_CASH and not P.ALLOC_PREV else A[A_PREV_CLOSE_EQ]
    # A3: the decision-time caps divide by the decision close's equity (the open equity on the first bar),
    # plus what exit_before_alloc's early exits changed
    if first:
        W.a3[1] = 0.0
    eq_mtm = (A[A_PREV_CLOSE_EQ] if t > P.START else eq_open) + W.a3[1]
    if not np.isfinite(eq_mtm):
        eq_mtm = A[A_CASH]
    if P.CAP:
        A[A_EQ_BASE] = _eff_cap(P, A[A_EQ_BASE])
        _eff_cap_strat(P, W, St.SF[SF_EQ_BASE], St.SF[SF_EQ_BASE])
        eq_mtm = _eff_cap(P, eq_mtm)
    if P.AMO:  # D.4 alloc_minus_orders: the working orders' notional at the open off the bases
        A[A_EQ_BASE] = A[A_EQ_BASE] - _orders_notional(P, St, W.vopen, St.SF[SF_EQ_BASE])
    St.AI[AI_EQ_ZERO] = 1 if eq_mtm == 0.0 else 0
    if eq_mtm == 0.0:
        eq_mtm = 1.0
    A[A_EQ_MTM] = eq_mtm
    A[A_SS_EQ_MTM] = eq_mtm
    A[A_SS_EQ_BASE] = A[A_EQ_BASE]
    for si in range(P.S):
        St.SF[SF_SS_EQ_BASE, si] = St.SF[SF_EQ_BASE, si]
    if P.SS_PREV:
        pc = A[A_PREV_CLOSE_EQ]
        if np.isfinite(pc) and pc != 0.0:
            A[A_SS_EQ_BASE] = _eff_cap(P, pc) if P.CAP else pc
            A[A_SS_EQ_MTM] = A[A_SS_EQ_BASE]
        for si in range(P.S):
            St.SF[SF_SS_EQ_BASE, si] = St.SF[SF_PREV_CLOSE_EQ, si]
        if P.CAP:
            _eff_cap_strat(P, W, St.SF[SF_SS_EQ_BASE], St.SF[SF_SS_EQ_BASE])
        if A[A_SS_EQ_MTM] == 0.0:
            A[A_SS_EQ_MTM] = 1.0
    if P.HAS_ALLOC:  # S.Alloc of the allocation-basis strategies at the previous close
        for si in range(P.S):
            if P.ALLOC_BASIS[si] != 0:
                v = _alloc_value(P, si, A[A_EQ_BASE], runtime_net_previous[si])
                St.SF[SF_EQ_BASE, si] = v
                St.SF[SF_SS_EQ_BASE, si] = v
    lv, sv = _long_short(P, St, W, W.vexp, np.bool_(False))  # the effective sides (TGT-13), decision-close marks
    A[A_LONG_OPEN] = lv
    A[A_SHORT_OPEN] = sv
    # A3: buying power keeps the open marks: the held longs' open less decision-close value
    W.a3[0] = 0.0
    W.a3[2:] = 0.0
    if (P.CAP or P.LEV) and t > P.START:
        lvo, _ = _long_short(P, St, W, W.vopen, np.bool_(False))
        W.a3[0] = lvo - lv
    if P.NEED_IB_CTX:
        # R4 / Wave Q2: a resting stop's formula reads the opening exposures: open marks over the open equity
        lvo, svo = _long_short(P, St, W, W.vopen, np.bool_(False))
        eqo = _eff_cap(P, eq_open) if P.CAP else eq_open
        if eqo == 0.0:
            eqo = 1.0
        A[A_IB_NE] = (lvo + svo) / eqo
        A[A_IB_LE] = lvo / eqo
        A[A_IB_SE] = svo / eqo
        A[A_IB_GE] = (lvo - svo) / eqo
    # P15 exposures: fills read them until the next bar's P15 (next-open exits included)
    A[A_NE_OPEN] = (lv + sv) / eq_mtm
    A[A_LE_OPEN] = lv / eq_mtm
    A[A_SE_OPEN] = sv / eq_mtm
    A[A_GE_OPEN] = (lv - sv) / eq_mtm


@njit(cache=True)
def _close_exits(P, St, W, t):
    """_eval_close_target_exits: ExitRule, ExitLimit and ExitStop at this_close or
    next_close, judged and filled at the raw close (stop over limit over market), with
    the close context, bars held as of the bar and live watermarks."""
    I = St.I
    F = St.F
    N = P.N
    for si in range(P.S):
        rm = P.XRULE_T[si]
        sm = P.XSTOP_T[si]
        lm = P.XLIMIT_T[si]
        rule_on = rm == ET_THIS_CLOSE or rm == ET_NEXT_CLOSE
        stop_on = sm == ET_THIS_CLOSE or sm == ET_NEXT_CLOSE
        limit_on = lm == ET_THIS_CLOSE or lm == ET_NEXT_CLOSE
        if not (rule_on or stop_on or limit_on):
            continue
        side = P.SIDE[si]
        count = 0
        for j in range(N):
            if I[I_ACTIVE, si, j] != 0:
                W.act[count] = j
                count += 1
        W.open_pos[si] = count
        pend = 0
        for j in range(N):
            pend += I[I_PEND, si, j]
        W.open_pend[si] = pend
        # A coarse clock's period end (-1 elsewhere) and that period's first row.
        pcs = P.PCS[si][t, 0] if P.HAS_PCS[si] else -1
        for k in range(count):
            j = W.act[k]
            if I[I_ACTIVE, si, j] == 0:
                continue
            c = float(P.PXC1[t, j])
            avail = np.isfinite(c)
            # The symbol's last close in the period (RealTest jobs 1cd7de82, a222bfd8).
            pc = np.nan
            if pcs >= 0 and not (P.MALFORMED.size and P.MALFORMED[t, j]):
                r = t
                while r >= pcs:
                    if np.isfinite(P.PXC1[r, j]):
                        pc = float(P.PXC1[r, j])
                        break
                    r -= 1
            if not avail and np.isfinite(pc) and P.TGT_WEEKLY_CLOSE[si]:
                # Weekly close levels qualify the last close in this week.
                c = pc
                avail = True
            if rm == ET_NEXT_CLOSE and I[I_P_EXIT, si, j] != 0:
                # a queued next_close rule exit fills at the next available close; on a
                # coarse clock at the next period end where the symbol has a bar.
                if pymax(0.0, pymin(1.0, F[F_PX_QPCT, si, j])) <= 0.0:  # closes nothing: done
                    I[I_P_EXIT, si, j] = 0
                    F[F_PX_QPCT, si, j] = 1.0
                    continue
                if P.HAS_PCS[si]:
                    if not np.isfinite(pc):
                        continue
                elif not avail:
                    continue
                if _close(P, St, W, t, si, j, c if avail else pc, np.int64(KIND_MARKET), np.bool_(True),
                          F[F_PX_QPCT, si, j], np.bool_(False)):
                    I[I_P_EXIT, si, j] = 0
                    F[F_PX_QPCT, si, j] = 1.0
                    if I[I_ACTIVE, si, j] == 0:
                        W.open_pos[si] -= 1
                if St.AI[AI_STATUS] != ST_OK:
                    return
                continue
            if not avail and rm != ET_NEXT_CLOSE and not np.isfinite(pc):
                continue
            # next_close rule and levels read the strategy's clock map (-1: not due)
            nfb = P.NC_SRC[si][t, j] if P.HAS_NC_SRC[si] else t - 1
            rfb = -1
            if rm == ET_THIS_CLOSE:
                rfb = t
            elif rm == ET_NEXT_CLOSE:
                rfb = nfb
            sfb = t if sm == ET_THIS_CLOSE else nfb
            lfb = t if lm == ET_THIS_CLOSE else nfb
            bh = _bars_held_asof(P, St, t, si, j, 1)
            fill_exec = F[F_FILL_EXEC, si, j]
            fe = fill_exec if (P.FILL_PRE_FEE and np.isfinite(fill_exec)) else F[F_FILL, si, j]
            hit = rule_on and _exit_rule_hit(P, St, W, t, si, j, rfb, bh, np.bool_(True))
            if not avail and np.isfinite(pc):
                # The symbol lacks the period's last bar; the rule exit (not the levels)
                # fills now at its last close there
                if St.AI[AI_STATUS] != ST_OK:
                    return
                if hit:
                    q = _exit_qty(P, St, W, t, si, j, np.int64(KIND_MARKET), rfb, bh, fe, np.bool_(False),
                                  W.open_pos[si], pend, _strat_cash(P, St, si))
                    if St.AI[AI_STATUS] != ST_OK:
                        return
                    _close(P, St, W, t, si, j, pc, np.int64(KIND_MARKET), np.bool_(True), q, np.bool_(False))
                    if St.AI[AI_STATUS] != ST_OK:
                        return
                    if I[I_ACTIVE, si, j] == 0:
                        W.open_pos[si] -= 1
                continue
            if not avail:
                # a missing close queues the next_close rule exit instead of dropping it
                if St.AI[AI_STATUS] != ST_OK:
                    return
                if hit:
                    F[F_PX_QPCT, si, j] = _exit_qty(P, St, W, t, si, j, np.int64(KIND_MARKET), rfb, bh, fe,
                                                    np.bool_(False), W.open_pos[si], pend, _strat_cash(P, St, si))
                    if F[F_PX_QPCT, si, j] > 0.0:
                        I[I_P_EXIT, si, j] = 1
                    else:  # a zero fraction closes nothing: nothing waits, the rule decides again (H-72)
                        F[F_PX_QPCT, si, j] = 1.0
                    if St.AI[AI_STATUS] != ST_OK:
                        return
                continue
            lq = False
            sq = False
            if limit_on and lfb >= 0 and (not P.TGT_WEEKLY_CLOSE[si] or _decision_due(P, si, t, j)):
                lpx = _exit_level(P, St, W, t, si, j, np.bool_(False), lfb, bh, fe, W.open_pos[si], pend,
                                  np.bool_(False), _strat_cash(P, St, si))
                lq = np.isfinite(lpx) and (not P.TGT_WEEKLY_CLOSE[si] or lpx > 0.0) and ((c >= lpx) if side > 0 else (c <= lpx))
            if stop_on and sfb >= 0 and (not P.TGT_WEEKLY_CLOSE[si] or _decision_due(P, si, t, j)):
                spx = _exit_level(P, St, W, t, si, j, np.bool_(True), sfb, bh, fe, W.open_pos[si], pend,
                                  np.bool_(False), _strat_cash(P, St, si))
                sq = np.isfinite(spx) and (not P.TGT_WEEKLY_CLOSE[si] or spx > 0.0) and ((c <= spx) if side > 0 else (c >= spx))
            if St.AI[AI_STATUS] != ST_OK:
                return
            kind = KIND_STOP if sq else (KIND_LIMIT if lq else (KIND_MARKET if hit else KIND_NONE))
            if kind == KIND_NONE:
                continue
            fbk = sfb if kind == KIND_STOP else (lfb if kind == KIND_LIMIT else rfb)
            q = _exit_qty(P, St, W, t, si, j, np.int64(kind), fbk, bh, fe, np.bool_(False),
                          W.open_pos[si], pend, _strat_cash(P, St, si))
            # Native close-qualified levels use generic Slippage, not their intraday slot.
            route = -2 if kind == KIND_STOP or kind == KIND_LIMIT else 1
            _close(P, St, W, t, si, j, c, np.int64(kind), np.bool_(True), q, np.bool_(False), route)
            if St.AI[AI_STATUS] != ST_OK:
                return
            if I[I_ACTIVE, si, j] == 0:
                W.open_pos[si] -= 1


@njit(cache=True)
def _defer_split(P, W, n_sched, b):
    """Move the ThisClose and NextClose cells of W.order[:n_sched] into batch ``b`` (creation order
    kept) and out of W.sched, so the now-pass finalize skips them; returns the rest.
    The batch keeps the pass's counts for runtime quantities."""
    for si in range(P.S):
        W.dc_cnt[b, 0, si] = W.cnt[0, si]
        W.dc_cnt[b, 1, si] = W.cnt[1, si]
    m = W.dc_n[b]
    kept = 0
    for k in range(n_sched):
        si = W.order[k, 0]
        j = W.order[k, 1]
        if P.ENTRY_TIME[si] == ET_THIS_CLOSE or P.ENTRY_TIME[si] == ET_NEXT_CLOSE:
            W.dc_si[b, m] = si
            W.dc_j[b, m] = j
            W.dc_sh[b, m] = W.sched_sh[si, j]
            W.dc_prio[b, m] = W.sched_prio[si, j]
            m += 1
            W.dc_union[si, j] = True
            W.sched[si, j] = False
        else:
            W.order[kept, 0] = si
            W.order[kept, 1] = j
            kept += 1
    W.dc_n[b] = m
    return kept


@njit(cache=True)
def _drop_union(W, n_sched):
    """Re-entry: drop cells the main pass already deferred (their re-entry cap
    reservation stays until the next bar's recompute, as in the loop)."""
    kept = 0
    for k in range(n_sched):
        si = W.order[k, 0]
        j = W.order[k, 1]
        if W.dc_union[si, j]:
            W.sched[si, j] = False
            continue
        W.order[kept, 0] = si
        W.order[kept, 1] = j
        kept += 1
    return kept


# ---------------------------------------------------------------------------
# Target mode (position_mode="target"): driver._process_target_boundary and
# _process_target_liquidation, target_state.apply_target_fill
# ---------------------------------------------------------------------------


@njit(cache=True)
def _tgt_seq(St):
    """The next dict insertion rank (prior_targets, working_orders, lots)."""
    k = St.AI[AI_TSEQ]
    St.AI[AI_TSEQ] = k + 1
    return k


@njit(cache=True)
def _tgt_work_set(St, si, j, v):
    """working_orders[(si, j)] = v: a new key goes last, an existing one keeps its place."""
    if St.I[I_TWORK_SEQ, si, j] < 0:
        St.I[I_TWORK_SEQ, si, j] = _tgt_seq(St)
    St.F[F_TWORK, si, j] = v


@njit(cache=True)
def _tgt_work_pop(St, si, j):
    St.I[I_TWORK_SEQ, si, j] = -1
    St.F[F_TWORK, si, j] = 0.0


@njit(cache=True)
def _tgt_lot_new(St):
    k = St.AI[AI_LOT_FREE]
    if k >= 0:
        St.AI[AI_LOT_FREE] = int(St.LOT[k, LT_NEXT])
    else:
        k = St.AI[AI_LOT_TOP]
        St.AI[AI_LOT_TOP] = k + 1
    St.AI[AI_LOT_LIVE] += 1
    St.LOT[k, LT_NEXT] = -1.0
    return k


@njit(cache=True)
def _tgt_lot_free(St, k):
    St.LOT[k, LT_NEXT] = float(St.AI[AI_LOT_FREE])
    St.AI[AI_LOT_FREE] = k
    St.AI[AI_LOT_LIVE] -= 1


@njit(cache=True)
def _tgt_fill(P, St, W, t, si, j, q, fpx, xpx, comm, participant):
    """apply_target_fill: close FIFO lots against an opposing fill (one episode per piece),
    open a lot with the rest, then the canonical position (shares, lot-weighted prices by
    CPython sum(), the slot's side) and, for account participants, cash. W.tg_tfr gets
    (closed, opened, realized, principal, fee). False when the loop raises (ValueError on a
    bad input, AssertionError when the lots do not reconcile: the kernel stops)."""
    I = St.I
    F = St.F
    LOT = St.LOT
    pv = P.PV
    if not (np.isfinite(q) and np.isfinite(fpx) and np.isfinite(xpx) and np.isfinite(comm)) \
            or q == 0.0 or fpx <= 0.0 or xpx <= 0.0:
        _fail(St, t, np.int64(ST_VALUE_ERROR), np.int64(0))
        return False
    fs = 1 if q > 0.0 else -1
    fq = abs(q)
    cs = I[I_TSIDE, si, j]
    cq = F[F_SHARES, si, j] if I[I_ACTIVE, si, j] != 0 else 0.0
    close_q = pymin(cq, fq) if (cq > 0.0 and fs != cs) else 0.0
    open_q = fq - close_q
    close_fee = (comm * close_q) / fq
    open_fee = comm - close_fee
    realized = 0.0
    if close_q < cq or close_q == 0.0:
        # Check carried detail before mutation; full closes keep E10's dust gate.
        total = 0.0
        compensation = 0.0
        k = I[I_LOT_HEAD, si, j]
        while k >= 0:
            lq = LOT[k, LT_Q]
            u = total + lq
            compensation += ((total - u) + lq) if abs(total) >= abs(lq) else ((lq - u) + total)
            total = u
            k = int(LOT[k, LT_NEXT])
        if compensation != 0.0 and np.isfinite(compensation):
            total += compensation
        if not abs(total - cq) <= 1e-10:
            _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_TARGET_LOTS))
            return False
    if I[I_LOT_SEQ, si, j] < 0:  # lots.setdefault(key, [])
        I[I_LOT_SEQ, si, j] = _tgt_seq(St)
    if close_q > 0.0:
        full_close = close_q == cq
        remaining = close_q
        lot_scale = 0.0
        while remaining > 1e-12 or (full_close and I[I_LOT_HEAD, si, j] >= 0):
            k = I[I_LOT_HEAD, si, j]
            if k < 0:
                _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_TARGET_LOTS))
                return False
            lq = LOT[k, LT_Q]
            lot_scale = max(lot_scale, lq)
            taken = pymin(lq, remaining)
            if full_close:
                taken = lq
                if int(LOT[k, LT_NEXT]) < 0:
                    # Same 1e-12 relative largest-lot tolerance as the loop;
                    # subtraction dust belongs to the final closing episode.
                    tolerance = 1e-12 * lot_scale
                    if abs(lq - remaining) > tolerance:
                        _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_TARGET_LOTS))
                        return False
                    taken = max(0.0, remaining)
            entry_fee = LOT[k, LT_COMM] if full_close else (LOT[k, LT_COMM] * taken) / lq
            exit_fee = (close_fee * taken) / close_q
            dividend = LOT[k, LT_DIV] if full_close else (LOT[k, LT_DIV] * taken) / lq
            gross = ((LOT[k, LT_SIDE] * taken) * (xpx - LOT[k, LT_XPX])) * _pv(P, j)
            e = St.AI[AI_NTE]
            if e >= St.TE.shape[0]:
                _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_WARN_FULL))
                return False
            St.TE[e, EP_SI] = si
            St.TE[e, EP_J] = j
            St.TE[e, EP_SIDE] = LOT[k, LT_SIDE]
            St.TE[e, EP_Q] = taken
            St.TE[e, EP_EPX] = LOT[k, LT_XPX]
            St.TE[e, EP_XPX] = xpx
            St.TE[e, EP_OBAR] = LOT[k, LT_BAR]
            St.TE[e, EP_CBAR] = t
            St.TE[e, EP_GROSS] = gross
            if P.PNL:
                St.PI[si, 0 if LOT[k, LT_SIDE] > 0 else 1] += gross
                if not P.TRK[si]:
                    St.SYM_INCOME[j] += gross
            St.TE[e, EP_ECOMM] = entry_fee
            St.TE[e, EP_XCOMM] = exit_fee
            St.TE[e, EP_DIV] = dividend
            St.AI[AI_NTE] = e + 1
            realized += gross
            remaining -= taken
            if full_close or taken >= lq - 1e-12:
                nxt = int(LOT[k, LT_NEXT])
                I[I_LOT_HEAD, si, j] = nxt
                if nxt < 0:
                    I[I_LOT_TAIL, si, j] = -1
                I[I_LOT_N, si, j] -= 1
                _tgt_lot_free(St, k)
            else:
                LOT[k, LT_Q] = lq - taken
                LOT[k, LT_COMM] = LOT[k, LT_COMM] - entry_fee
                LOT[k, LT_DIV] = LOT[k, LT_DIV] - dividend
    if P.PNL:
        if close_q > 0.0:
            fee_part = ((-comm) * close_q) / fq
            St.PI[si, 0 if cs > 0 else 1] += fee_part
            if not P.TRK[si]:
                St.SYM_INCOME[j] += fee_part
        if open_q > 0.0:
            fee_part = ((-comm) * open_q) / fq
            St.PI[si, 0 if fs > 0 else 1] += fee_part
            if not P.TRK[si]:
                St.SYM_INCOME[j] += fee_part
    remaining_old = cq - close_q
    if open_q > 0.0:
        k = _tgt_lot_new(St)
        LOT[k, LT_SIDE] = fs
        LOT[k, LT_Q] = open_q
        LOT[k, LT_FPX] = fpx
        LOT[k, LT_XPX] = xpx
        LOT[k, LT_BAR] = t
        LOT[k, LT_COMM] = open_fee
        LOT[k, LT_DIV] = 0.0
        tail = I[I_LOT_TAIL, si, j]
        if tail >= 0:
            LOT[tail, LT_NEXT] = k
        else:
            I[I_LOT_HEAD, si, j] = k
        I[I_LOT_TAIL, si, j] = k
        I[I_LOT_N, si, j] += 1
    new_q = remaining_old + open_q
    if new_q <= 1e-12:
        I[I_ACTIVE, si, j] = 0
        F[F_SHARES, si, j] = 0.0
        F[F_FILL, si, j] = NAN
        F[F_FILL_EXEC, si, j] = NAN
        # TGT-16: a reopened slot starts its since-entry watermarks afresh
        F[F_HI, si, j] = NAN
        F[F_LO, si, j] = NAN
        F[F_CHI, si, j] = NAN
        F[F_CLO, si, j] = NAN
        I[I_TSIDE, si, j] = 0
        k = I[I_LOT_HEAD, si, j]
        while k >= 0:
            nxt = int(LOT[k, LT_NEXT])
            _tgt_lot_free(St, k)
            k = nxt
        I[I_LOT_HEAD, si, j] = -1
        I[I_LOT_TAIL, si, j] = -1
        I[I_LOT_N, si, j] = 0
        I[I_LOT_SEQ, si, j] = -1
    else:
        new_side = cs if remaining_old > 0.0 else fs
        # CPython sum() of the lots' quantities and quantity-weighted prices, in FIFO order
        s0 = 0.0
        c0 = 0.0
        s1 = 0.0
        c1 = 0.0
        s2 = 0.0
        c2 = 0.0
        first = True
        k = I[I_LOT_HEAD, si, j]
        while k >= 0:
            if LOT[k, LT_SIDE] != new_side:
                _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_TARGET_LOTS))
                return False
            lq = LOT[k, LT_Q]
            x0 = lq
            x1 = lq * LOT[k, LT_FPX]
            x2 = lq * LOT[k, LT_XPX]
            if first:
                s0 = 0.0 + x0
                s1 = 0.0 + x1
                s2 = 0.0 + x2
                first = False
            else:
                u = s0 + x0
                c0 += ((s0 - u) + x0) if abs(s0) >= abs(x0) else ((x0 - u) + s0)
                s0 = u
                u = s1 + x1
                c1 += ((s1 - u) + x1) if abs(s1) >= abs(x1) else ((x1 - u) + s1)
                s1 = u
                u = s2 + x2
                c2 += ((s2 - u) + x2) if abs(s2) >= abs(x2) else ((x2 - u) + s2)
                s2 = u
            k = int(LOT[k, LT_NEXT])
        if c0 != 0.0 and np.isfinite(c0):
            s0 = s0 + c0
        if c1 != 0.0 and np.isfinite(c1):
            s1 = s1 + c1
        if c2 != 0.0 and np.isfinite(c2):
            s2 = s2 + c2
        I[I_ACTIVE, si, j] = 1
        # Match the loop: one compensated quantity for shares and price bases.
        F[F_SHARES, si, j] = s0
        F[F_FILL, si, j] = s1 / s0
        F[F_FILL_EXEC, si, j] = s2 / s0
        I[I_TSIDE, si, j] = new_side
    principal = ((-q) * xpx) * _pv(P, j)
    fee = -comm
    if participant:
        St.A[A_CASH] = (St.A[A_CASH] + principal) + fee
        if not P.SHARED:
            St.SF[SF_CASH, si] = (St.SF[SF_CASH, si] + principal) + fee
    W.tg_tfr[0] = close_q
    W.tg_tfr[1] = open_q
    W.tg_tfr[2] = realized
    W.tg_tfr[3] = principal
    W.tg_tfr[4] = fee
    return True


@njit(cache=True)
def _tgt_accounting(P, St, W, t, si, j):
    """_record_target_fill_accounting: the strategy's realized PnL and commissions (trackers
    too), the account's ledger events (principal, fee, realized PnL) for participants."""
    realized = W.tg_tfr[2]
    fee = W.tg_tfr[4]
    St.SF[SF_REALIZED, si] += realized
    St.SF[SF_CUM_COMM, si] -= fee
    if P.TRK[si] or not (P.LEDGER or P.PNL):
        return
    _ledger(P, St, t, LEDGER_PRINCIPAL, W.tg_tfr[3], 0.0, 0.0, si, j)
    if fee != 0.0:
        _ledger(P, St, t, LEDGER_FEE, fee, fee, 0.0, si, j)
    if realized != 0.0:
        _ledger(P, St, t, LEDGER_PNL, 0.0, realized, 0.0, si, j)


@njit(cache=True)
def _tgt_commission(P, St, t, si, j, sh, px, exiting, sl=0.0):
    """_commission_for one target fill (BarsHeld of an exit from its entry bar)."""
    if not P.FEE_COMMISSION:
        return 0.0
    bh = _bars_held_asof(P, St, t, si, j) if (exiting and St.I[I_ENTRY_BAR, si, j] >= 0) else 0
    return _fill_commission(P, St, t, si, j, sh, px, exiting, bh, t, sl)


@njit(cache=True)
def _tgt_fill_row(St, t, kind, dec, adj, si, j, q, fpx, xpx, comm, req, rem, W, ncomp, xkind):
    k = St.AI[AI_NTF]
    if k >= St.TF.shape[0]:
        _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_WARN_FULL))
        return
    TF = St.TF
    TF[k, TF_KIND] = kind
    TF[k, TF_DEC] = dec
    TF[k, TF_ADJ] = adj
    TF[k, TF_SI] = si
    TF[k, TF_J] = j
    TF[k, TF_BAR] = t
    TF[k, TF_Q] = q
    TF[k, TF_FPX] = fpx
    TF[k, TF_XPX] = xpx
    TF[k, TF_COMM] = comm
    TF[k, TF_REQ] = req
    TF[k, TF_REM] = rem
    TF[k, TF_CLOSED] = W.tg_tfr[0] if kind != TFK_EXT else 0.0
    TF[k, TF_OPENED] = W.tg_tfr[1] if kind != TFK_EXT else 0.0
    TF[k, TF_REAL] = W.tg_tfr[2] if kind != TFK_EXT else 0.0
    TF[k, TF_NCOMP] = ncomp
    TF[k, TF_XKIND] = xkind
    St.AI[AI_NTF] = k + 1


@njit(cache=True)
def _tgt_liquidate(P, St, W, t, si, j, raw, kind):
    """_process_target_liquidation: sell the whole slot at ``raw`` (an exit's price and
    commission, no volume gate or event-realism block), a fill record, the accounting, and
    the slot's entry bookkeeping reset."""
    side = St.I[I_TSIDE, si, j]
    qty = St.F[F_SHARES, si, j]
    if side == 0 or qty <= 0.0:
        return
    signed = (-float(side)) * qty
    ex = _exec_price(P, St, t, si, j, raw, side, np.bool_(False), kind, 0, St.F[F_FILL, si, j], qty)
    if St.AI[AI_STATUS] != ST_OK:
        return
    comm = _tgt_commission(P, St, t, si, j, qty, ex, np.bool_(True), _sl_kind(kind))
    if St.AI[AI_STATUS] != ST_OK:
        return
    fpx = raw if P.FILL_PRE_FEE else ex
    if not _tgt_fill(P, St, W, t, si, j, signed, fpx, ex, comm, not P.TRK[si]):
        return
    _tgt_fill_row(St, t, TFK_LIQ, -1, -1, si, j, signed, fpx, ex, comm, signed, 0.0, W, 0, kind)
    _tgt_accounting(P, St, W, t, si, j)
    St.I[I_ENTRY_BAR, si, j] = -1
    St.I[I_BARS_HELD, si, j] = 0
    St.F[F_ENTRY_QTY, si, j] = 0.0
    St.I[I_EXITED, si, j] = 1
    if not P.TRK[si]:
        St.X_ANY[j] = 1


@njit(cache=True)
def _tgt_cap_reason(P, St, W, j, cur, delta, raw, capital, pq, pcash, defer_value_caps=False):
    """_target_account_cap_reason for the account's exposure-increasing net leg at the raw
    prices: exposure caps (weights of the planning capital), invested caps, the free-cash
    floor on buys. Returns an XR_NAMES index."""
    if defer_value_caps:
        return 0
    proj = cur + delta
    if proj == 0.0 or (cur * proj > 0.0 and abs(proj) <= abs(cur)):
        return 0
    pv = P.PV
    for k in range(P.N):
        v = ((proj if k == j else pq[k]) * raw[k]) * _pv(P, k)
        W.tg_vl[k] = v if v >= 0.0 else 0.0  # np.maximum(v, 0.0), NaN dropped by nansum
        W.tg_vs[k] = -v if -v >= 0.0 else 0.0
    long_v = npsum(W.tg_vl, P.N)
    short_abs = npsum(W.tg_vs, P.N)
    cap_long, cap_short, min_net, max_net, cap_gross = (
        P.CAP_LONG, P.CAP_SHORT, P.MIN_NET, P.MAX_NET, P.CAP_GROSS)
    if P.WEIGHT:
        e = capital if (np.isfinite(capital) and capital != 0.0) else 1.0
        cap_long, cap_short, min_net, max_net, cap_gross = (
            cap_long * e, cap_short * e, min_net * e, max_net * e, cap_gross * e)
    short_v = -short_abs
    if ((np.isfinite(cap_long) and cap_breached_above(long_v, cap_long))
            or (np.isfinite(cap_short) and cap_breached_above(-short_v, cap_short))
            or (np.isfinite(min_net) and delta * raw[j] < 0.0 and cap_breached_below(long_v + short_v, min_net))
            or (np.isfinite(max_net) and delta * raw[j] > 0.0 and cap_breached_above(long_v + short_v, max_net))
            or (np.isfinite(cap_gross) and cap_breached_above(long_v - short_v, cap_gross))):
        return 1
    if np.isfinite(P.MAX_INV) and cap_breached_above(long_v + short_abs, P.MAX_INV):
        return 2
    if np.isfinite(P.MAX_LINV) and cap_breached_above(long_v, P.MAX_LINV):
        return 3
    if np.isfinite(P.MAX_SINV) and cap_breached_above(short_abs, P.MAX_SINV):
        return 4
    # Cash is checked for the complete boundary at quoted fill prices.
    return 0


@njit(cache=True)
def _tgt_fill_reason(P, St, W, ne, ea, ef, held, val, nb, reduced_net, reduced_fills,
                     reduced_equity, opening_strategies, check_minimum=False):
    """The full quoted boundary's upper caps and cash, shared with loop math."""
    net, execution, commission = W.tg_enet, W.tg_ex, W.tg_ecomm
    equity = target_fill_equity(St.A[A_CASH], held, net, val, execution, commission, (P.PV, P.PV_BY_SYMBOL))
    before_equity = reduced_equity
    al = ash = bl = bs = 0.0
    marks = val.copy()
    for j in range(P.N):
        if net[j] != 0.0:
            marks[j] = execution[j]
        old = ((held[j] + reduced_net[j]) * marks[j]) * _pv(P, j)
        new = ((held[j] + net[j]) * marks[j]) * _pv(P, j)
        if np.isfinite(old):
            bl += pymax(old, 0.0)
            bs += pymax(-old, 0.0)
        if np.isfinite(new):
            al += pymax(new, 0.0)
            ash += pymax(-new, 0.0)
    caps = np.array([P.CAP_LONG, P.CAP_SHORT, P.CAP_GROSS, P.MAX_NET, P.MAX_INV, P.MAX_LINV, P.MAX_SINV])
    reason = target_value_cap_reason(al, ash, bl, bs, equity, before_equity, caps, P.WEIGHT)
    if reason > 0:
        return reason
    if np.isfinite(P.SYMCAP):
        for j in range(P.N):
            old = abs(((held[j] + reduced_net[j]) * marks[j]) * _pv(P, j))
            new = abs(((held[j] + net[j]) * marks[j]) * _pv(P, j))
            limit = pymax(equity, 0.0) * P.SYMCAP
            prior_limit = pymax(before_equity, 0.0) * P.SYMCAP
            if new > limit + pymax(0.0, old - prior_limit) + 1e-8:
                return 11
    account_before_net = bl - bs
    if P.CAP_ON:
        for b in range(nb):
            si = W.tg_b[b]
            if not opening_strategies[si]:
                continue
            base = _sg_base(P, St, si, equity)
            old_base = _sg_base(P, St, si, before_equity)
            for g in range(P.G):
                if not P.CAP_MEM[g, si]:
                    continue
                gl = gs = bl = bs = 0.0
                for owner in range(P.S):
                    if not P.CAP_MEM[g, owner]:
                        continue
                    pending = 0.0
                    for j in range(P.N):
                        ps = St.F[F_P_SHARES, owner, j]
                        if St.I[I_PEND, owner, j] != 0 and np.isfinite(ps):
                            value = (abs(ps) * val[j]) * _pv(P, j)
                            if np.isfinite(value):
                                pending += value
                    if P.SIDE[owner] > 0:
                        gl += pending
                        bl += pending
                    else:
                        gs += pending
                        bs += pending
                    for j in range(P.N):
                        q = float(_eside(P, St, owner, j)) * St.F[F_SHARES, owner, j]
                        delta = 0.0
                        reduced_delta = 0.0
                        for e in range(ne):
                            if ea[e, 0] == owner and ea[e, 1] == j:
                                delta = ef[e, 2]
                                reduced_delta = reduced_fills[e]
                                break
                        old = ((q + reduced_delta) * marks[j]) * _pv(P, j)
                        new = ((q + delta) * marks[j]) * _pv(P, j)
                        if np.isfinite(old):
                            bl += pymax(old, 0.0)
                            bs += pymax(-old, 0.0)
                        if np.isfinite(new):
                            gl += pymax(new, 0.0)
                            gs += pymax(-new, 0.0)
                cv = P.CAP_VAL[g]
                caps = np.array([cv[5], cv[6], cv[9], cv[8], cv[2], cv[3], cv[4]])
                reason = target_value_cap_reason(gl, gs, bl, bs, base, old_base, caps, True)
                if reason > 0:
                    return 12 if reason == 7 else 13 if reason == 8 else reason
                if target_net_floor_breached(gl - gs, base, bl - bs, old_base,
                        cv[7], True, check_minimum):
                    return 14
    if np.any(opening_strategies) and target_net_floor_breached(al - ash, equity,
            account_before_net, before_equity, P.MIN_NET, P.WEIGHT, check_minimum):
        return 14
    leverage = P.MAXLEV if P.LEV else 1.0
    if not target_fill_fits(St.A[A_CASH], held, net, val, execution, commission, (P.PV, P.PV_BY_SYMBOL), P.MIN_FREE_CASH, leverage):
        return 6
    return 0


@njit(cache=True)
def _tgt_decision(St, W, t, bnd, nb, trk, capital):
    """A decision record (TD) with its batch's strategies (TS); returns its row or -1."""
    d = St.AI[AI_NTD]
    s0 = St.AI[AI_NTS]
    if d >= St.TD.shape[0] or s0 + nb > St.TS.shape[0]:
        _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_WARN_FULL))
        return -1
    for b in range(nb):
        St.TS[s0 + b, 0] = W.tg_b[b]
    St.AI[AI_NTS] = s0 + nb
    TD = St.TD
    for c in range(TD.shape[1]):
        TD[d, c] = 0.0
    TD[d, TD_BAR] = t
    TD[d, TD_BND] = bnd
    TD[d, TD_TRK] = W.tg_b[0] if trk else -1
    TD[d, TD_CAP] = capital
    TD[d, TD_S0] = s0
    TD[d, TD_SN] = nb
    TD[d, TD_A0] = St.AI[AI_NTA]
    for r in range(5):
        TD[d, TD_R0 + r] = NAN
    St.AI[AI_NTD] = d + 1
    return d


@njit(cache=True)
def _tgt_batch(P, St, W, t, bnd, nb, trk):
    """One decision batch (W.tg_b[:nb]): capital, the account snapshots, raw targets, the
    plan, the execution filter and working-order adjustments, the per-symbol external nets
    (account caps, volume budget, netting, one price and commission), then the attribution
    fills in adjustment order."""
    I = St.I
    F = St.F
    S = P.S
    N = P.N
    s0 = W.tg_b[0]
    raw_px = W.tg_px
    ref = W.tg_ref
    # NextOpen and NextClose decide at the previous close: their reference is that close in this bar's share units,
    # their capital and book the previous close's (W.tg_snap_*), never the open's trading or this bar's credits
    # (Target-Prior-Close-1, Target-Next-Close-1). A tracker batch keeps its own live equity.
    prior = bnd != TB_THIS_CLOSE
    for j in range(N):
        raw_px[j] = P.PXO[t, j] if bnd == TB_NEXT_OPEN else P.PXC[t, j]
        if prior:
            carried = t > P.START and t - 1 >= P.CARRY_FROM[j]
            ref[j] = St.PVC[j] if carried else P.MARK_CLOSE[t - 1, j]
            if P.SPLIT and not carried:
                r = P.SPLIT_M[t, j]
                if r != 1.0 and r != 0.0:
                    ref[j] = ref[j] / r
        else:
            ref[j] = W.vclose[j]
    val = W.vopen if bnd == TB_NEXT_OPEN else W.vclose
    prior_book = prior and not trk
    if trk:
        _strategy_equity(P, St, W, ref, W.tg_eqs, W.tg_pnls)
        capital = W.tg_eqs[s0]
    elif prior_book:
        capital, _, _ = _tgt_prior_book(P, W, ref)
    else:
        capital = _account_equity(P, St, W, ref)
    if not (np.isfinite(capital) and capital > 0.0):
        # TGT-6: an error decision; the batch's working orders are dropped, nothing trades
        d = _tgt_decision(St, W, t, bnd, nb, trk, capital)
        if d < 0:
            return
        for b in range(nb):
            si = W.tg_b[b]
            for j in range(N):
                if I[I_TWORK_SEQ, si, j] >= 0:
                    _tgt_work_pop(St, si, j)
        St.TD[d, TD_STATUS] = 1.0
        St.TD[d, TD_ERR] = TGE_EQUITY
        St.TD[d, TD_ES] = -1
        St.TD[d, TD_EJ] = -1
        return
    if P.CAP:  # capital sizing: the sizing capital (a tracker's share of it)
        if trk:
            _eff_cap_strat(P, W, W.tg_eqs, W.tg_pnls)
            capital = W.tg_pnls[s0]
        else:
            capital = _eff_cap(P, capital)
    uses_book = P.CAP_ON
    if trk:
        uses_book = False
        for g in range(P.G):
            if P.CAP_MEM[g, s0]:
                uses_book = P.CAP_ON
    if uses_book:
        _recompute_caps(P, St, W, t, val, np.bool_(False))
    # snapshots: the real account's net per symbol, the planner's account book (first
    # appearance order), the batch's positions and working orders
    mq, mon, mord, mn = W.tg_mq, W.tg_mon, W.tg_mord, W.tg_mn
    for m in range(3):
        mn[m] = 0
        for j in range(N):
            mon[m, j] = False
            mq[m, j] = 0.0
    for j in range(N):
        W.tg_real[j] = 0.0
    for si in range(S):
        W.tg_inb[si] = False
        for j in range(N):
            signed = _eside(P, St, si, j) * F[F_SHARES, si, j]
            if signed != 0.0 and not P.TRK[si]:
                W.tg_real[j] = W.tg_real[j] + signed
            if prior_book:  # the planner approves against the previous close's book
                signed = W.tg_snap_sh[si, j]
            if signed != 0.0 and ((trk and si == s0) or (not trk and not P.TRK[si])):
                map_set(mq, mon, mord, mn, 0, j, map_get(mq, mon, 0, j) + signed)
    for b in range(nb):
        si = W.tg_b[b]
        W.tg_inb[si] = True
        a = capital
        if not trk and P.TGT_ALLOC[si] > 0.0:
            a = capital * P.TGT_ALLOC[si]
        W.tg_alloc[b] = a
        W.tg_unit[b] = P.TGT_UNIT[si]
        W.tg_ss[b] = P.TGT_SSCORE[si]
        W.tg_mpt[b] = P.TGT_MPT[si]
        W.tg_nr[b] = P.TGT_NRANK[si]
        rows = P.QTY_ROWS[si]
        srows = P.SCORE_ROWS[si]
        src = P.EXEC_SRC[si]
        flat = P.TGT_FLAT[si]
        fb = P.TGT_FB[si]
        ctx_eq, ctx_l, ctx_s, den, ctx_pc, ctx_cash = 0.0, 0.0, 0.0, 1.0, 0, 0.0
        if flat or fb or P.RTS[si]:
            # TGT-15: the formula's context at the decision row's close: this bar's for
            # ThisClose, else the previous row's valuation close (the NextOpen reference)
            if P.TGT_ET[si] == ET_THIS_CLOSE:
                ctx_eq, ctx_l, ctx_s = _tgt_context(P, St, W, W.vclose)
                ctx_pc = _count(I, I_ACTIVE, si, N)
                ctx_cash = _strat_cash(P, St, si)
            elif prior_book:  # the previous close's book at its reference
                ctx_eq, ctx_l, ctx_s = _tgt_prior_book(P, W, ref)
                ctx_pc = 0
                for j in range(N):
                    if W.tg_snap_sh[si, j] != 0.0:
                        ctx_pc += 1
                ctx_cash = W.tg_snap_sc[si]
            else:
                for j in range(N):
                    W.buf_s[j] = St.PVC[j] if (t > P.START and t - 1 >= P.CARRY_FROM[j]) else P.MARK_CLOSE[t - 1, j]
                ctx_eq, ctx_l, ctx_s = _tgt_context(P, St, W, W.buf_s)
                ctx_pc = _count(I, I_ACTIVE, si, N)
                ctx_cash = _strat_cash(P, St, si)
            den = ctx_eq if (np.isfinite(ctx_eq) and ctx_eq != 0.0) else 1.0
        for j in range(N):
            # the decision row: the scheduled source row, else this row (ThisClose) or the previous
            row = src[t, j] if P.HAS_EXEC_SRC[si] else (t if bnd == TB_THIS_CLOSE else t - 1)
            pos = _eside(P, St, si, j) * F[F_SHARES, si, j]
            W.tg_pos[b, j] = pos
            on = I[I_TWORK_SEQ, si, j] >= 0
            W.tg_won[b, j] = on
            W.tg_wk[b, j] = F[F_TWORK, si, j] if on else 0.0
            if row < 0 or not P.TGT_SCOPE[si, j]:  # not due or out of scope: hold
                W.tg_raw[b, j] = NAN
                W.tg_elig[b, j] = False
                W.tg_setup[b, j] = float(srows[P.SCORE_B2R[si, t], j])
                continue
            if flat:
                fp = F[F_FILL, si, j]
                if not np.isfinite(fp):
                    fp = NAN
                psh = F[F_SHARES, si, j] if I[I_ACTIVE, si, j] != 0 else 0.0
                pside = float(I[I_TSIDE, si, j])
                ne, le, se, ge = (ctx_l + ctx_s) / den, ctx_l / den, ctx_s / den, (ctx_l - ctx_s) / den
                W.tg_raw[b, j] = eval_flatexpr_scalar(
                    P.QTY_OPS[si], P.QTY_VALS[si], P.QTY_CH[si], P.QTY_MIDS[si],
                    t, j, I[I_BARS_HELD, si, j], fp, P.MATRIX_STACK, ne, le, se, ge,
                    ctx_pc, 0, ctx_eq, ctx_cash, St.A[A_CORE_PNL],
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, NAN, NAN, NAN, NAN, psh, row,
                    position_side=pside, row_maps=P.ROW_MAPS,
                )
            elif fb:  # an AST-family formula (Round, ...): the same context, data at the row
                fp = F[F_FILL, si, j]
                o = W.ss_outer
                o[V_NETEXP] = (ctx_l + ctx_s) / den
                o[V_LONGEXP] = ctx_l / den
                o[V_SHORTEXP] = ctx_s / den
                o[V_GROSSEXP] = (ctx_l - ctx_s) / den
                o[V_POSCOUNT] = float(ctx_pc)
                o[V_PENDCOUNT] = 0.0
                o[V_EQUITY] = ctx_eq
                o[V_CASH] = ctx_cash
                o[V_BARS_HELD] = float(I[I_BARS_HELD, si, j])
                o[V_FILL_PRICE] = fp if np.isfinite(fp) else NAN
                W.tg_raw[b, j] = run_expr(P, St, W, P.QTY_CODE[si], P.QTY_CONST[si], si, j, row, t)
            else:
                qr = P.QTY_B2R[si, row]
                W.tg_raw[b, j] = float(rows[qr, j]) if qr >= 0 else NAN
            W.tg_elig[b, j] = P.UNIV[row, j]
            W.tg_setup[b, j] = float(srows[P.SCORE_B2R[si, row], j])
            rv = W.tg_raw[b, j]
            if not W.tg_elig[b, j] and on and np.isfinite(rv) and np.isfinite(ref[j]) and ref[j] > 0.0:
                # an ineligible symbol's new decision keeps only the closing part of its working remainder, measured
                # from the actual holding: an order begun inside the universe never opens outside it
                kept = _eligibility(pos, W.tg_wk[b, j])
                if kept != W.tg_wk[b, j]:
                    if kept == 0.0:
                        _tgt_work_pop(St, si, j)
                        W.tg_won[b, j] = False
                    else:
                        F[F_TWORK, si, j] = kept
                    W.tg_wk[b, j] = kept
        if P.RTS[si]:
            # a runtime SetupScore (_target_setup_score): the quantity's context at the decision
            # row after every raw target; -inf when not due or not finite
            o = W.ss_outer
            o[V_NETEXP] = (ctx_l + ctx_s) / den
            o[V_LONGEXP] = ctx_l / den
            o[V_SHORTEXP] = ctx_s / den
            o[V_GROSSEXP] = (ctx_l - ctx_s) / den
            o[V_POSCOUNT] = float(ctx_pc)
            o[V_PENDCOUNT] = 0.0
            o[V_EQUITY] = ctx_eq
            o[V_CASH] = ctx_cash
            for j in range(N):
                row = src[t, j] if P.HAS_EXEC_SRC[si] else (t if bnd == TB_THIS_CLOSE else t - 1)
                if row < 0 or not P.TGT_SCOPE[si, j]:
                    W.tg_setup[b, j] = -INF
                    continue
                fp = F[F_FILL, si, j]
                o[V_BARS_HELD] = float(I[I_BARS_HELD, si, j])
                o[V_FILL_PRICE] = fp if np.isfinite(fp) else NAN
                v = run_expr(P, St, W, P.RTS_CODE[si], P.RTS_CONST[si], si, j, row, t)
                W.tg_setup[b, j] = v if np.isfinite(v) else -INF
    # the planner's constraints (a tracker batch has none); a dollar cap of the absolute
    # exposure mode is read as a fraction of the planning capital
    caps = W.tg_caps
    for k in range(6):
        v = NAN if trk else P.TGT_CAPS[k]
        if k > 0 and not P.WEIGHT and v == v:
            v = v / capital
        caps[k] = v
    n, err, es, ej = plan(
        nb, W.tg_unit, W.tg_alloc, W.tg_ss, W.tg_mpt, W.tg_nr, W.tg_raw, W.tg_elig, W.tg_setup, W.tg_pos,
        W.tg_wk, W.tg_won, P.TGT_SORD, P.TGT_SRANK, ref, capital, (P.PV, P.PV_BY_SYMBOL), P.TGT_LOT, P.TGT_MDW, P.TGT_MTV, P.TGT_DRB, caps,
        mq, mon, mord, mn, W.tg_cf, W.tg_ci, W.tg_perm, W.tg_ptmp, W.tg_buf, W.tg_gcnt, W.tg_goff, W.tg_gidx,
        W.tg_gord, W.tg_forced, W.tg_adm, W.tg_resid, W.tg_met, W.tg_held)
    if err == TGE_UNSUP:
        _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_TARGET_PLAN))
        return
    d = _tgt_decision(St, W, t, bnd, nb, trk, capital)
    if d < 0:
        return
    TD = St.TD
    if err != TGE_NONE:
        # an error decision: the batch's working orders are dropped, nothing trades
        for si in range(S):
            if W.tg_inb[si]:
                for j in range(N):
                    if I[I_TWORK_SEQ, si, j] >= 0:
                        _tgt_work_pop(St, si, j)
        TD[d, TD_STATUS] = 1.0
        TD[d, TD_ERR] = err
        TD[d, TD_ES] = W.tg_b[es] if es >= 0 else -1
        TD[d, TD_EJ] = ej
        # the loop's runtime/target_plan warning, one per owner of the batch
        for si in range(S):
            if W.tg_inb[si] and not _warn(St, np.int64(H_TGT_PLAN), si, -1, t, float(d)):
                return
        return
    a0 = St.AI[AI_NTA]
    if a0 + n > St.TA.shape[0]:
        _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_WARN_FULL))
        return
    cf = W.tg_cf
    ci = W.tg_ci
    TA = St.TA
    nord = 0
    nsup = 0
    for k in range(n):
        c = W.tg_perm[k]
        b = ci[c, CI_S]
        si = W.tg_b[b]
        j = ci[c, CI_J]
        r = a0 + k
        for col in range(TA.shape[1]):
            TA[r, col] = 0.0
        TA[r, TA_DEC] = d
        TA[r, TA_SI] = si
        TA[r, TA_J] = j
        TA[r, TA_PROJ] = cf[c, CF_PROJ]
        TA[r, TA_TGT] = cf[c, CF_TGT]
        TA[r, TA_REQ] = cf[c, CF_REQ]
        TA[r, TA_APP] = cf[c, CF_FAPP]
        TA[r, TA_CLOSE] = cf[c, CF_CLOSE]
        TA[r, TA_OPEN] = cf[c, CF_OPEN]
        TA[r, TA_REASON] = ci[c, CI_REASON]
        TA[r, TA_REF] = ref[j]
        TA[r, TA_RAWPX] = raw_px[j]
        TA[r, TA_RAWT] = W.tg_raw[b, j]
        TA[r, TA_ALLOC] = W.tg_alloc[b]
        TA[r, TA_ACT] = W.tg_pos[b, j]
        TA[r, TA_WORK] = W.tg_wk[b, j]
        TA[r, TA_BROKER] = W.tg_real[j]
        if cf[c, CF_FAPP] != 0.0:
            nord += 1
        if ci[c, CI_REASON] != R_PLANNED:
            nsup += 1
    St.AI[AI_NTA] = a0 + n
    St.AI[AI_NTORD] += nord
    TD[d, TD_NADJ] = n
    TD[d, TD_NORD] = nord
    TD[d, TD_NSUP] = nsup
    for r in range(5):
        TD[d, TD_R0 + r] = W.tg_resid[r]
    # symbols held without a reference price (by name), and the decision's one warning
    h0 = St.AI[AI_NTS]
    nh = 0
    for r in range(N):
        j = P.TGT_SORD[r]
        if W.tg_held[j]:
            if h0 + nh >= St.TS.shape[0]:
                _fail(St, t, np.int64(ST_UNSUPPORTED), np.int64(U_WARN_FULL))
                return
            St.TS[h0 + nh, 0] = j
            nh += 1
    St.AI[AI_NTS] = h0 + nh
    TD[d, TD_H0] = h0
    TD[d, TD_HN] = nh
    if nh > 0 and not _warn(St, np.int64(H_TGT_PRICE), -1, -1, t, float(d)):
        return
    # the execution filter: working orders and adjustments need a finite positive raw price
    for si in range(S):
        if W.tg_inb[si]:
            for j in range(N):
                if I[I_TWORK_SEQ, si, j] >= 0 and not (np.isfinite(raw_px[j]) and raw_px[j] > 0.0):
                    _tgt_work_pop(St, si, j)
    ea = W.tg_ea
    ef = W.tg_ef
    ne = 0
    for si in range(S):
        for j in range(N):
            W.tg_planned[si, j] = False
    for k in range(n):
        r = a0 + k
        j = int(TA[r, TA_J])
        si = int(TA[r, TA_SI])
        observed_px = P.PXO[t, j] if bnd == TB_NEXT_OPEN else P.PXC[t, j]
        if not (np.isfinite(observed_px) and observed_px > 0.0):
            # Only the old leg can use the period's last close.
            start = P.PCS[si][t, 0] if P.HAS_PCS[si] else -1
            if (not P.TGT_WEEKLY_CLOSE[si] or bnd != TB_THIS_CLOSE or start < 0 or TA[r, TA_CLOSE] <= 0.0
                    or (P.MALFORMED.size and P.MALFORMED[t, j])):
                continue
            price = NAN
            for row in range(t, start - 1, -1):
                if np.isfinite(P.C[row, j]) and P.C[row, j] > 0.0:
                    price = P.C[row, j]
                    break
            if not (np.isfinite(price) and price > 0.0):
                continue
            raw_px[j] = price
            TA[r, TA_RAWPX] = price
        ea[ne, 0] = si
        ea[ne, 1] = j
        ea[ne, 2] = r
        ef[ne, 0] = TA[r, TA_APP]
        W.tg_planned[si, j] = True
        ne += 1
    # the batch's other working orders become working adjustments, in dict order
    nw = 0
    for si in range(S):
        if not W.tg_inb[si]:
            continue
        for j in range(N):
            if I[I_TWORK_SEQ, si, j] >= 0 and F[F_TWORK, si, j] != 0.0 and not W.tg_planned[si, j]:
                W.tg_wseq[nw] = I[I_TWORK_SEQ, si, j]
                W.tg_wkey[nw, 0] = si
                W.tg_wkey[nw, 1] = j
                nw += 1
    if nw > 0:
        order = np.argsort(W.tg_wseq[:nw])
        for q in range(nw):
            w = order[q]
            ea[ne, 0] = W.tg_wkey[w, 0]
            ea[ne, 1] = W.tg_wkey[w, 1]
            ea[ne, 2] = -1
            ef[ne, 0] = 0.0
            ne += 1
    # the effective adjustments: a StatsGroup cap may cut an opening leg (a reversal keeps its
    # close); each records its prior target
    for e in range(ne):
        r = ea[e, 2]
        if r < 0:
            continue
        si = ea[e, 0]
        j = ea[e, 1]
        cur = _eside(P, St, si, j) * F[F_SHARES, si, j]
        app = TA[r, TA_APP]
        if bnd == TB_THIS_CLOSE and not (np.isfinite(P.PXC[t, j]) and P.PXC[t, j] > 0.0):
            app = np.copysign(TA[r, TA_CLOSE], app)
        proj = TA[r, TA_PROJ]
        prop = proj + app
        if P.TGT_NOSHORT and not trk and not (prop >= 0.0 or proj == prop
                                              or (proj * prop > 0.0 and abs(prop) <= abs(proj))):
            # an account model without shorting: the slot closes to flat, no short opens
            reason = R_NO_SHORT
            rc = -proj if proj > 0.0 else 0.0
            app = rc
            TA[r, TA_ECLOSE] = abs(rc)
            TA[r, TA_EOPEN] = 0.0
        else:
            reason = _tgt_sg_reason(P, St, W, si, j, cur, app, raw_px[j], capital, not trk)
        if reason == R_NO_SHORT:
            pass
        elif reason > 0:
            _refuse(P, St, t, si, j, REJ_CAPACITY, RT_GROUP_CAP_FIELDS[reason - 1], W.ref_owner[0])
            rc = -cur if cur * (cur + app) < 0.0 else 0.0
            app = rc
            TA[r, TA_ECLOSE] = abs(rc)
            TA[r, TA_EOPEN] = 0.0
        else:
            TA[r, TA_ECLOSE] = TA[r, TA_CLOSE]
            TA[r, TA_EOPEN] = (0.0 if bnd == TB_THIS_CLOSE and not (
                np.isfinite(P.PXC[t, j]) and P.PXC[t, j] > 0.0
            ) else TA[r, TA_OPEN])
        TA[r, TA_EREASON] = reason
        TA[r, TA_EAPP] = app
        TA[r, TA_EXEC] = 1.0
        ef[e, 0] = app
        St.AI[AI_NTADJ] += 1
        if I[I_TPRIOR_SEQ, si, j] < 0:
            I[I_TPRIOR_SEQ, si, j] = _tgt_seq(St)
        F[F_TPRIOR, si, j] = TA[r, TA_TGT]
        _tgt_sg_reserve(P, St, si, j, cur, app, raw_px[j])
    # a decided cell already at its target is a decision too, with or without an execution quote: its target
    # replaces an older prior target (a cell without one gets no record)
    for b in range(nb):
        si = W.tg_b[b]
        for j in range(N):
            if I[I_TPRIOR_SEQ, si, j] < 0:
                continue
            target = settled_target(W.tg_unit[b], W.tg_raw[b, j], W.tg_alloc[b], ref[j], (P.PV, P.PV_BY_SYMBOL), j,
                                    W.tg_pos[b, j], W.tg_wk[b, j], W.tg_won[b, j])
            if target == target:
                F[F_TPRIOR, si, j] = target
    # external economics per symbol, in first-appearance order: components are the nonzero
    # requested quantities (working remainder plus approved delta)
    for j in range(N):
        W.tg_eon[j] = False
        W.tg_xon[j] = False
        W.tg_enet[j] = 0.0
        W.tg_ex[j] = 0.0
        W.tg_ecomm[j] = 0.0
    necon = 0
    for e in range(ne):
        si = ea[e, 0]
        j = ea[e, 1]
        req = (F[F_TWORK, si, j] if I[I_TWORK_SEQ, si, j] >= 0 else 0.0) + ef[e, 0]
        ef[e, 1] = req
        ef[e, 2] = 0.0
        ef[e, 3] = 0.0  # discarded cash clip, distinct from a working remainder
        ea[e, 3] = -1
        if req == 0.0:
            continue
        if not W.tg_eon[j]:
            W.tg_eon[j] = True
            W.tg_eord[necon] = j
            necon += 1
            W.tg_enet[j] = 0.0
            W.tg_ehead[j] = e
            W.tg_ecnt[j] = 0
        else:
            ea[W.tg_etail[j], 3] = e
        W.tg_etail[j] = e
        W.tg_ecnt[j] += 1
        W.tg_enet[j] = W.tg_enet[j] + req
    # the projected book: the tracker's own row, else the account's axis-0 sum
    pq = W.tg_pq
    for j in range(N):
        if trk:
            pq[j] = _eside(P, St, s0, j) * F[F_SHARES, s0, j]
        elif N == 1:
            m = 0
            for si in range(S):
                if not P.TRK[si]:
                    W.symbuf[m] = _eside(P, St, si, j) * F[F_SHARES, si, j]
                    m += 1
            pq[j] = npsum(W.symbuf, m)
        else:
            first = True
            acc = 0.0
            for si in range(S):
                if P.TRK[si]:
                    continue
                v = _eside(P, St, si, j) * F[F_SHARES, si, j]
                acc = v if first else acc + v
                first = False
            pq[j] = acc
    initial_pq = pq.copy()
    pcash = St.A[A_CASH]
    for q in range(necon):
        j = W.tg_eord[q]
        req_net = W.tg_enet[j]
        rp = raw_px[j]
        W.tg_ex[j] = rp
        W.tg_ecomm[j] = 0.0
        W.tg_ebasis[j] = 0.0
        W.tg_ereason[j] = 0
        if not (np.isfinite(rp) and rp > 0.0):
            W.tg_enet[j] = 0.0
            continue
        cur = pq[j]
        permitted = req_net
        reason = 0
        if not trk:
            reason = _tgt_cap_reason(P, St, W, j, cur, req_net, raw_px, capital, pq, pcash, True)
        if reason > 0:
            permitted = -cur if cur * (cur + req_net) < 0.0 else 0.0
            W.tg_ereason[j] = reason
        if not trk and P.MVP > 0.0 and P.TGT_VOL:
            avail = pymax(0.0, P.VOL[t, j] * P.MVP - W.tvol[j])
            permitted = np.copysign(pymin(abs(permitted), avail), permitted) if permitted != 0.0 else 0.0
        W.tg_enet[j] = permitted
        pq[j] += permitted
        pcash -= (permitted * rp) * _pv(P, j)
        if abs(req_net) <= 1e-12:
            e = W.tg_ehead[j]
            while e >= 0:
                ef[e, 2] = ef[e, 1]
                e = ea[e, 3]
        else:
            sign = 1.0 if req_net > 0.0 else -1.0
            m = 0
            e = W.tg_ehead[j]
            while e >= 0:
                if ef[e, 1] * sign < 0.0:
                    W.tg_buf[m] = abs(ef[e, 1])
                    m += 1
                e = ea[e, 3]
            budget = pysum_map(W.tg_buf, m, 3) + abs(permitted)
            e = W.tg_ehead[j]
            while e >= 0:
                x = ef[e, 1]
                if x * sign < 0.0:
                    ef[e, 2] = x
                else:
                    fa = pymin(abs(x), budget)
                    ef[e, 2] = np.copysign(fa, x)
                    budget -= fa
                e = ea[e, 3]
        if not trk:
            W.tvol[j] += abs(permitted)
        net = permitted
        if abs(net) <= 1e-12:
            continue
        pricing = ea[W.tg_ehead[j], 0]
        e = W.tg_ehead[j]
        while e >= 0:
            if ef[e, 1] * net > 0.0:
                pricing = ea[e, 0]
                break
            e = ea[e, 3]
        proj = cur + net
        is_entry = cur == 0.0 or cur * proj < 0.0 or (cur * proj > 0.0 and abs(proj) > abs(cur))
        side = (1 if net > 0.0 else -1) if is_entry else (1 if cur > 0.0 else -1)
        route = (0 if bnd == TB_NEXT_OPEN else 1) if is_entry else -2
        ex = _exec_price(P, St, t, pricing, j, rp, side, is_entry, np.int64(KIND_NONE), 0, rp, abs(net), route)
        if St.AI[AI_STATUS] != ST_OK:
            return
        comm = _tgt_commission(P, St, t, pricing, j, abs(net), ex, not is_entry)
        if St.AI[AI_STATUS] != ST_OK:
            return
        W.tg_ex[j] = ex
        W.tg_ecomm[j] = comm
        m = 0
        e = W.tg_ehead[j]
        while e >= 0:
            if ef[e, 2] * net > 0.0:
                W.tg_buf[m] = abs(ef[e, 2])
                m += 1
            e = ea[e, 3]
        W.tg_ebasis[j] = pysum_map(W.tg_buf, m, 3)
    if not trk:
        # Only the opening portion participates in the common cash factor.
        # All reductions already contribute their proceeds to this account test.
        # Quote factor zero first: only permitted reductions may establish the
        # inherited-cap baseline. Then test one and search the upper limits.
        if necon > 0:
            before = ef[:ne, 2].copy()
            opening_strategies = np.zeros(S, dtype=np.bool_)
            for e in range(ne):
                si, j = ea[e, 0], ea[e, 1]
                held = float(_eside(P, St, si, j)) * F[F_SHARES, si, j]
                if before[e] != scaled_target_increase(held, before[e], 0.0, P.TGT_LOT):
                    opening_strategies[si] = True
            initial_net = W.tg_enet.copy()
            initial_reasons = W.tg_ereason.copy()
            low, high = 0.0, 1.0
            clip_reason = 0
            upper_reason = 0
            reduced_net = np.zeros(N)
            reduced_fills = np.zeros(ne)
            reduced_equity = 0.0
            # planned from the previous close's equity: when the trading since has left the account at
            # nonpositive equity at the execution prices, the fills only reduce and nothing new opens
            open_equity = _account_equity(P, St, W, val) if prior_book else INF
            for iteration in range(58):
                factor = (0.0 if iteration == 0 or iteration == 57 else
                    1.0 if iteration == 1 else low if iteration == 56 or upper_reason == 0 else (low + high) * 0.5)
                pq[:] = initial_pq
                for e in range(ne):
                    si, j = ea[e, 0], ea[e, 1]
                    held = float(_eside(P, St, si, j)) * F[F_SHARES, si, j]
                    ef[e, 2] = scaled_target_increase(held, before[e], factor, P.TGT_LOT)
                    ef[e, 3] = before[e] - ef[e, 2]
                for q in range(necon):
                    j = W.tg_eord[q]
                    net = 0.0
                    e = W.tg_ehead[j]
                    while e >= 0:
                        net += ef[e, 2]
                        e = ea[e, 3]
                    req_net = net
                    renetted = req_net * initial_net[j] < 0.0 or abs(req_net) > abs(initial_net[j]) + 1e-12
                    reason = _tgt_cap_reason(P, St, W, j, pq[j], req_net, val, capital, pq, St.A[A_CASH], not renetted)
                    W.tg_ereason[j] = reason if reason > 0 else initial_reasons[j]
                    if reason > 0:
                        net = -pq[j] if pq[j] * (pq[j] + req_net) < 0.0 else 0.0
                    if P.MVP > 0.0 and P.TGT_VOL:
                        avail = pymax(0.0, P.VOL[t, j] * P.MVP - (W.tvol[j] - abs(initial_net[j])))
                        net = np.copysign(pymin(abs(net), avail), net) if net != 0.0 else 0.0
                    if abs(req_net) > 1e-12:
                        sign = 1.0 if req_net > 0.0 else -1.0
                        m = 0
                        e = W.tg_ehead[j]
                        while e >= 0:
                            if ef[e, 2] * sign < 0.0:
                                W.tg_buf[m] = abs(ef[e, 2])
                                m += 1
                            e = ea[e, 3]
                        budget = pysum_map(W.tg_buf, m, 3) + abs(net)
                        e = W.tg_ehead[j]
                        while e >= 0:
                            quantity = ef[e, 2]
                            if quantity * sign >= 0.0:
                                filled = pymin(abs(quantity), budget)
                                ef[e, 2] = np.copysign(filled, quantity)
                                budget -= filled
                            e = ea[e, 3]
                    pq[j] += net
                    W.tg_enet[j] = net
                    W.tg_ex[j] = raw_px[j]
                    W.tg_ecomm[j] = 0.0
                    if abs(net) <= 1e-12:
                        continue
                    pricing = ea[W.tg_ehead[j], 0]
                    e = W.tg_ehead[j]
                    while e >= 0:
                        if ef[e, 1] * net > 0.0:
                            pricing = ea[e, 0]
                            break
                        e = ea[e, 3]
                    cur = initial_pq[j]
                    proj = cur + net
                    is_entry = cur == 0.0 or cur * proj < 0.0 or (cur * proj > 0.0 and abs(proj) > abs(cur))
                    side = (1 if net > 0.0 else -1) if is_entry else (1 if cur > 0.0 else -1)
                    route = (0 if bnd == TB_NEXT_OPEN else 1) if is_entry else -2
                    ex = _exec_price(P, St, t, pricing, j, raw_px[j], side, is_entry, np.int64(KIND_NONE), 0, raw_px[j], abs(net), route)
                    comm = _tgt_commission(P, St, t, pricing, j, abs(net), ex, not is_entry)
                    if St.AI[AI_STATUS] != ST_OK:
                        return
                    W.tg_ex[j], W.tg_ecomm[j] = ex, comm
                if iteration == 0:
                    reduced_net[:] = W.tg_enet
                    reduced_fills[:] = ef[:ne, 2]
                    reduced_equity = target_fill_equity(St.A[A_CASH], initial_pq, W.tg_enet, val,
                        W.tg_ex, W.tg_ecomm, (P.PV, P.PV_BY_SYMBOL))
                    if not (open_equity > 0.0):
                        clip_reason = 15  # capital_sizing_equity_nonpositive
                        break
                elif iteration == 1:
                    upper_reason = _tgt_fill_reason(P, St, W, ne, ea, ef, initial_pq, val, nb,
                        reduced_net, reduced_fills, reduced_equity, opening_strategies)
                    clip_reason = _tgt_fill_reason(P, St, W, ne, ea, ef, initial_pq, val, nb,
                        reduced_net, reduced_fills, reduced_equity, opening_strategies, True)
                    if clip_reason == 0:
                        break
                    if upper_reason == 0:
                        low = 1.0
                elif iteration == 56:
                    reason = _tgt_fill_reason(P, St, W, ne, ea, ef, initial_pq, val, nb,
                        reduced_net, reduced_fills, reduced_equity, opening_strategies, True)
                    if reason == 14:
                        clip_reason = reason
                    else:
                        break
                elif iteration < 56 and upper_reason != 0:
                    reason = _tgt_fill_reason(P, St, W, ne, ea, ef, initial_pq, val, nb,
                        reduced_net, reduced_fills, reduced_equity, opening_strategies)
                    if reason == 0:
                        low = factor
                    else:
                        clip_reason = reason
                        high = factor
            for q in range(necon):
                j = W.tg_eord[q]
                m = 0
                e = W.tg_ehead[j]
                while e >= 0:
                    if ef[e, 2] * W.tg_enet[j] > 0.0:
                        W.tg_buf[m] = abs(ef[e, 2])
                        m += 1
                    e = ea[e, 3]
                W.tvol[j] += abs(W.tg_enet[j]) - abs(initial_net[j])
                W.tg_ebasis[j] = pysum_map(W.tg_buf, m, 3)
    # the adjustments' broker view after the net, and the account-cap reason
    for e in range(ne):
        r = ea[e, 2]
        if r < 0:
            continue
        j = ea[e, 1]
        TA[r, TA_BAFTER] = TA[r, TA_BROKER] + (0.0 if trk else (W.tg_enet[j] if W.tg_eon[j] else 0.0))
        TA[r, TA_XR] = W.tg_ereason[j] if W.tg_eon[j] else 0
        if ef[e, 3] != 0.0:
            TA[r, TA_XR] = clip_reason
    # commit: working remainders, attribution fills, bookkeeping
    nx = 0
    this_close = bnd == TB_THIS_CLOSE
    for e in range(ne):
        si = ea[e, 0]
        j = ea[e, 1]
        req = (F[F_TWORK, si, j] if I[I_TWORK_SEQ, si, j] >= 0 else 0.0) + ef[e, 0]
        fill = ef[e, 2]
        rem = req - fill - ef[e, 3]
        if fill == 0.0:
            if abs(rem) > 1e-12:
                _tgt_work_set(St, si, j, rem)
            else:
                _tgt_work_pop(St, si, j)
            continue
        if abs(rem) > 1e-12:
            _tgt_work_set(St, si, j, rem)
        else:
            _tgt_work_pop(St, si, j)
        cs = I[I_TSIDE, si, j]
        cq = F[F_SHARES, si, j]
        pa = float(cs) * cq + fill
        is_entry = cq == 0.0 or (cs * pa > 0.0 and abs(pa) > cq)
        rp = raw_px[j]
        ex = W.tg_ex[j]
        basis = W.tg_ebasis[j]
        comm = 0.0
        if basis > 0.0 and fill * W.tg_enet[j] > 0.0:
            comm = W.tg_ecomm[j] * (abs(fill) / basis)
        if not trk:
            if not W.tg_xon[j]:
                W.tg_xon[j] = True
                W.tg_xord[nx] = j
                nx += 1
                W.tg_xq[j] = 0.0
                W.tg_xc[j] = 0.0
            W.tg_xq[j] = W.tg_xq[j] + fill
            W.tg_xc[j] = W.tg_xc[j] + comm
        fpx = rp if P.FILL_PRE_FEE else ex
        if not _tgt_fill(P, St, W, t, si, j, fill, fpx, ex, comm, not P.TRK[si]):
            return
        _tgt_fill_row(St, t, TFK_ATTR, d, ea[e, 2], si, j, fill, fpx, ex, comm, req, rem, W, 0, KIND_NONE)
        _tgt_accounting(P, St, W, t, si, j)
        if St.AI[AI_STATUS] != ST_OK:
            return
        closed = W.tg_tfr[0]
        opened = W.tg_tfr[1]
        if opened > 0.0:
            if closed > 0.0 or cq == 0.0:
                I[I_ENTRY_BAR, si, j] = t
                I[I_BARS_HELD, si, j] = 0 if this_close else 1
                F[F_ENTRY_QTY, si, j] = opened
            else:
                F[F_ENTRY_QTY, si, j] += opened
        if I[I_ACTIVE, si, j] == 0:
            I[I_ENTRY_BAR, si, j] = -1
            I[I_BARS_HELD, si, j] = 0
            F[F_ENTRY_QTY, si, j] = 0.0
        if closed > 0.0:
            I[I_EXITED, si, j] = 1
            if not P.TRK[si]:
                St.X_ANY[j] = 1
        if uses_book:
            _recompute_caps(P, St, W, t, val, np.bool_(False))
    for q in range(nx):
        j = W.tg_xord[q]
        if abs(W.tg_xq[j]) <= 1e-12:
            continue
        _tgt_fill_row(St, t, TFK_EXT, d, -1, -1, j, W.tg_xq[j], raw_px[j], W.tg_ex[j], W.tg_xc[j], 0.0, 0.0,
                      W, W.tg_ecnt[j], KIND_NONE)
        if St.AI[AI_STATUS] != ST_OK:
            return


@njit(cache=True)
def _tgt_context(P, St, W, px):
    """A target formula's context at the marks ``px``: the account equity and its long and
    short position values (plain marks, trackers dropped)."""
    m = 0
    for i in range(P.S):
        if P.TRK[i]:
            continue
        for j in range(P.N):
            v = ((_eside(P, St, i, j) * St.F[F_SHARES, i, j]) * float(px[j])) * _pv(P, j)
            W.longs[m] = v if v > 0.0 else 0.0
            W.shorts[m] = v if v < 0.0 else 0.0
            m += 1
    return _account_equity(P, St, W, px), npsum(W.longs, m), npsum(W.shorts, m)


@njit(cache=True)
def _tgt_prior_book(P, W, px):
    """The previous close's book (W.tg_snap_*) at the marks ``px``, as _account_equity and _tgt_context read the
    live one: (equity, long, short), trackers outside the account."""
    m = 0
    for i in range(P.S):
        if P.TRK[i]:
            continue
        for j in range(P.N):
            v = W.tg_snap_sh[i, j] * float(px[j])
            if v != v:
                v = 0.0
            W.marks[m] = point_value_term(v, P.PV_BY_SYMBOL, j)
            v = v * _pv(P, j)
            W.longs[m] = v if v > 0.0 else 0.0
            W.shorts[m] = v if v < 0.0 else 0.0
            m += 1
    return W.tg_snap_cash[0] + npsum(W.marks, m) * P.PV, npsum(W.longs, m), npsum(W.shorts, m)


@njit(cache=True)
def _tgt_boundary(P, St, W, t, bnd):
    """_process_target_boundary: the target strategies due at this boundary (their entry
    time; their scheduled source rows, else their decision map at this bar) decide on the
    source row, else the previous row (NextOpen, NextClose) or this row (ThisClose): the
    account's strategies in one batch, then each tracker alone."""
    if bnd != TB_THIS_CLOSE and t == 0:
        return
    et = ET_NEXT_OPEN if bnd == TB_NEXT_OPEN else (ET_THIS_CLOSE if bnd == TB_THIS_CLOSE else ET_NEXT_CLOSE)
    nd = 0
    for si in range(P.S):
        if not P.TGT[si] or P.TGT_ET[si] != et:
            continue
        if P.HAS_EXEC_SRC[si]:  # a scheduled target decides when a symbol's source row is due
            src = P.EXEC_SRC[si]
            due = False
            for j in range(P.N):
                if src[t, j] >= 0:
                    due = True
                    break
            if not due:
                continue
        elif P.HAS_DEC[si]:
            due = False
            for j in range(P.N):
                if P.DEC[si][t, j]:
                    due = True
                    break
            if not due:
                continue
        W.tg_due[nd] = si
        nd += 1
    nb = 0
    for k in range(nd):
        if not P.TRK[W.tg_due[k]]:
            W.tg_b[nb] = W.tg_due[k]
            nb += 1
    if nb > 0:
        _tgt_batch(P, St, W, t, bnd, nb, np.bool_(False))
        if St.AI[AI_STATUS] != ST_OK:
            return
    for k in range(nd):
        if P.TRK[W.tg_due[k]]:
            W.tg_b[0] = W.tg_due[k]
            _tgt_batch(P, St, W, t, bnd, 1, np.bool_(True))
            if St.AI[AI_STATUS] != ST_OK:
                return


@njit(cache=True)
def _tgt_sg_move(P, St, si, side, dpos, dnew, dval, release):
    """release_stats_group_cap (``dval`` = abs(0.0) - abs(old notional) moves the side's
    book) or reserve_stats_group_cap (the signed notional ``dval`` joins the long book when
    positive, else the short one)."""
    for g in range(P.G):
        if not P.CAP_MEM[g, si]:
            continue
        St.CB[CB_POS, g] += dpos
        St.CB[CB_NEW, g] += dnew
        if release:
            if side >= 0:
                St.CB[CB_LV, g] += dval
            else:
                St.CB[CB_SV, g] -= dval
        elif dval > 0.0:
            St.CB[CB_LV, g] += dval
        else:
            St.CB[CB_SV, g] += dval


@njit(cache=True)
def _tgt_sg_add_reason(P, St, W, si, side, added, eq, pinc, ninc, counts_only=False):
    """_stats_group_cap_add_reason: 0, or 1 + the RT_GROUP_CAP index of the first cap the
    add breaches (groups in order; counts, then the value caps in the loop's order; percent
    caps over the strategy's base, CASH-8)."""
    eq = _sg_base(P, St, si, eq)
    for g in range(P.G):
        if not P.CAP_MEM[g, si]:
            continue
        pos = St.CB[CB_POS, g] + pinc
        new = St.CB[CB_NEW, g] + ninc
        a = abs(added)
        lv = St.CB[CB_LV, g]
        sv = St.CB[CB_SV, g]
        if side > 0:
            lv = lv + a
        else:
            sv = sv - a
        gross = lv - sv
        net = lv + sv
        cv = P.CAP_VAL[g]
        if np.isfinite(cv[0]) and pos > cv[0]:
            W.ref_owner[0] = g
            return 1
        if np.isfinite(cv[1]) and new > cv[1]:
            W.ref_owner[0] = g
            return 2
        for k in range(8):
            idx = (3, 4, 2, 5, 6, 7, 8, 9)[k]
            if counts_only:
                continue
            v = (lv, -sv, gross, lv / eq, -sv / eq, net / eq, net / eq, gross / eq)[k]
            if np.isfinite(cv[idx]) and (v < cv[idx] if idx == 7 else v > cv[idx]):
                W.ref_owner[0] = g
                return 1 + idx
    return 0


@njit(cache=True)
def _tgt_sg_reason(P, St, W, si, j, cur, app, px, capital, counts_only=False):
    """_target_stats_group_cap_reason: only an exposure-increasing leg asks the group caps; a
    reversal first releases the old position, on a copy of the book."""
    if not P.CAP_ON or app == 0.0:
        return 0
    proj = cur + app
    if proj == 0.0 or (cur * proj > 0.0 and abs(proj) <= abs(cur)):
        return 0
    rev = cur * proj < 0.0
    open_q = abs(proj) if (cur == 0.0 or rev) else abs(proj) - abs(cur)
    if open_q <= 0.0:
        return 0
    for r in range(4):
        for g in range(P.G):
            W.tg_cb[r, g] = St.CB[r, g]
    if rev:
        _tgt_sg_move(P, St, si, 1 if cur > 0.0 else -1, -1.0, 0.0, 0.0 - (abs(cur) * px) * _pv(P, j), True)
    inc = 1.0 if (cur == 0.0 or rev) else 0.0
    reason = _tgt_sg_add_reason(P, St, W, si, 1 if proj > 0.0 else -1, (open_q * px) * _pv(P, j), capital, inc, inc, counts_only)
    for r in range(4):
        for g in range(P.G):
            St.CB[r, g] = W.tg_cb[r, g]
    return reason


@njit(cache=True)
def _tgt_sg_reserve(P, St, si, j, cur, app, px):
    """_reserve_target_stats_group_increase: an admitted opening leg takes its group
    capacity for the rest of the batch (a reversal releases the old position first)."""
    if not P.CAP_ON or app == 0.0:
        return
    proj = cur + app
    if proj == 0.0 or (cur * proj > 0.0 and abs(proj) <= abs(cur)):
        return
    rev = cur * proj < 0.0
    if rev:
        _tgt_sg_move(P, St, si, 1 if cur > 0.0 else -1, -1.0, 0.0, 0.0 - (abs(cur) * px) * _pv(P, j), True)
    open_q = abs(proj) if (cur == 0.0 or rev) else abs(proj) - abs(cur)
    side = 1 if proj > 0.0 else -1
    inc = 1.0 if (cur == 0.0 or rev) else 0.0
    added = (open_q * px) * _pv(P, j)
    _tgt_sg_move(P, St, si, side, inc, inc, abs(added) if side >= 0 else -abs(added), False)


@njit(cache=True)
def _pending_cap_anchor(P, St, si, j, fallback):
    """driver._pending_cap_anchor: a resting order's order price (QtyPrice reference, else limit, else stop),
    else the fallback mark."""
    if P.ORDER_PRICE[si] and np.isfinite(St.F[F_P_QREF, si, j]) and St.F[F_P_QREF, si, j] > 0.0:
        return St.F[F_P_QREF, si, j]
    if np.isfinite(St.F[F_P_LIMIT, si, j]):
        return St.F[F_P_LIMIT, si, j]
    if np.isfinite(St.F[F_P_STOP, si, j]):
        return St.F[F_P_STOP, si, j]
    return fallback


@njit(cache=True)
def _bounded_dead_capture(P, St, W, t, si, j):
    if not (P.BND_SYM or P.BND_CAT or P.BND_CASH):
        return
    sh = abs(St.F[F_P_SHARES, si, j])
    anchor = W.vexp[j]
    if P.ORDER_PRICE[si] and np.isfinite(St.F[F_P_QREF, si, j]) and St.F[F_P_QREF, si, j] > 0.0:
        anchor = St.F[F_P_QREF, si, j]
    elif np.isfinite(St.F[F_P_LIMIT, si, j]):
        anchor = St.F[F_P_LIMIT, si, j]
    elif np.isfinite(St.F[F_P_STOP, si, j]):
        anchor = St.F[F_P_STOP, si, j]
    cash_value = (sh * anchor) * _pv(P, j)
    book_value = cash_value  # booked at its order price, also when placed this bar
    unit = _futures_margin(P, St, W, t, si, j)
    category_index = 0
    if P.BND_CAT:
        category_index = np.searchsorted(P.BND_KEYS, St.I[I_ECAT, si, j])
    commission = 0.0
    if P.BND_CASH:
        fbar = t if St.I[I_PEND_WAS, si, j] != 0 else entry_formula_bar(P, si, t, t, j)
        commission = _fill_commission(P, St, t, si, j, sh, anchor, np.bool_(False), 0, fbar)
    W.tc_bounded[0, si, j] = book_value
    W.tc_bounded[1, si, j] = sh * unit - commission if unit != 0.0 else float(P.SIDE[si]) * cash_value - commission
    W.tc_bounded[2, si, j] = float(category_index)


@njit(cache=True)
def _thisclose_release(P, St, W, t):
    """Free dead orders and re-rank ThisClose signals, including earlier close admissions."""
    I = St.I
    F = St.F
    S = P.S
    N = P.N
    any_tc = False
    for si in range(S):
        if P.ENTRY_TIME[si] == ET_THIS_CLOSE:
            any_tc = True
    if not any_tc:
        return
    # E3: an order dropped at creation (zero shares, or a price order that can neither fill nor rest, such as a
    # NextOpen limit the open missed) is not a real order either; its slot was released when the bar's reservations
    # were finalized, so the pass runs for it too
    dead = W.tc_dropped[0] != 0
    cand = False
    for si in range(S):
        close_cls = P.ENTRY_TIME[si] == ET_THIS_CLOSE or P.ENTRY_TIME[si] == ET_NEXT_CLOSE
        for j in range(N):
            if W.tc_dead[si, j]:
                dead = True
            elif (not close_cls and I[I_PEND, si, j] != 0 and I[I_P_OWNER_EXP, si, j] >= 0
                    and I[I_P_OWNER_EXP, si, j] <= t + 1):
                dead = True
            W.tc_cand[si, j] = (P.ENTRY_TIME[si] == ET_THIS_CLOSE
                                and (W.dc_union[si, j]
                                     or (I[I_ACTIVE, si, j] == 0 and _signal(P, W, si, t, j))))
            if W.tc_cand[si, j]:
                cand = True
    if not (dead and cand):
        return
    for si in range(S):
        close_cls = P.ENTRY_TIME[si] == ET_THIS_CLOSE or P.ENTRY_TIME[si] == ET_NEXT_CLOSE
        for j in range(N):
            if (not close_cls and I[I_PEND, si, j] != 0 and I[I_P_OWNER_EXP, si, j] >= 0
                    and I[I_P_OWNER_EXP, si, j] <= t + 1):
                W.tc_dead[si, j] = True
                W.tc_sh[si, j] = abs(F[F_P_SHARES, si, j]) * _pending_cap_anchor(P, St, si, j, W.vexp[j])
                _bounded_dead_capture(P, St, W, t, si, j)
                _clear_pending(St, si, j)
                F[F_P_UNFILLED, si, j] = 0.0
                I[I_P_OWNER_EXP, si, j] = -1
            if P.CAP_ON and W.tc_dead[si, j]:
                # a resting order held a slot (and a new slot when placed this bar); a spill
                # remainder beside its position held money only, from the bar's recompute
                v = W.tc_sh[si, j] * _pv(P, j)
                v = v if np.isfinite(v) else 0.0
                if I[I_ACTIVE, si, j] == 0:
                    _cap_adjust(P, St, si, -1.0, 0.0 if I[I_PEND_WAS, si, j] != 0 else -1.0, v, 0.0)
                elif I[I_PEND_WAS, si, j] != 0:
                    _cap_adjust(P, St, si, 0.0, 0.0, v, 0.0)
            if W.tc_dead[si, j] and (P.BND_SYM or P.BND_CAT or P.BND_CASH):
                if I[I_ACTIVE, si, j] != 0 and I[I_PEND_WAS, si, j] == 0:
                    continue
                index = np.int64(W.tc_bounded[2, si, j])
                for g in range(P.G):
                    if not P.CAP_MEM[g, si]:
                        continue
                    if P.BND_SYM:
                        St.BY[g, j] -= W.tc_bounded[0, si, j]
                    if P.BND_CAT:
                        St.BC[g, index] -= W.tc_bounded[0, si, j]
                    if P.BND_CASH:
                        St.BF[g] += W.tc_bounded[1, si, j]
    for si in range(S):
        if P.ENTRY_TIME[si] != ET_THIS_CLOSE:
            continue
        for j in range(N):
            if not W.dc_union[si, j]:
                W.tc_reserved[0, si, j] = 0.0
                continue
            W.dc_union[si, j] = False
            value = W.tc_reserved[1, si, j]
            if P.CAP_ON:
                _cap_adjust(P, St, si, -1.0, -1.0, value, 0.0)
            if P.BND:
                index = np.searchsorted(P.BND_KEYS, _cat(P, si, t, j)) if P.BND_CAT else 0
                for g in range(P.G):
                    if not P.CAP_MEM[g, si]:
                        continue
                    if P.BND_NEW:
                        St.BN[g] -= value
                    if P.BND_SYM:
                        St.BY[g, j] -= value
                    if P.BND_CAT:
                        St.BC[g, index] -= value
                    if P.BND_CASH:
                        St.BF[g] += W.tc_reserved[2, si, j]
    if P.CAT_ON:
        _release_ecat(P, St)
        _reserve_ecat(P, St, t, W.dc_union)
    W.tc_on[0] = 1
    n_sched, ran = _allocate(P, St, W, t, np.bool_(True))
    W.tc_on[0] = 0
    if St.AI[AI_STATUS] != ST_OK:
        return
    _pass_counts(P, St, W)
    if P.CAT_ON:
        _reserve_ecat(P, St, t, W.sched)
    # Compact the earlier batches in place. A surviving cell keeps its original
    # size, priority and batch-wide counts and re-entry guard.
    for b in range(2):
        kept = 0
        for k in range(W.dc_n[b]):
            si, j = W.dc_si[b, k], W.dc_j[b, k]
            if P.ENTRY_TIME[si] == ET_THIS_CLOSE:
                if not W.sched[si, j]:
                    continue
                W.sched[si, j] = False
                W.dc_union[si, j] = True
            W.dc_si[b, kept] = si
            W.dc_j[b, kept] = j
            W.dc_sh[b, kept] = W.dc_sh[b, k]
            W.dc_prio[b, kept] = W.dc_prio[b, k]
            kept += 1
        W.dc_n[b] = kept
    new_count = 0
    for k in range(n_sched):
        si, j = W.order[k, 0], W.order[k, 1]
        if W.sched[si, j]:
            W.order[new_count, 0] = si
            W.order[new_count, 1] = j
            new_count += 1
    _defer_split(P, W, new_count, 2)


@njit(cache=True)
def _close_phase(P, St, W, t):
    """Materialize the deferred ThisClose batches (main, re-entry, then release) at the close,
    with no allocator rerun; watermarks update once when any batch was queued, on
    tracker rows only when no real cell was queued (E.4, as without trackers). Without
    a batch, a ThisClose spill remainder still fills (SPILL-4). True when a pass ran."""
    if W.dc_n[0] + W.dc_n[1] + W.dc_n[2] == 0:
        if not (P.SPILL and _close_remainders(P, St)):
            return False
        for si in range(P.S):
            for j in range(P.N):
                W.sched[si, j] = False
        _pass_counts(P, St, W)
        _fill_creation_time(P, St, W, t, 0, np.bool_(False), np.int64(2))
        return True
    if P.CAT_ON:
        _reserve_ecat(P, St, t, W.dc_union)
    for b in range(3):
        n = W.dc_n[b]
        if n == 0:
            continue
        for si in range(P.S):
            for j in range(P.N):
                W.sched[si, j] = False
        for k in range(n):
            si = W.dc_si[b, k]
            j = W.dc_j[b, k]
            W.order[k, 0] = si
            W.order[k, 1] = j
            W.sched[si, j] = True
            W.sched_sh[si, j] = W.dc_sh[b, k]
            W.sched_prio[si, j] = W.dc_prio[b, k]
        for si in range(P.S):
            W.cnt[0, si] = W.dc_cnt[b, 0, si]
            W.cnt[1, si] = W.dc_cnt[b, 1, si]
        _fill_creation_time(P, St, W, t, n, np.bool_(b == 1), np.int64(2), np.int64(b))
        if St.AI[AI_STATUS] != ST_OK:
            return True
        if P.CAP_ON:
            _finalize_caps(P, St, W, t, n, np.int64(b), np.bool_(True))
    trk_only = P.HAS_TRK
    for b in range(3):
        for k in range(W.dc_n[b]):
            if not P.TRK[W.dc_si[b, k]]:
                trk_only = False
    _update_watermarks(P, St, W, t, trk_only, np.bool_(False), np.bool_(True))
    return True


@njit(cache=True)
def _close_remainders(P, St):
    """Whether a ThisClose (or NextClose) strategy holds a spill remainder."""
    for si in range(P.S):
        if P.ENTRY_TIME[si] != ET_THIS_CLOSE and P.ENTRY_TIME[si] != ET_NEXT_CLOSE:
            continue
        for j in range(P.N):
            if St.I[I_PEND, si, j] != 0 and St.F[F_P_UNFILLED, si, j] != 0.0:
                return True
    return False


@njit(cache=True)
def _valuation_rows(P, St, W, t):
    """Value malformed observations and eligible missing rows at the last valid close."""
    for j in range(P.N):
        W.vopen[j] = float(P.PXO[t, j])
        W.vclose[j] = float(P.PXC[t, j])
        W.carried[j] = False
        if P.MALFORMED.size and P.MALFORMED[t, j]:
            # Only wholly missing rows can use a carried mark for settlement.
            W.vopen[j] = P.MARK_CLOSE[t, j]
            W.vclose[j] = P.MARK_CLOSE[t, j]
            continue
        if P.CARRY_FROM[j] >= P.D:
            continue
        c = float(P.C[t, j])
        if P.VALID[t, j]:
            St.MK[j] = c
            continue
        if t < P.CARRY_FROM[j]:
            continue
        if P.O[t, j] != P.O[t, j] and P.H[t, j] != P.H[t, j] and P.L[t, j] != P.L[t, j] and c != c:
            mk = St.MK[j]
            if np.isfinite(mk) and mk > 0.0:
                W.vopen[j] = mk
                W.vclose[j] = mk
            # wholly missing with a mark: the carried close, or a published coarse mark
            v = W.vclose[j]
            W.carried[j] = np.isfinite(v) and v > 0.0


@njit(cache=True)
def _carried_px(P, W, t, j):
    """A carried-mark settlement's price: the valuation mark, except that a Daily-only
    symbol settles at its last Daily close (COARSE-7; the mark only before its first)."""
    if P.COARSE and P.COARSE_COL[j]:
        lc = float(P.LAST_DC[t, j])
        if np.isfinite(lc) and lc > 0.0:
            return lc
    return W.vclose[j]


@njit(cache=True)
def _settle(P, St, W, t):
    """RT daily settlements, row-major: clear the cell's working entry and next-open exit,
    then close a live position at the valid close, else at the carried mark."""
    I = St.I
    F = St.F
    for si in range(P.S):
        for j in range(P.N):
            if P.SETTLE[si, j] != t:
                continue
            _clear_latent(St, si, j)  # the whole latent order
            I[I_PEND, si, j] = 0
            I[I_PEND_AGE, si, j] = 0
            F[F_P_UNFILLED, si, j] = 0.0
            F[F_P_STOP, si, j] = NAN
            F[F_P_LIMIT, si, j] = NAN
            F[F_P_EXTRA, si, j] = NAN
            I[I_P_EXIT, si, j] = 0
            F[F_PX_QPCT, si, j] = 1.0
            if I[I_ACTIVE, si, j] == 0:
                continue
            if P.OK_CLOSE[t, j]:
                px = float(P.PHC[t, j])
            elif W.carried[j]:
                px = _carried_px(P, W, t, j)
            else:
                continue
            if not (np.isfinite(px) and px > 0.0):
                continue
            if P.TGT[si]:
                _tgt_liquidate(P, St, W, t, si, j, px, np.int64(KIND_END))
            else:
                _close(P, St, W, t, si, j, px, np.int64(KIND_END), np.bool_(False), 1.0, np.bool_(False))
            if St.AI[AI_STATUS] != ST_OK:
                return


@njit(cache=True)
def _bar(P, St, W, t):
    F = St.F
    I = St.I
    A = St.A
    S = P.S
    N = P.N
    # Preserve the own-basis allocation before fills and flows: the net equity at the previous
    # close, a shared real strategy's carry included (D1 543, the loop's _runtime_net_previous).
    runtime_net_previous = np.empty(S, np.float64)
    for si in range(S):
        if P.SHARED and not P.TRK[si]:
            runtime_net_previous[si] = (St.SF[SF_PREV_CLOSE_EQ, si] - St.SF[SF_CUM_COMM, si]
                                        + St.SF[SF_TRK_CARRY, si])
        else:
            runtime_net_previous[si] = St.NET[t - 1, si] if t > 0 else P.INIT[si]
    St.AI[AI_ORDER_COUNTER] = 0  # DRV1-05: priorities restart each bar (t * 1_000_000 + counter); every pass shares it
    W.tc_dropped[0] = 0
    if P.XVP > 0.0:  # the bar's exit volume budget
        for j in range(N):
            W.xcons[j] = 0.0
    if P.SPILL:  # the bar's entry volume budget
        for j in range(N):
            W.vcons[j] = 0.0
    if P.PYR:  # PYR-6: the partial-exit counts at the bar's start
        for si in range(S):
            for j in range(N):
                W.pyr_xn[si, j] = I[I_EXIT_NUM, si, j]
    # P2 owner-period expiry of scheduled price orders
    for si in range(S):
        for j in range(N):
            if I[I_PEND, si, j] != 0 and I[I_P_OWNER_EXP, si, j] >= 0 and I[I_P_OWNER_EXP, si, j] <= t:
                _clear_pending(St, si, j)
                F[F_P_UNFILLED, si, j] = 0.0
                I[I_P_OWNER_EXP, si, j] = -1
    # F2: the first bar of a later session cancels the unclocked Day entry orders before they can fill
    if t > 0 and P.SESSION[t] != P.SESSION[t - 1]:
        for si in range(S):
            if P.ENTRY_DAY[si]:
                for j in range(N):
                    if I[I_PEND, si, j] != 0 and I[I_P_OWNER_EXP, si, j] < 0:
                        _clear_pending(St, si, j)
                        F[F_P_UNFILLED, si, j] = 0.0
    # P3-P5 period counters and prev-close copies
    if St.RINV.size:
        St.RINV[2] = 0.0
    for si in range(S):
        St.SI[SI_CUR_ENTRIES, si] = 0
        St.SI[SI_CUR_EXITS, si] = 0
        St.SI[SI_CUR_WINS, si] = 0
        St.SI[SI_CUR_LOSSES, si] = 0
        St.SF[SF_CUR_WIN_PCT, si] = 0.0
        St.SF[SF_CUR_LOSS_PCT, si] = 0.0
        St.SF[SF_CUR_WIN_PCT_ALLOC, si] = 0.0
        St.SF[SF_CUR_LOSS_PCT_ALLOC, si] = 0.0
    # whole-plane copies (the same bytes as the per-cell copies, in streaming order)
    I[I_PEND_WAS] = I[I_PEND]
    I[I_WAS_ACTIVE] = I[I_ACTIVE]
    I[I_BH_PREV] = I[I_BARS_HELD]
    F[F_HI_PREV] = F[F_HI]
    F[F_LO_PREV] = F[F_LO]
    F[F_CHI_PREV] = F[F_CHI]
    F[F_CLO_PREV] = F[F_CLO]
    if P.EXC:
        F[F_MAE_PREV] = F[F_MAE]
        F[F_MFE_PREV] = F[F_MFE]
    I[I_EXITED] = 0
    for j in range(N):
        St.X_ANY[j] = 0
    if P.TGT_ON:  # the previous close's cash, before this bar's interest (Target-Prior-Close-1)
        W.tg_snap_cash[0] = St.A[A_CASH]
        for si in range(S):
            W.tg_snap_sc[si] = _strat_cash(P, St, si)
    # Prior-close calendar interest, before any fill or cash flow.
    if P.BAL and P.BAL_YEARS[t] > 0.0:
        _balance_interest(P, St, W, t)
        if St.AI[AI_STATUS] != ST_OK:
            return
    # P5b stock splits, before any price use
    if P.SPLIT:
        _split_adjust(P, St, t)
        if St.AI[AI_STATUS] != ST_OK:
            return
    if P.TGT_ON:  # the bar's target volume budget
        for j in range(N):
            W.tvol[j] = 0.0
        # the previous close's holdings in this bar's share units, before the ex-date credits and the open's trading:
        # a NextOpen or NextClose target decision is made at that close and sizes from it (Target-Prior-Close-1)
        for si in range(S):
            for j in range(N):
                W.tg_snap_sh[si, j] = _eside(P, St, si, j) * F[F_SHARES, si, j]
    # P6 entry budgets
    if not P.HAS_TEST_PLAN:
        St.AI[AI_NEW_ENTRIES] = 0
    else:
        owner = P.TEST_HTF[t]
        if owner >= 0 and owner != St.AI[AI_LAST_TEST_OWNER]:
            St.AI[AI_NEW_ENTRIES] = 0
            St.AI[AI_LAST_TEST_OWNER] = owner
    for si in range(S):
        if not P.HAS_PLAN[si]:
            St.SI[SI_NEW_ENTRIES, si] = 0
            continue
        owner = P.PLAN_HTF[si, t]
        if owner >= 0 and owner != St.SI[SI_LAST_BUDGET_OWNER, si]:
            St.SI[SI_NEW_ENTRIES, si] = 0
            St.SI[SI_LAST_BUDGET_OWNER, si] = owner
    # StatsGroup MaxEntries: a new period of the first member's clock resets the book
    for r in range(P.GE_N):
        k = P.GE_OWNER[r]
        if P.HAS_PLAN[k]:
            period = P.PLAN_HTF[k, t]
            previous = P.PLAN_HTF[k, t - 1] if t > 0 else -1
            if period < 0 or period == previous:
                continue
        St.GE[GE_COUNT, P.GE_GI[r]] = 0.0
        St.GE[GE_ALLOW, P.GE_GI[r]] = NAN
    # P7m maintenance liquidations queued at the previous close (schedule mode)
    if P.MX and P.MX_SCHED:
        _maint_exits(P, St, W, t)
        if St.AI[AI_STATUS] != ST_OK:
            return
    # P8 bars_held
    for si in range(S):
        for j in range(N):
            if I[I_ACTIVE, si, j] != 0:
                if P.OWN_BARS[si]:
                    due = P.BAR_NO[si][t, j] // 2 > (P.BAR_NO[si][t - 1, j] // 2 if t > 0 else 0)
                else:
                    due = P.OK_PERIOD[t, j]
                if due:
                    I[I_BARS_HELD, si, j] += 1
    # P8a separate cash dividends on the positions held into the bar
    if P.DIV:
        _dividend_charge(P, St, t)
        if St.AI[AI_STATUS] != ST_OK:
            return
    # P8b futures roll cost on the positions held into the bar
    if P.ROLL:
        _roll_charge(P, St, W, t)
        if St.AI[AI_STATUS] != ST_OK:
            return
    # P8c external cash flows (CashInOut, FeesInOut)
    if P.OF:
        _owner_fees(P, St, t)
        if St.AI[AI_STATUS] != ST_OK:
            return
    if P.CF:
        _cash_flows(P, St, t)
        if St.AI[AI_STATUS] != ST_OK:
            return
    # P7 valuation rows: a wholly missing bar is marked at the last valid close (RT lifecycle)
    _valuation_rows(P, St, W, t)
    # A3: decision-close marks for the decision-time caps (Python's _exp_px): the previous valuation close
    # (RT lifecycle) or the previous raw close; the open on the first bar
    for j in range(P.N):
        W.vexp[j] = (St.PVC[j] if t - 1 >= P.CARRY_FROM[j] else P.MARK_CLOSE[t - 1, j]) if t > P.START else W.vopen[j]
        # a split at this bar: the raw previous close in the new share units (a carried mark is adjusted)
        if P.SPLIT and t - 1 < P.CARRY_FROM[j] and t > P.START:
            r = P.SPLIT_M[t, j]
            if r != 1.0 and r != 0.0:
                W.vexp[j] = W.vexp[j] / r
    o_row = W.vopen
    c_row = W.vclose
    # P10-P11 open exits
    if P.NEED_OPEN_CTX:
        _exposure_context(P, St, W, o_row)
    _open_exits(P, St, W, t)
    if St.AI[AI_STATUS] != ST_OK:
        return
    _update_watermarks(P, St, W, t, False, np.bool_(False), np.bool_(False))
    # P13-P15 open allocation context
    _open_context(P, St, W, t, np.bool_(True), runtime_net_previous)
    if P.EG_N > 0:
        _recompute_eg(P, St, W, W.vexp, np.bool_(False))
    if P.EBA:
        _early_exits(P, St, W, t)
        if St.AI[AI_STATUS] != ST_OK:
            return
    # target mode's NextOpen decisions fill before the allocation; the context is redone
    # after them and after early exits (the loop always redoes it here)
    filled = False
    # fill latency: latent market orders that have waited fill at this bar's open, before
    # the allocation and the intrabar exits (and before target mode's NextOpen decisions)
    if P.LAT > 0:
        if _fill_latent(P, St, W, t):
            filled = True
        if St.AI[AI_STATUS] != ST_OK:
            return
    if P.TGT_ON:
        _tgt_boundary(P, St, W, t, np.int64(TB_NEXT_OPEN))
        if St.AI[AI_STATUS] != ST_OK:
            return
    if filled or P.EBA or P.TGT_ON:
        _open_context(P, St, W, t, np.bool_(False), runtime_net_previous)
    _pass_counts(P, St, W)  # the P15 counts of the main fill pass
    # P16 release mask and the cap book
    _release_mask(P, St, W, t)
    if P.EG_N > 0:
        _recompute_eg(P, St, W, W.vexp, np.bool_(True))
    if P.CAP_ON:
        _recompute_caps(P, St, W, t, W.vexp, np.bool_(True))
    if P.ANY_RT:
        _runtime_setups(P, St, W, t)
    if P.HAS_SCORES:
        _strategy_scores(P, St, W, t)
    # P19-P20 main allocation and materialization; ThisClose cells wait for the close
    if P.NONRT or P.ANY_SSF:
        # the SetupSkip snapshot (Python selectors; a FlatExpr's warnings under RealTest)
        # reads one exposure snapshot per bar; with trackers, [2:4] is the account's view
        # that real strategies read (E.4)
        ol, os_ = _pending_exposure(P, St, t, np.bool_(False))
        W.ss_snap[0] = A[A_LONG_OPEN] + ol
        W.ss_snap[1] = A[A_SHORT_OPEN] + os_
        W.ss_snap[4] = ol  # the orders alone (setupskip_netexp_source order_only)
        W.ss_snap[5] = os_
        if P.HAS_TRK:
            ol, os_ = _pending_exposure(P, St, t, np.bool_(True))
            W.ss_snap[2] = A[A_LONG_OPEN] + ol
            W.ss_snap[3] = A[A_SHORT_OPEN] + os_
            W.ss_snap[6] = ol
            W.ss_snap[7] = os_
    if P.CAT_ON:
        _release_ecat(P, St)
    if P.NONRT:
        n_sched = _allocate_py(P, St, W, t, np.bool_(False))
        ran = False
    else:
        n_sched, ran = _allocate(P, St, W, t, np.bool_(False))
    if St.AI[AI_STATUS] != ST_OK:
        return
    if P.CAT_ON:
        _reserve_ecat(P, St, t, W.sched)
    W.dc_n[0] = 0
    W.dc_n[1] = 0
    W.dc_n[2] = 0
    sel = np.int64(0)
    if P.DEFER:
        sel = np.int64(1)
        for si in range(S):
            W.dc_cash[si] = _strat_cash(P, St, si)  # the loop's _preclose_cash_by_strategy
            W.dc_union[si, :] = False
        n_sched = _defer_split(P, W, n_sched, 0)
    # Wave S: the pass sets the held positions' resting levels at the end of the open phase (_ib_open)
    _fill_creation_time(P, St, W, t, n_sched, np.bool_(False), sel, np.int64(0), np.bool_(True))
    if St.AI[AI_STATUS] != ST_OK:
        return
    if P.CAP_ON and ran:
        _finalize_caps(P, St, W, t, n_sched, np.int64(0), np.bool_(False))
    _update_watermarks(P, St, W, t, False, np.bool_(False), np.bool_(False))
    if P.EXC:
        _excursions(P, St, t)
    if P.TGT_ON:  # target mode: the NextClose, then the ThisClose decisions fill at the close
        _tgt_boundary(P, St, W, t, np.int64(TB_NEXT_CLOSE))
        if St.AI[AI_STATUS] != ST_OK:
            return
        _tgt_boundary(P, St, W, t, np.int64(TB_THIS_CLOSE))
        if St.AI[AI_STATUS] != ST_OK:
            return
    if P.EG_N > 0:
        _recompute_eg(P, St, W, W.vclose, np.bool_(False))
    if P.CAP:
        # the ruin block at the close valuation governs the re-entry and close phases
        _ruin_check(P, St, t, _account_equity(P, St, W, W.vclose))
    # P22-P23 intrabar exits, at the levels set when their orders existed (_ib_open, then each later
    # entry's attached exits after its fill); the later phases read the close context
    A = St.A
    if P.NEED_IB_CTX:
        _exposure_context(P, St, W, c_row)
    _intrabar_exits(P, St, W, t)
    if St.AI[AI_STATUS] != ST_OK:
        return
    if P.PYR:  # DRV2-00: after the intrabar exits, which trade before an add at the close
        _pyramid_adds(P, St, W, t)
        if St.AI[AI_STATUS] != ST_OK:
            return
    if P.DEFER:
        # the deferred re-entry batch keeps the guard as of now (close exits come later)
        for si in range(S):
            for j in range(N):
                W.xgs[si, j] = 1 if _reentry_ok(P, St, si, j) else 0
    # P24 re-entry
    reentry_due = False
    for j in range(N):
        if St.X_ANY[j] != 0:
            reentry_due = True
            break
    if P.HAS_TRK and not reentry_due:
        # a tracker's own exit starts a re-entry pass for that tracker
        for si in range(S):
            if not P.TRK[si]:
                continue
            for j in range(N):
                if I[I_EXITED, si, j] != 0:
                    reentry_due = True
    if reentry_due:
        if P.CAT_ON:
            _release_ecat(P, St)
            if P.DEFER:
                _reserve_ecat(P, St, t, W.dc_union)
        if P.NONRT:
            n_sched = _allocate_py(P, St, W, t, np.bool_(True))
            ran = False
        else:
            n_sched, ran = _allocate(P, St, W, t, np.bool_(True))
        if St.AI[AI_STATUS] != ST_OK:
            return
        _pass_counts(P, St, W)  # the re-entry pass reads the counts after its allocation
        if P.DEFER:
            n_sched = _drop_union(W, n_sched)
        if P.CAT_ON:
            _reserve_ecat(P, St, t, W.sched)
        if P.DEFER:
            n_sched = _defer_split(P, W, n_sched, 1)
        _fill_creation_time(P, St, W, t, n_sched, np.bool_(True), sel, np.int64(1))
        if St.AI[AI_STATUS] != ST_OK:
            return
        if P.CAP_ON and ran:
            _finalize_caps(P, St, W, t, n_sched, np.int64(1), np.bool_(False))
    # P24c volume spill: remainders become or stay working orders
    if P.SPILL:
        _spill_carry(P, St)
    # P25 aging and legacy expiry
    for si in range(S):
        for j in range(N):
            legacy = I[I_P_OWNER_EXP, si, j] < 0
            if I[I_PEND_WAS, si, j] != 0 and I[I_PEND, si, j] != 0 and legacy:
                I[I_PEND_AGE, si, j] += 1
            if P.DEFER:
                W.tc_dead[si, j] = False
            if (P.EOD > 0 and I[I_PEND, si, j] != 0 and I[I_PEND_AGE, si, j] >= P.EOD + P.LAT and legacy
                    and not P.ENTRY_DAY[si]  # F2: a Day order rests until its session ends
                    and not (P.SPILL and F[F_P_UNFILLED, si, j] != 0.0)):  # remainders never expire
                if P.DEFER:
                    W.tc_dead[si, j] = True
                    # tc_sh: the dead order's cap value (shares x order price), read before the prices clear
                    W.tc_sh[si, j] = abs(F[F_P_SHARES, si, j]) * _pending_cap_anchor(P, St, si, j, W.vexp[j])
                    _bounded_dead_capture(P, St, W, t, si, j)
                _clear_pending(St, si, j)
                I[I_P_OWNER_EXP, si, j] = -1
                if P.SPILL:
                    F[F_P_UNFILLED, si, j] = 0.0
    # P25t ThisClose release pass
    if P.DEFER:
        _thisclose_release(P, St, W, t)
        if St.AI[AI_STATUS] != ST_OK:
            return
    _update_watermarks(P, St, W, t, False, np.bool_(True), np.bool_(False))
    if P.COARSE:  # a Daily-only symbol's close is published as its mark at the close phase
        for k in range(P.COARSE_J.shape[0]):
            j = P.COARSE_J[k]
            if P.OK_CLOSE[t, j]:
                W.vclose[j] = P.PHC[t, j]
    if P.PYR and P.PYR_TRAIL > 0.0:
        _pyramid_trail(P, St, W, t)
        if St.AI[AI_STATUS] != ST_OK:
            return
    # P25b close-time exits (ExitTime / ExitStopTime / ExitLimitTime at the close)
    if P.CLOSE_EXITS:
        _exposure_context(P, St, W, c_row)
        _close_exits(P, St, W, t)
        if St.AI[AI_STATUS] != ST_OK:
            return
    # P26 close phase: ThisClose cells admitted before the close fill now
    if P.DEFER:
        ran = _close_phase(P, St, W, t)
        if St.AI[AI_STATUS] != ST_OK:
            return
        if P.SPILL and ran:  # SPILL-3: carry the close remainders
            _spill_carry(P, St)
    # P26l fill latency: the resting latent orders age after the close phase.
    if P.LAT > 0:
        _age_latent(P, St)
    # P26r scheduled rebalance trims (calendar boundary, or every bar in threshold mode)
    if P.REBAL and (P.REBAL_THR_MODE or P.REBAL_BOUND[t]):
        _rebalance(P, St, W, t)
        if St.AI[AI_STATUS] != ST_OK:
            return
    # P26a close carry: funding and per-position financing interest
    if P.FUND:
        _funding_charge(P, St, W, t)
        if St.AI[AI_STATUS] != ST_OK:
            return
    if P.FIN and P.CHARGE[t]:
        _financing_interest(P, St, W, t)
        if St.AI[AI_STATUS] != ST_OK:
            return
    # P26c exit volume cap: drain capped exits' rests at the raw close
    if P.XVP > 0.0:
        _exit_drain(P, St, W, t)
        if St.AI[AI_STATUS] != ST_OK:
            return
    # P26b RT daily settlements
    if P.HAS_SETTLE:
        _settle(P, St, W, t)
        if St.AI[AI_STATUS] != ST_OK:
            return
    # P27 symbol-end liquidation
    if P.LIQ_SYM_END and t < P.D - 1:
        # from REAL_EOD on, only trackers reach their symbols' end of data here
        late = t >= P.REAL_EOD
        for j in range(N):
            if P.SRC_LAST[j] != t:
                continue
            for si in range(S):
                if late and not P.TRK[si]:
                    continue
                _clear_latent(St, si, j)  # the whole latent order
                I[I_PEND, si, j] = 0
                I[I_PEND_AGE, si, j] = 0
                F[F_P_UNFILLED, si, j] = 0.0
                F[F_P_STOP, si, j] = NAN
                F[F_P_LIMIT, si, j] = NAN
                F[F_P_EXTRA, si, j] = NAN
                I[I_P_EXIT, si, j] = 0
                F[F_PX_QPCT, si, j] = 1.0
        for si in range(S):
            if late and not P.TRK[si]:
                continue
            for j in range(N):
                if P.SRC_LAST[j] != t or I[I_ACTIVE, si, j] == 0 or not P.OK_CLOSE[t, j]:
                    continue
                if P.TGT[si]:
                    _tgt_liquidate(P, St, W, t, si, j, float(P.PHC[t, j]), np.int64(KIND_END))
                else:
                    _close(P, St, W, t, si, j, float(P.PHC[t, j]), np.int64(KIND_END), np.bool_(False), 1.0,
                           np.bool_(False))
                if St.AI[AI_STATUS] != ST_OK:
                    return
    # 1d: a held symbol without a bar for 5 sessions: a position closes at the carried close
    # (data_ended); working entry orders stay. P.STALE (row, symbol) by row
    k = np.searchsorted(P.STALE[0], t)
    while k < P.STALE.shape[1] and P.STALE[0, k] == t:
        j = P.STALE[1, k]
        k += 1
        if not W.carried[j]:
            continue
        px = _carried_px(P, W, t, j)
        if not (np.isfinite(px) and px > 0.0):
            continue
        for si in range(S):
            if (t > P.REAL_EOD and not P.TRK[si]) or I[I_ACTIVE, si, j] == 0:
                continue
            if P.TGT[si]:
                _tgt_liquidate(P, St, W, t, si, j, px, np.int64(KIND_DATA_END))
            else:
                _close(P, St, W, t, si, j, px, np.int64(KIND_DATA_END), np.bool_(False), 1.0, np.bool_(False))
            if St.AI[AI_STATUS] != ST_OK:
                return
    # P28 liquidate on end
    # the final row flattens everyone; an earlier REAL_EOD row flattens the real strategies
    if P.LIQ_END and (t == P.D - 1 or t == P.REAL_EOD):
        for si in range(S):
            if t < P.D - 1 and P.TRK[si]:
                continue
            for j in range(N):
                _clear_latent(St, si, j)  # the whole latent order
                I[I_PEND, si, j] = 0
                I[I_PEND_AGE, si, j] = 0
                F[F_P_UNFILLED, si, j] = 0.0
                F[F_P_STOP, si, j] = NAN
                F[F_P_LIMIT, si, j] = NAN
                F[F_P_EXTRA, si, j] = NAN
                I[I_P_EXIT, si, j] = 0
                F[F_PX_QPCT, si, j] = 1.0
        for si in range(S):
            if t < P.D - 1 and P.TRK[si]:
                continue
            for j in range(N):
                if I[I_ACTIVE, si, j] == 0:
                    continue
                if P.OK_CLOSE[t, j]:
                    px = float(P.PHC[t, j])
                elif W.carried[j]:
                    px = _carried_px(P, W, t, j)
                else:
                    continue
                if P.TGT[si]:
                    _tgt_liquidate(P, St, W, t, si, j, px, np.int64(KIND_EOD))
                else:
                    _close(P, St, W, t, si, j, px, np.int64(KIND_EOD), np.bool_(False), 1.0, np.bool_(False))
                if St.AI[AI_STATUS] != ST_OK:
                    return
    if P.CAT_ON:
        _release_ecat(P, St)
    # G4: one warning per gap inside a symbol's data that a position is held over
    k = np.searchsorted(P.GAPS[0], t)
    while k < P.GAPS.shape[1] and P.GAPS[0, k] == t:
        j = P.GAPS[1, k]
        for si in range(S):
            if not P.TRK[si] and I[I_ACTIVE, si, j] != 0 and F[F_SHARES, si, j] != 0.0:
                if not _warn(St, np.int64(H_DATA_GAP), si, j, t, float(P.GAPS[2, k])):
                    return
                break
        k += 1
    # P29 held-close check: strict raises, warn falls back to cash
    held_bad = False
    for si in range(S if P.CHECK_HELD else 0):
        if P.TRK[si]:
            continue
        for j in range(N):
            if I[I_ACTIVE, si, j] == 0 or F[F_SHARES, si, j] == 0.0:
                continue
            c = float(c_row[j])
            if not (np.isfinite(c) and c > 0.0):
                if P.STRICT_HELD:
                    _fail(St, t, np.int64(ST_NONFINITE_CLOSE), np.int64(si * N + j))
                    return
                held_bad = True
                _warn(St, np.int64(H_HELD_CLOSE), si, j, t, c)
    # P30 account mark
    if held_bad:
        eq_close = A[A_CASH]
    else:
        eq_close = _account_equity(P, St, W, c_row)
    if not np.isfinite(eq_close):
        eq_close = A[A_CASH]
    St.EQ[t, 0] = eq_close
    if P.LEDGER and not held_bad:
        mark = eq_close - A[A_CASH]
        if mark - A[A_LEDGER_MARK] != 0.0:
            _ledger(P, St, t, LEDGER_MARK, 0.0, 0.0, mark - A[A_LEDGER_MARK], -1, -1)
        A[A_LEDGER_MARK] = mark
    # P30m maintenance check at the close equity (not on a bar with an unvalued held close)
    if P.MX and not held_bad:
        _maint_check(P, St, W, t, eq_close)
        if St.AI[AI_STATUS] != ST_OK:
            return
    if P.AUDIT and not held_bad and not _audit(P, St, W, t, eq_close):
        _fail(St, t, np.int64(ST_AUDIT), np.int64(0))
        return
    # P32 strategy curves
    _strategy_equity(P, St, W, c_row, W.eqs, W.pnls)
    for si in range(S):
        eq_si = W.eqs[si]
        St.EQ[t, si + 1] = eq_si
        St.NET[t, si] = eq_si if (P.TRK[si] or not P.SHARED) else (eq_si - St.SF[SF_CUM_COMM, si]) + St.SF[SF_TRK_CARRY, si]
        St.SF[SF_PREV_CLOSE_EQ, si] = eq_si
        St.SF[SF_EQ_LIVE, si] = eq_si
        if eq_si >= St.SF[SF_EQ_PEAK, si]:
            St.SF[SF_EQ_PEAK, si] = eq_si
            St.SI[SI_DD_BARS, si] = 0
        else:
            St.SI[SI_DD_BARS, si] += 1
    day = P.PNL_DAY[t] if P.PNL else 0
    if P.PNL:
        St.PP[t] = St.PI
        St.SYM_PROFIT[day] = St.SYM_INCOME
    # Closing position book for reporting (no change to execution state).
    for si in range(S):
        for j in range(N):
            if I[I_ACTIVE, si, j] == 0:
                continue
            side = _eside(P, St, si, j)
            side_index = 0 if side > 0 else 1
            if P.PNL:
                profit = ((float(c_row[j]) - F[F_FILL_EXEC, si, j]) * F[F_SHARES, si, j]) * side * _pv(P, j)
                St.PP[t, si, side_index] += profit
                if not P.TRK[si]:
                    St.SYM_PROFIT[day, j] += profit
            if F[F_SHARES, si, j] != 0.0:
                value = abs(float(F[F_SHARES, si, j])) * float(c_row[j]) * _pv(P, j)
                St.EXP[t, si, side_index] += value
    if P.PNL and t == P.PNL_START - 1:
        St.SYM_BASE[:] = St.SYM_PROFIT[day]
    if St.RINV.size:
        St.RINV[:2] = St.EXP[t].T
    if P.BETA:  # beta_exposure_series: positions at the valuation close, this row's betas
        bn, bg, bu = _beta_exposure(P, St, W, t, c_row,
                                    eq_close if (np.isfinite(eq_close) and eq_close != 0.0) else 0.0,
                                    np.bool_(False))
        St.BX[t, BX_NET] = bn
        St.BX[t, BX_GROSS] = bg
        St.BX[t, BX_UNKNOWN] = bu * eq_close
    if St.FCM.size:
        for si in range(P.S):
            for j in range(P.N):
                if St.I[I_PEND, si, j] == 0 and St.I[I_LAT, si, j] == 0 and St.F[F_P_UNFILLED, si, j] == 0.0:
                    St.FCM[1, si, j] = NAN
    if St.FCH.size:
        for si in range(P.S):
            margin = 0.0
            if St.FCM.size:
                for j in range(P.N):
                    if St.I[I_ACTIVE, si, j] != 0:
                        margin += abs(St.F[F_SHARES, si, j]) * St.FCM[0, si, j]
            St.FCH[t, si] = margin
    if St.FCF.size:  # S.FreeCash: the native futures cash view per scope, the last column Combined
        for si in range(P.S):
            if P.SHARED:
                cash = NAN if P.TRK[si] else St.A[A_CASH]
            else:
                cash = St.SF[SF_CASH, si]
            St.FCF[t, si] = _futures_cash(P, St, W, si, -1, False, cash)
        if P.SHARED:
            cash = St.A[A_CASH]
        else:
            cash = 0.0
            for si in range(P.S):
                if not P.TRK[si]:
                    cash += St.SF[SF_CASH, si]
        St.FCF[t, P.S] = _futures_cash(P, St, W, -1, -1, False, cash)
    if P.RT_STATS:
        flow_rest = P.CF_IN[t]
        flow_per = flow_rest / float(P.CF_K) if P.CF_K > 0 else 0.0
        flow_last = -1
        for si in range(S):
            if not P.TRK[si]:
                flow_last = si
        # each StatsGroup's period profit: its non-tracker members' profits added in member order
        group_profit = np.zeros(St.GRS.shape[1])
        owner_cash = 0.0
        for si in range(S):
            # X1 (543): the statistics advance on the net curve (the shared account's carry included, as
            # RealTest); an owner CashList amount is a deposit, not profit (Row 22). Sizing keeps
            # runtime_net_previous.
            previous = St.NET[t - 1, si] if t > P.START else P.INIT[si]
            profit = St.NET[t, si] - previous
            flowed = False
            if P.OF and not P.TRK[si]:
                flow = _owner_cash_flow(P, si, t)
                profit = profit - flow
                owner_cash += flow
                flowed = flow != 0.0
            if not P.SHARED and not P.TRK[si]:
                flow_share = flow_rest if si == flow_last else flow_per
                flow_rest = flow_rest - flow_share
                profit = profit - flow_share
                flowed = flowed or flow_share != 0.0
            if flowed:
                profit = flow_free_profit(profit, St.NET[t, si], previous)
            allocation = _eq_base(P, St, si)
            if P.RT_COMPOUNDED.size:
                account_previous = St.EQ[t-1, 0] if t > P.START else P.INIT_CAPITAL
                native_start = P.INIT[si] + P.ALLOC_OFF[si]
                code = P.ALLOC_BASIS[si]
                if code == 1 or code == 0 and P.RT_DD_COMPOUNDED[si] and P.COMBINED and not P.TRK[si]:
                    allocation = account_previous
                elif code == 2 or code == 0 and P.RT_DD_COMPOUNDED[si]:
                    allocation = previous + P.ALLOC_OFF[si]
                else:
                    allocation = native_start
                if code != 0:
                    allocation *= P.ALLOC_K[si]
                advance_realtest_statistics(St.SF[SF_RT_STATS:SF_RT_STATS+11, si], profit, allocation, P.RT_COMPOUNDED[si], native_start, P.RT_DD_COMPOUNDED[si])
            else:
                advance_realtest_statistics(St.SF[SF_RT_STATS:SF_RT_STATS+11, si], profit, allocation, P.ALLOC_BASIS[si] != 3)
            for g in range(group_profit.shape[0]):
                if P.GRP_MEM[g, si]:
                    group_profit[g] += profit
        previous = St.EQ[t-1, 0] if t > P.START else P.INIT_CAPITAL
        profit = (eq_close - previous) - P.CF_IN[t] - owner_cash
        if P.CF_IN[t] != 0.0 or owner_cash != 0.0:
            profit = flow_free_profit(profit, eq_close, previous)
        compounded = False
        for si in range(S):
            if P.ALLOC_BASIS[si] != 3:
                compounded = True
        if P.RT_COMPOUNDED.size:
            compounded = False
            drawdown_compounded = False
            for si in range(S):
                if not P.TRK[si]:
                    compounded |= P.RT_COMPOUNDED[si]
                    drawdown_compounded |= P.RT_DD_COMPOUNDED[si]
            allocation = previous if compounded else P.INIT_CAPITAL
            advance_realtest_statistics(St.A[A_RT_STATS:A_RT_STATS+11], profit, allocation, compounded, P.INIT_CAPITAL, drawdown_compounded)
            # the groups' equity statistics: the account's allocation and flags on the group's profit
            for g in range(group_profit.shape[0]):
                advance_realtest_statistics(St.GRS[:, g], group_profit[g], allocation, compounded, P.INIT_CAPITAL,
                                            drawdown_compounded)
        else:
            advance_realtest_statistics(St.A[A_RT_STATS:A_RT_STATS+11], profit, A[A_EQ_BASE], compounded)
            for g in range(group_profit.shape[0]):
                advance_realtest_statistics(St.GRS[:, g], group_profit[g], A[A_EQ_BASE], compounded)
        if P.RT_LAG:
            # the settled statistics of this bar, kept in the loop's ring (read k bars back)
            k = t % St.RTHR.shape[0]
            St.RTH[k] = St.SF[SF_RT_STATS:SF_RT_STATS+11]
            St.RTHA[k] = St.A[A_RT_STATS:A_RT_STATS+11]
            St.RTHG[k] = St.GRS
            St.RTHR[k] = t
    A[A_PREV_CLOSE_EQ] = eq_close
    if P.NC_SCHED:
        # NC-5: a scheduled NextClose sizes from its decision bar's close (RealTest): the
        # open context's allocation bases (_open_context) at this bar's close marks
        nch = St.NCH[0, t]
        cash_mode = P.BASE_CASH and not P.ALLOC_PREV
        n_real = S
        if P.HAS_TRK:
            n_real = 0
            for si in range(S):
                if not P.TRK[si]:
                    n_real += 1
        for si in range(S):
            if not cash_mode:
                nch[si] = W.eqs[si]
            elif not P.SHARED and not P.TRK[si]:
                nch[si] = St.SF[SF_CASH, si]
            else:
                nch[si] = A[A_CASH] / float(S if P.TRK[si] else n_real)
        comb = A[A_CASH] if cash_mode else eq_close
        if P.CAP:
            comb = _eff_cap(P, comb)
            _eff_cap_strat(P, W, nch, nch)
        if P.HAS_ALLOC:
            for si in range(S):
                if P.ALLOC_BASIS[si] != 0:
                    # D1 (543): the net equity at this close, carry included (the loop's net curve)
                    nch[si] = _alloc_value(P, si, comb, St.NET[t, si])
        if P.AMO:  # D.4: the working orders' notional at the valuation close
            comb = comb - _orders_notional(P, St, W.vclose, nch)
        for si in range(S):
            if P.COMBINED and not P.TRK[si] and P.ALLOC_BASIS[si] == 0:
                nch[si] = comb
            St.NCH[1, t, si] = _strat_cash(P, St, si)
    for si in range(S):
        St.SI[SI_PREV_ENTRIES, si] = St.SI[SI_CUR_ENTRIES, si]
        St.SI[SI_PREV_EXITS, si] = St.SI[SI_CUR_EXITS, si]
        St.SI[SI_PREV_WINS, si] = St.SI[SI_CUR_WINS, si]
        St.SI[SI_PREV_LOSSES, si] = St.SI[SI_CUR_LOSSES, si]
        St.SF[SF_PREV_WIN_PCT, si] = St.SF[SF_CUR_WIN_PCT, si]
        St.SF[SF_PREV_LOSS_PCT, si] = St.SF[SF_CUR_LOSS_PCT, si]
        St.SF[SF_PREV_WIN_PCT_ALLOC, si] = St.SF[SF_CUR_WIN_PCT_ALLOC, si]
        St.SF[SF_PREV_LOSS_PCT_ALLOC, si] = St.SF[SF_CUR_LOSS_PCT_ALLOC, si]
    for j in range(N):  # previous_valuation_close_prices for scoped formulas and targets
        if P.CARRY_FROM[j] < P.D:
            St.PVC[j] = W.vclose[j]


@njit(cache=True)
def run_bars(P, St, W, t0, t1):
    """Run bars t0 <= t < t1. Returns a layout.ST_* status."""
    # Wave S's per-bar markers name no bar of this call yet: a fresh scratch's zero bar row would
    # read as levels set on bar 0, and a run restored to t0 must redo that bar's opening levels
    W.ib_at[0] = -1
    W.ib_lv[4, :, :] = -1.0
    worst = P.S * P.N
    for t in range(t0, t1):
        tw = worst if P.TGT_ON else 0  # target fills: ledger events, cost warnings
        if St.AI[AI_NTRADES] + 7 * worst + 8 > St.TR.shape[0] or \
                St.AI[AI_NWARN] + 32 * worst + 16 * tw + 9 > St.WN.shape[0] or \
                (P.LEDGER and St.AI[AI_NLEDGER] + 17 * worst + 12 * tw + 5 * P.S + 8 > St.LG.shape[0]) or \
                (P.MX_LOG and St.AI[AI_NMA] + worst + 8 > St.MA.shape[0]) or \
                (P.TGT_ON and (St.AI[AI_NTD] + 3 * P.S + 8 > St.TD.shape[0]
                               or St.AI[AI_NTS] + 3 * (P.S + 1) * (P.N + 1) + 8 > St.TS.shape[0]
                               or St.AI[AI_NTA] + 3 * worst + 8 > St.TA.shape[0]
                               or St.AI[AI_NTF] + 8 * worst + 8 > St.TF.shape[0]
                               or St.AI[AI_NTE] + St.AI[AI_LOT_LIVE] + 8 * worst + 8 > St.TE.shape[0]
                               or St.AI[AI_LOT_TOP] + 4 * worst + 8 > St.LOT.shape[0])):
            St.AI[AI_STATUS] = ST_GROW
            St.AI[AI_STATUS_BAR] = t
            return ST_GROW
        _bar(P, St, W, t)
        if St.AI[AI_STATUS] != ST_OK:
            return St.AI[AI_STATUS]
    return ST_OK
