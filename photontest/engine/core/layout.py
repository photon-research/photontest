"""Array layout of the spike's program, carried state and scratch.

Every value the loop carries across bars lives in one of the state arrays
below, indexed by the constants here, so a snapshot is a copy of a handful of
arrays and the kernel can stop and resume at any bar boundary.
"""
from __future__ import annotations

from collections import namedtuple

# Slot planes (S, N) of float64: F[k, si, j]
F_SHARES, F_FILL, F_FILL_EXEC, F_HI, F_LO, F_CHI, F_CLO, F_ENTRY_QTY = range(8)
F_P_STOP, F_P_LIMIT, F_P_EXTRA, F_P_SHARES, F_PX_QPCT, F_P_QREF = range(8, 14)
F_E_COMM, F_E_ALLOC, F_E_QPX, F_E_RAW, F_LAST_PROFIT, F_LAST_BARS = range(14, 20)
F_SX_STOP_PX, F_SX_LIMIT_PX, F_SX_STOP_Q, F_SX_LIMIT_Q, F_TARGET_SH = range(20, 25)
F_HI_PREV, F_LO_PREV, F_CHI_PREV, F_CLO_PREV = range(25, 29)  # per-bar copies
F_LAT_SH = 29  # fill latency: the latent market order's shares (latent_entry_shares)
F_PYR_BEST = 30  # pyramiding: the best fill across the adds (pyramid_best_px)
F_ROLL_ACC = 31  # roll cost: the roll accrued on the open position (roll_accrued_open)
F_FUND_ACC = 32  # funding: the funding accrued on the open position (funding_accrued_open)
F_P_UNFILLED = 33  # volume spill: the signed remainder carried as a working order (pend_entry_unfilled_qty)
F_MAE, F_MFE = 34, 35  # track_excursions: the open trade's worst and best excursion (trade_mae/mfe)
F_TPRIOR, F_TWORK = 36, 37  # target mode: the prior target and the working remainder of a slot
F_LAT_QREF = 38  # fill latency: the latent order's QtyPrice order-price reference (latent_entry_qref)
F_E_FRAC_ALLOC = 39  # frozen sizing allocation for pending/latent or held FillFraction
F_MAE_PREV, F_MFE_PREV = 40, 41  # per-bar copies of F_MAE/F_MFE (intrabar stops read the prior close)
F_E_OPX = 42  # D3: a working order's own price at its fill bar (FillPrice of its attached exits there; not carried)
F_XDRAIN = 43  # fraction of the remaining position still owed on a volume-capped exit
NF = 44

# Slot planes (S, N) of int64: I[k, si, j]
I_ACTIVE, I_BARS_HELD, I_ENTRY_BAR, I_EXIT_NUM, I_PEND, I_PEND_AGE = range(6)
I_P_EXIT, I_P_PRIO, I_P_OWNER_EXP, I_E_KIND, I_SX_STOP_KEY, I_SX_LIMIT_KEY = range(6, 12)
I_REDUCED, I_EXITED, I_WAS_ACTIVE, I_BH_PREV, I_PEND_WAS = range(12, 17)
I_ECAT = 17  # category caps: the category reserved for the slot (state.entry_category)
I_LAT, I_LAT_AGE, I_LAT_SIG = 18, 19, 20  # fill latency: latent_entry, its age, its signal bar
I_PYR_LVL = 21  # pyramiding: adds taken by the position (pyramid_level)
I_MX_PEND, I_MX_ATT = 22, 23  # futures margin: maintenance_exit_pending and its attempts
I_LAST_TR = 24  # the slot's last trade record (a row of TR; -1: none), the loop's last_trade_records
I_TSIDE = 25  # target mode: a target slot's own side (target_state.sides; 0 when flat)
# target mode: the slot's position in the prior_targets, working_orders and lots dicts (-1 absent)
I_TPRIOR_SEQ, I_TWORK_SEQ, I_LOT_SEQ = 26, 27, 28
I_LOT_HEAD, I_LOT_TAIL, I_LOT_N = 29, 30, 31  # target mode: the slot's FIFO lots in the LOT pool
NI = 32

# Per-strategy float64: SF[k, si]
SF_REALIZED, SF_CUM_COMM, SF_EQ_LIVE, SF_EQ_PEAK, SF_PREV_CLOSE_EQ = range(5)
SF_PREV_WIN_PCT, SF_PREV_LOSS_PCT, SF_PREV_WIN_PCT_ALLOC, SF_PREV_LOSS_PCT_ALLOC = range(5, 9)
SF_CUR_WIN_PCT, SF_CUR_LOSS_PCT, SF_CUR_WIN_PCT_ALLOC, SF_CUR_LOSS_PCT_ALLOC = range(9, 13)
SF_EQ_BASE, SF_PNL_OPEN, SF_BUDGET = range(13, 16)  # per-bar values
SF_CASH = 16  # shared_cash=False: the strategy's cash bucket (state.cash_strat)
SF_TRK_CARRY = 17  # position-owner reporting carry (checkpoint key: tracker_analytic_carry)
SF_SS_EQ_BASE = 18  # SetupSkip's Equity per strategy (setupskip_eq_base_strat)
SF_SCORE = 19  # StrategyScore (_strat_scores): static, or the formula's last finite value
SF_RT_STATS = 20  # eleven completed native statistics; only advanced when used
NSF = 31

# Per-strategy int64: SI[k, si]
SI_DD_BARS, SI_NEW_ENTRIES, SI_LAST_BUDGET_OWNER = range(3)
SI_PREV_ENTRIES, SI_PREV_EXITS, SI_PREV_WINS, SI_PREV_LOSSES = range(3, 7)
SI_CUR_ENTRIES, SI_CUR_EXITS, SI_CUR_WINS, SI_CUR_LOSSES = range(7, 11)
NSI = 11

# Account float64: A[k]
A_CASH, A_LONG_OPEN, A_SHORT_OPEN, A_PREV_CLOSE_EQ, A_CORE_PNL = range(5)
A_EQ_OPEN, A_EQ_BASE, A_EQ_MTM, A_SS_EQ_MTM = range(5, 9)
A_CTX_EQ, A_CTX_NE, A_CTX_LE, A_CTX_SE, A_CTX_GE = range(9, 14)
A_NE_OPEN, A_LE_OPEN, A_SE_OPEN, A_GE_OPEN = range(14, 18)  # P15 exposures, read by fills later
A_BUDGET = 18  # capital sizing: the entry budget base (entry_budget_base_combined)
A_LEDGER_MARK = 19  # account ledger audit: the position mark value last recorded
A_EXO = 20  # cumulative exogenous cash (cum_exogenous_carry), read by the audit's side 2
A_LCT = 21  # A[A_LCT + k]: ledger_component_totals[LCT_NAMES[k]] (NaN: key absent)
A_LIQ_CONTRACTS = 25  # futures margin: the contracts named by the one maintenance warning
A_SS_EQ_BASE = 26  # SetupSkip's Equity (setupskip_eq_base_combined; the allocation base unless prev-close)
A_RT_STATS = 27  # eleven account statistics
# R4 / Wave Q2: the opening exposures a resting stop reads (open marks over the open equity), set each bar
A_IB_NE, A_IB_LE, A_IB_SE, A_IB_GE = 38, 39, 40, 41
NA = 42

# Account int64: AI[k]
AI_NEW_ENTRIES, AI_LAST_TEST_OWNER, AI_ORDER_COUNTER = range(3)
AI_NTRADES, AI_NWARN, AI_STATUS, AI_STATUS_BAR, AI_STATUS_DETAIL = range(3, 8)
AI_SIDE2_WARNED = 8  # the audit's one-shot warning without full allocation coverage
AI_BLOCKED, AI_CAP_WARNED = 9, 10  # capital sizing: new_exposure_blocked and its one-shot warning
AI_NLEDGER = 11  # account ledger audit: events recorded in LG
AI_LEV_WARNED = 12  # leverage: the one-shot non-positive buying power warning
AI_LCT_RANK = 13  # AI[AI_LCT_RANK + k]: the key's position in ledger_component_totals (-1: absent)
AI_LIQ_WARNED = 17  # futures margin: the one-shot maintenance warning (_liq_warned)
AI_MX_TERM = 18  # maintenance_terminal_status: 0 None, MX_TERM_UNRESTORABLE, MX_TERM_MAX_ATTEMPTS
AI_MX_ANY = 19  # any maintenance exit pending (kept current wherever the plane changes)
AI_NMA = 20  # maintenance actions recorded in MA
AI_BETA_CON, AI_BETA_MISS = 21, 22  # beta_constraint_counts: constrained_order_count, missing_beta_block_count
# target mode: the dict insertion counter; rows in TD, TA, TF, TE, TS; the LOT pool's high-water
# mark, free list and live lots; adjustments and orders recorded
AI_TSEQ, AI_NTD, AI_NTA, AI_NTF, AI_NTE, AI_NTS = range(23, 29)
AI_LOT_TOP, AI_LOT_FREE, AI_LOT_LIVE, AI_NTADJ, AI_NTORD = range(29, 34)
AI_EQ_ZERO = 34  # the bar's decision equity is zero (A_EQ_MTM then holds the 1.0 divide guard)
NAI = 35

# Stats-group cap book rows: CB[k, g]
CB_POS, CB_NEW, CB_LV, CB_SV = range(4)

# Codes
(KIND_NONE, KIND_MARKET, KIND_LIMIT, KIND_STOP, KIND_EOD, KIND_END, KIND_PYR_TRAIL, KIND_REBAL_TRIM,
 KIND_EXIT_DRAIN, KIND_MAINT, KIND_DATA_END) = range(11)
KIND_NAMES = ("", "market", "limit", "stop", "eod", "end_of_data", "pyramid_trailing_stop", "rebalance_trim",
              "exit_drain", "maintenance_liquidation", "data_ended")
from photontest.realtest_trade_aliases import REALTEST_EXIT_REASON_CODES, REALTEST_ENTRY_SKIP_REASON
NATIVE_EXIT_REASON = tuple(REALTEST_EXIT_REASON_CODES.get(kind, 0) for kind in KIND_NAMES)
NATIVE_ENTRY_SKIP_REASON = REALTEST_ENTRY_SKIP_REASON

CLS_OPEN, CLS_INTRADAY, CLS_CLOSE = 0, 1, 2
ET_NONE, ET_INTRADAY, ET_NEXT_OPEN, ET_THIS_CLOSE, ET_NEXT_CLOSE = range(5)
SEL_REALTEST, SEL_SEQUENTIAL, SEL_TURNS, SEL_GLOBAL = 0, 1, 2, 3
SELECTOR_CODES = {"realtest": SEL_REALTEST, "sequential": SEL_SEQUENTIAL, "turns": SEL_TURNS,
                  "global": SEL_GLOBAL}
ENTRY_TIME_CODES = {None: ET_NONE, "intraday": ET_INTRADAY, "next_open": ET_NEXT_OPEN,
                    "this_close": ET_THIS_CLOSE, "next_close": ET_NEXT_CLOSE}
AMB_DEFAULT, AMB_STOP, AMB_TARGET, AMB_NEITHER = range(4)

ST_OK, ST_GROW, ST_UNSUPPORTED, ST_NONFINITE_CLOSE, ST_AUDIT, ST_VALUE_ERROR = range(6)

# Unsupported-branch details (AI_STATUS_DETAIL)
U_ROUND_TIE, U_NAN_SHARES, U_TRACE, U_WARN_FULL, U_SETUP_SKIP_BATCH = 1, 2, 3, 4, 5
U_NC_SOURCE = 6  # a scheduled NextClose source without its sizing history (the loop raises)
U_BETA_ZERO_EQ = 7  # a beta-constrained candidate with eq_mtm == 0.0 (the loop's float division raises)
U_TARGET_LOTS = 8  # target lots that do not reconcile (the loop raises AssertionError)
U_TARGET_PLAN = 9  # a target plan the loop cannot express (a non-finite quantity: its JSON or rounding raises)
U_PRICED_OUT = 10  # a size-priced cost took a positive fill price to zero or below (the loop refuses it and warns)

# Trade record columns
(TR_SI, TR_ENTRY, TR_EXIT, TR_J, TR_ENTRY_PX, TR_EXIT_PX, TR_RAW_ENTRY, TR_RAW_EXIT,
 TR_SHARES, TR_SIDE, TR_QTY_IN, TR_QTY_OUT, TR_ENTRY_KIND, TR_EXIT_KIND, TR_COMM,
 TR_ENTRY_COMM, TR_EXIT_COMM, TR_PNL, TR_NET_PCT, TR_BARS, TR_BASIS, TR_PARTIAL,
 TR_PV, TR_HAS_FRACTION, TR_FRACTION, TR_REDUCED, TR_TARGET_SH, TR_OPEN_PHASE, TR_ROLL,
 TR_FUND, TR_MAE, TR_MFE) = range(32)
NTR = 32

# Entry quantity types (calc_shares)
QT_SHARES, QT_PERCENT, QT_MONEY, QT_FRACTION = range(4)
QTY_TYPE_CODES = {"shares": QT_SHARES, "share": QT_SHARES, "units": QT_SHARES, "unit": QT_SHARES,
                  "percent": QT_PERCENT, "pct": QT_PERCENT, "money": QT_MONEY, "dollars": QT_MONEY,
                  "$": QT_MONEY, "fraction": QT_FRACTION}

# Account ledger events (account_ledger_audit): LG[k] = (bar, component, cash, pnl, mark, si, j)
LG_BAR, LG_COMP, LG_CASH, LG_PNL, LG_MARK, LG_SI, LG_J = range(7)
NLG = 7
LEDGER_PRINCIPAL, LEDGER_FEE, LEDGER_PNL, LEDGER_MARK, LEDGER_ROLL = range(5)
LEDGER_FUNDING, LEDGER_CASH_CREDIT, LEDGER_MARGIN_DEBIT, LEDGER_SHORT_BORROW, LEDGER_SHORT_PROCEEDS = range(5, 10)
LEDGER_DIV = 10
LEDGER_EXT_FLOW, LEDGER_EXT_FEE = 11, 12
LCT_NAMES = ("cash_interest_credit", "margin_interest_debit", "short_borrow_debit",
             "short_proceeds_interest_credit")  # the interest components, from LEDGER_CASH_CREDIT on
LEDGER_COMPONENTS = ("trade_principal", "fee", "realized_pnl", "mark", "roll_cost", "funding", *LCT_NAMES,
                     "dividend", "external_flow", "external_fee")

# Warning records
W_HANDLER, W_SI, W_J, W_BAR, W_VALUE = range(5)
NW = 5
H_EXIT_STOP_LEVEL, H_EXIT_LIMIT_LEVEL, H_EXIT_RULE_EVAL, H_HELD_CLOSE = range(4)
H_EXIT_STOP_EXPR, H_EXIT_LIMIT_EXPR = 4, 5
H_SLIP_EXPR, H_COMM_EXPR, H_COMM_SUM_EXPR, H_COMM_SUM_ROWS = 6, 7, 8, 9
H_ENTRY_SKIP = 10
H_MAX_SETUPS = 11
H_SIDE2_DEGRADED = 12  # a Python UserWarning, not a runtime warning
H_CAP_RUIN = 13  # a Python UserWarning, not a runtime warning
H_QTY_EXPR, H_QTY_FINAL, H_SETUP_SKIP = 14, 15, 16
H_EXIT_QTY, H_EXIT_STOP_QTY, H_EXIT_LIMIT_QTY = 17, 18, 19  # by exit kind: market, stop, limit
H_GUARD_CAP_LONG, H_GUARD_CAP_SHORT = 20, 21  # an invalid maxlong/maxshortnetexposure cell
H_LEV_BP = 22  # a Python UserWarning, not a runtime warning
H_MAINT = 23  # futures_margin_maintenance
H_STRAT_SCORE = 24  # strategy_score_eval
H_TGT_PRICE = 25  # target_reference_price: a decision held symbols without a reference price
H_DATA_GAP = 26  # G4: a gap inside a held symbol's data (W_VALUE: the gap's last row)
H_TGT_PLAN = 27  # target_plan: a planner error; one row per owner of the batch (W_VALUE: the decision row)
# StatsGroup MaxEntries book: GE[GE_COUNT, g] entries this period, GE[GE_ALLOW, g] allowance (NaN = not yet)
GE_COUNT, GE_ALLOW = 0, 1
SM_NONE, SM_FIXED, SM_SQRT = 0, 1, 2  # slippage models
VG_PASS, VG_POSITIVE, VG_REALTEST = 0, 1, 2  # volume gates

# Futures maintenance: MD[t] = (equity, requirement, status, actions) per bar (status -1: no
# decision); MA[k] = (si, j, quantity), the proposed reductions in order
MD_EQ, MD_REQ, MD_STATUS, MD_NACT = range(4)
NMD = 4
MD_SATISFIED, MD_WARN, MD_ACTIONS, MD_UNRESTORABLE = range(4)
MD_STATUS_NAMES = ("satisfied", "breach_warn_only", "actions_proposed", "unrestorable")
MA_SI, MA_J, MA_QTY = range(3)
NMA = 3
MX_TERM_NAMES = (None, "unrestorable", "max_attempts_exhausted")
MX_TERM_UNRESTORABLE, MX_TERM_MAX_ATTEMPTS = 1, 2

# Benchmark-beta exposure at each bar's close (beta_exposure_series): BX[t] = (net, gross, unknown notional)
BX_NET, BX_GROSS, BX_UNKNOWN = range(3)

# Legacy MaxSameCat book CC[c] (cat_counts); exposure-group book EG[EG_L | EG_S, g]
EG_L, EG_S = 0, 1

# Target mode (position_mode="target"). Boundaries; target units of the planner.
TB_NEXT_OPEN, TB_THIS_CLOSE, TB_NEXT_CLOSE = 0, 1, 2
TB_NAMES = ("next_open", "this_close", "next_close")
TU_SHARES, TU_VALUE, TU_WEIGHT = 0, 1, 2
TU_CODES = {"shares": TU_SHARES, "value": TU_VALUE, "money": TU_VALUE, "amount": TU_VALUE,
            "percent": TU_WEIGHT, "weight": TU_WEIGHT, "fraction": TU_WEIGHT}
# Planner scratch: candidate floats CF[k, CF_*] and ints CI[k, CI_*]
CF_PROJ, CF_TGT, CF_REQ, CF_RND, CF_APP, CF_FAPP, CF_CLOSE, CF_OPEN = range(8)
NCF = 8
CI_S, CI_J, CI_ELIG, CI_REASON = range(4)
NCI = 4
# Adjustment reasons; StatsGroup reasons are TA_EREASON = 1 + RT_GROUP_CAP index
R_PLANNED, R_CONSTRAINED, R_INELIGIBLE, R_BELOW = range(4)
R_NAMES = ("planned", "constrained", "ineligible_increase", "below_target_minimum")
R_NO_SHORT = 99  # TA_EREASON: an account model without shorting closed a short target to flat
# Planner errors (the decision records an error); TGE_UNSUP stops the kernel
(TGE_NONE, TGE_NET_BOUNDS, TGE_TARGET, TGE_PRICE, TGE_ALLOC, TGE_SYMCAP, TGE_CAP, TGE_REDUCTION,
 TGE_SNAPSHOT, TGE_UNSUP) = range(10)
TGE_EQUITY = 10  # TGT-6: non-positive planning capital (the loop's error decision, a ValueError)
# Account-cap reasons of an external net (0: none)
XR_NAMES = ("", "exposure_cap", "max_invested", "max_long_invested", "max_short_invested", "min_free_cash", "cash_at_fill", "max_long_net_exposure", "max_short_net_exposure", "max_gross_exposure", "max_net_exposure", "max_symbol_exposure", "max_long_exposure", "max_short_exposure", "min_net_exposure",
            "capital_sizing_equity_nonpositive")  # 15: Rust only, a NextOpen batch at nonpositive open equity
# Decisions TD[k]: bar, boundary, tracker batch (-1: account), status (0 planned, 1 error), error code,
# error strategy and symbol, capital, adjustment / order / suppression counts, the batch's strategies
# (TS[TD_S0 : TD_S0 + TD_SN]), its first plan adjustment in TA, the five planner residuals (NaN: none)
(TD_BAR, TD_BND, TD_TRK, TD_STATUS, TD_ERR, TD_ES, TD_EJ, TD_CAP, TD_NADJ, TD_NORD, TD_NSUP, TD_S0, TD_SN,
 TD_A0, TD_R0) = range(15)
TD_H0, TD_HN = 20, 21  # the symbols held without a reference price (TS[TD_H0 : TD_H0 + TD_HN])
NTD = 22
# Plan adjustments TA[k] in plan order: the plan's values, then (TA_EXEC) the effective adjustment the
# execution kept, and its context
(TA_DEC, TA_SI, TA_J, TA_PROJ, TA_TGT, TA_REQ, TA_APP, TA_CLOSE, TA_OPEN, TA_REASON, TA_EXEC, TA_EAPP,
 TA_ECLOSE, TA_EOPEN, TA_EREASON, TA_REF, TA_RAWPX, TA_RAWT, TA_ALLOC, TA_ACT, TA_WORK, TA_BROKER,
 TA_BAFTER, TA_XR) = range(24)
NTA = 24
# Fills TF[k]: attribution (TF_ADJ: its TA row, -1 a working order), external net, liquidation
TFK_ATTR, TFK_EXT, TFK_LIQ = 0, 1, 2
(TF_KIND, TF_DEC, TF_ADJ, TF_SI, TF_J, TF_BAR, TF_Q, TF_FPX, TF_XPX, TF_COMM, TF_REQ, TF_REM, TF_CLOSED,
 TF_OPENED, TF_REAL, TF_NCOMP, TF_XKIND) = range(17)
NTF = 17
# Closed lot pieces (TargetTradeEpisode) EP[k]
(EP_SI, EP_J, EP_SIDE, EP_Q, EP_EPX, EP_XPX, EP_OBAR, EP_CBAR, EP_GROSS, EP_ECOMM, EP_XCOMM, EP_DIV) = range(12)
NEP = 12
# The lot pool LOT[k] (TargetLot, and the next lot of the slot, -1 last)
LT_SIDE, LT_Q, LT_FPX, LT_XPX, LT_BAR, LT_COMM, LT_NEXT, LT_DIV = range(8)
NLT = 8

State = namedtuple("State", ["F", "I", "SF", "SI", "A", "AI", "CB", "GE", "CC", "EG", "MK", "X_ANY", "OF", "DVA", "DVT", "BN", "BS", "BY", "BC", "BF", "ZM",
                             "EQ", "NET", "TR", "WN", "HANDLED", "LG", "MD", "MA", "NCH", "BX", "PVC",
                             "TD", "TA", "TF", "TE", "TS", "LOT", "EXP", "TV_IN", "TV_TR", "TV_REASON", "PXS", "PXL", "PXS_ROW", "PXL_ROW", "RINV", "GRS", "RTH", "RTHA", "RTHG", "RTHR", "DIV_REPORT", "FCM", "FCH", "FCF", "IH", "PI", "PP", "FLOW", "SYM_BASE", "SYM_INCOME", "SYM_PROFIT", "RF"])

CARRIED = ("PI", "PP", "FLOW", "SYM_BASE", "SYM_INCOME", "SYM_PROFIT", "RF", "DIV_REPORT", "FCM", "FCH", "FCF", "IH", "RINV",
           "GRS", "RTH", "RTHA", "RTHG", "RTHR", "PXS", "PXL", "PXS_ROW", "PXL_ROW", "TV_IN", "TV_REASON", "BN", "BS", "BY", "BC", "BF", "ZM", "DVA", "OF", "F", "I", "SF", "SI", "A", "AI", "CB", "GE", "CC", "EG", "MK", "X_ANY", "EQ", "NET", "EXP",
           "HANDLED", "MD", "NCH", "BX", "PVC")
# Growing logs and pools (the snapshots copy them too)
LOGS = ("TV_TR", "DVT", "TR", "WN", "LG", "MA", "TD", "TA", "TF", "TE", "TS", "LOT")
