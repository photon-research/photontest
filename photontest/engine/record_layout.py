"""Column numbers and names of the target log that the Rust core returns (``rust_core/src/target.rs`` has the same numbers):
decisions, plan adjustments, fills and closed lot pieces, with the names of their codes."""
from __future__ import annotations

# How a trade was entered or left
(KIND_NONE, KIND_MARKET, KIND_LIMIT, KIND_STOP, KIND_EOD, KIND_END, KIND_PYR_TRAIL, KIND_REBAL_TRIM,
 KIND_EXIT_DRAIN, KIND_MAINT, KIND_DATA_END) = range(11)
KIND_NAMES = ("", "market", "limit", "stop", "eod", "end_of_data", "pyramid_trailing_stop", "rebalance_trim",
              "exit_drain", "maintenance_liquidation", "data_ended")

# Boundaries of a target decision
TB_NAMES = ("next_open", "this_close", "next_close")

# Adjustment reasons; StatsGroup reasons are TA_EREASON = 1 + RT_GROUP_CAP index
R_PLANNED, R_CONSTRAINED, R_INELIGIBLE, R_BELOW = range(4)
R_NAMES = ("planned", "constrained", "ineligible_increase", "below_target_minimum")
R_NO_SHORT = 99  # TA_EREASON: an account model without shorting closed a short target to flat
# Planner errors (the decision records an error)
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

# planner error code -> message(strategy name, symbol names, symbol or metric index)
TGE_MESSAGES = {
    TGE_NET_BOUNDS: lambda name, sym, j: "min_net_exposure cannot exceed max_net_exposure",
    TGE_TARGET: lambda name, sym, j: f"{name}/{sym[j]}: target must be finite, zero, or NaN",
    TGE_PRICE: lambda name, sym, j: f"{sym[j]}: price must be finite and positive",
    TGE_ALLOC: lambda name, sym, j: f"{name}: allocation must be finite and positive",
    TGE_SYMCAP: lambda name, sym, j: "max_symbol_exposure must be finite and nonnegative",
    TGE_CAP: lambda name, sym, j: f"max_{('long', 'short', 'gross')[j]}_exposure must be finite and nonnegative",
    TGE_REDUCTION: lambda name, sym, j: f"{sym[j]}: account cap could not preserve required reduction legs",
    TGE_SNAPSHOT: lambda name, sym, j: f"{sym[j]}: price is required for the account constraint snapshot",
    TGE_EQUITY: lambda name, sym, j: "target planning requires positive finite account equity",
}
BOUND_NAMES = ("max_gross_exposure", "max_long_exposure", "max_short_exposure", "max_net_exposure",
                "min_net_exposure")
