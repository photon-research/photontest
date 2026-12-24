"""Authoritative disposition of RealTest strategy elements at import time.

An element is either mapped to executable Photon semantics, retained only in
the preserved ``realtest_source`` payload, or rejected. Unknown elements are
rejected as well: accepting a new economic control by omission is unsafe.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


StrategyElementDisposition = Literal["mapped", "metadata", "unsupported"]


@dataclass(frozen=True)
class RealTestStrategyElement:
    name: str
    disposition: StrategyElementDisposition
    reason: str


def _entries(
    disposition: StrategyElementDisposition,
    reason: str,
    names: tuple[str, ...],
) -> dict[str, RealTestStrategyElement]:
    return {
        name.lower(): RealTestStrategyElement(name, disposition, reason)
        for name in names
    }


REALTEST_STRATEGY_ELEMENTS: dict[str, RealTestStrategyElement] = {
    **_entries(
        "mapped",
        "mapped to the executable Photon strategy or engine-option contract",
        (
            "Ambiguity", "Commission", "DailySetup", "EntryLimit", "EntrySetup", "EntryStop",
            "EntryTime", "ExitLimit", "ExitLimitTime", "ExitRule", "ExitStop",
            "ExitStopTime", "ExitTime", "LimitExtra", "MaxPerTurn", "MaxPositions",
            "MaxSetups", "MaxEntries", "PriceRound", "QtyRound", "QtyType", "Quantity", "Reduce",
            "SetupScore", "SetupSkip", "EntrySkip", "Side", "Slippage", "StrategyScore", "Using",
            "DynamicSizing", "EntryScore", "EntryTradeValue", "ExitTradeValue", "ExitLimitQty", "ExitQty", "ExitStopQty",
            "QtyFinal", "Compounded", "StartPercent", "Allocation", "MaxExposure", "MaxGrossExp", "MaxInvested",
            "MaxLongExp", "MaxLongInv", "MaxNetExp", "MaxNewPos", "MaxSameSym",
            "MaxShortExp", "MaxShortInv", "MinNetExp", "MinFreeCash", "BarSize",
            "Category", "MaxSameCat", "MarkToMarket", "QtyPrice",
            "AllowMissingBar", "AllowNoVolume", "OpenSlip", "CloseSlip", "LimitSlip", "StopSlip", "IgnoreDividends", "FeesList", "CashList", "CashInOut",
            "MaxNetInv", "MinNetInv", "MaxNewExp", "MaxNewInv", "MaxSymExp", "MaxCatExp", "MaxCatInv",
            "FuturesMargin", "RollCost",
        ),
    ),
    **_entries(
        "metadata",
        "preserved in realtest_source but does not alter Photon execution",
        ("DebugEntry", "DebugExit", "DebugTargetStop", "Notes", "OrderExtra", "OrderNote",
         *(f"OrderExtra{n}" for n in range(1, 10))),
    ),
    "tracker": RealTestStrategyElement(
        "Tracker",
        "mapped",
        "Visible/Hidden retain the original and add a tracker; True is a Photon standalone-tracker extension; False/None disable tracking",
    ),
    "weights": RealTestStrategyElement(
        "Weights",
        "mapped",
        "Photon extension (Rust core): the strategy trades the weights of the Node it names; it stands "
        "for DynamicSizing: True, QtyType: Weight and the target fields",
    ),
    "targetnextopen": RealTestStrategyElement(
        "TargetNextOpen",
        "mapped",
        "PhotonTest extension (Rust core, backtests): with DynamicSizing: True and TargetThisClose, the target the "
        "strategy trades to at the next open (target_events next_open); NaN holds through the open",
    ),
    "targetthisclose": RealTestStrategyElement(
        "TargetThisClose",
        "mapped",
        "PhotonTest extension (Rust core, backtests): with DynamicSizing: True and TargetNextOpen, the target the "
        "strategy trades to at this close (target_events this_close)",
    ),
    "entryskipeachbar": RealTestStrategyElement(
        "EntrySkipEachBar",
        "mapped",
        "Photon extension: True re-checks EntrySkip on every test-clock bar a resting entry waits (values at the "
        "previous bar's close) and cancels the order when it holds; without it EntrySkip is checked once",
    ),
    **_entries(
        "unsupported",
        "has no exact end-to-end Photon execution mapping",
        (
            "CalendarSym",
            "Collateral", "CommCurrency",
                        "ExitScore", "FeesInOut",
            "GreedyScoring", "HolidayList",
            "MaxGrossInv", "MaxSymInv", "OrdersFile",
            "OrdersMktAsLmtPct",
            "TLAdjusted", "TLAdoptPos", "TLDateFmt", "TLDelim", "TLEndDate",
            "TLFields", "TLIgnoreRules", "TLNumFmt", "TLStratName", "TLTimeShift",
            "TradeList",
        ),
    ),
}


def strategy_element_disposition(name: str) -> RealTestStrategyElement | None:
    return REALTEST_STRATEGY_ELEMENTS.get(str(name).strip().lower())


def official_strategy_element_names() -> tuple[str, ...]:
    return tuple(sorted(item.name for item in REALTEST_STRATEGY_ELEMENTS.values()))
