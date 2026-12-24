"""A generic futures target book for the paper example (``futures_target_paper.yaml``).

A textbook trend rule on two micro index futures: hold 40% of equity long while the close is above its
50-day average, 20% short otherwise, sized in whole contracts of price x point value. It trades the
continuous research symbols; live trades the broker's dated contracts behind them (photontest_live
README, "Futures books"). A teaching example, not a recommended strategy.
"""

from __future__ import annotations

from photontest import AdvancedStrategy

SYMBOLS = ["MES.n.0", "MNQ.n.0"]
INSTRUMENTS = {
    "MES.n.0": {"root": "MES", "point_value": 5, "roll_days_before_expiry": 7},
    "MNQ.n.0": {"root": "MNQ", "point_value": 2, "roll_days_before_expiry": 7},
}


def paper_book() -> list[AdvancedStrategy]:
    return [AdvancedStrategy(
        name="index_trend", side="long", entry_setup="", exit_rule="", position_mode="target",
        quantity_expr="If(C > MA(C, 50), 0.40, -0.20)", qty_type="weight",
        entry_time="next_open", exit_time="next_open", symbols=list(SYMBOLS),
    )]
