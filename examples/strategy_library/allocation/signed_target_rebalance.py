"""Signed target allocation with practical rebalance deadbands.

The strategy holds 60% long above a slow trend, 20% short below it, and flat
when the signal is unavailable. Target mode changes the existing position at
each decision boundary instead of creating independent entry/exit trades.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from __future__ import annotations

from photontest.advanced_strategy import AdvancedStrategy


def create_strategy() -> AdvancedStrategy:
    return AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="SignedTrendTarget",
        side="long",
        entry_setup="",
        exit_rule="",
        position_mode="target",
        quantity_expr="If(C > MA(C, 100), 0.60, -0.20)",
        qty_type="weight",
        entry_time="next_open",
        exit_time="next_open",
    )


ENGINE_OPTIONS = {
    "target_policy": {
        "min_delta_weight": 0.005,
        "min_trade_value": 250.0,
    },
    "max_symbol_exposure": 0.60,
    "max_gross_exposure": 1.00,
    "max_net_exposure": 1.00,
}
