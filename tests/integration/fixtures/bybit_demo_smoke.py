"""Minimal strategy for Bybit demo E2E smoke tests.

Designed to:
- generate a small entry (0.001 BTC) on the first run
- generate an exit on the next run (if position exists)

This is intentionally simple and deterministic to exercise the live stack.
"""
from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy

DEFAULT_SYMBOLS = ["BTC/USDT:USDT"]

def create_strategies(symbols: list[str] | None = None) -> list["AdvancedStrategy"]:
    from photontest.advanced_strategy import AdvancedStrategy
    strategy = AdvancedStrategy(
        name="BybitDemoSmoke",
        side="long",
        entry_setup="rsi_14 < 100",
        exit_rule="bars_held >= 0",
        setup_score="-rsi_14",
        max_positions=1,
        qty_type="shares",
        quantity=0.001,
        indicators=["rsi"],
    )
    strategy.symbols = list(symbols if symbols is not None else DEFAULT_SYMBOLS)
    return [strategy]

