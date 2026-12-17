"""Sector rotation with defensive fallback.

Idea: Rotate into a qualified sector and use an explicit defensive sleeve when
no sector is eligible.
Mechanism: Rebalance monthly, filter sector candidates by the 200-day moving
average, rank by 126-day ROC, and activate IEF when the risk-on sleeve is empty.
Knobs: Sector universe, fallback symbol, trend and momentum lookbacks, and
monthly cadence.
Not: A crash hedge, a cash-equivalent guarantee, or a claim of market timing.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy


SECTOR_SYMBOLS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
DEFENSIVE_SYMBOLS = ["IEF"]


def create_strategies() -> list["AdvancedStrategy"]:
    """Create monthly sector rotation plus defensive fallback sleeves."""
    from photontest.advanced_strategy import AdvancedStrategy

    sector_rotation = AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="SectorRotationRiskOn",
        side="long",
        entry_setup="(EndOfMonth == 1) & (C > ma_200)",
        exit_rule="EndOfMonth == 1",
        setup_score="roc_126",
        max_positions=1,
        qty_type="percent",
        quantity=1.0,
        indicators=["ma"],
    )
    sector_rotation.symbols = SECTOR_SYMBOLS

    defensive = AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="DefensiveFallbackIEF",
        side="long",
        entry_setup="Extern(@SectorRotationRiskOn, Shares = 0) & (EndOfMonth == 1)",
        exit_rule="EndOfMonth == 1",
        setup_score="1",
        max_positions=1,
        qty_type="percent",
        quantity=1.0,
    )
    defensive.symbols = DEFENSIVE_SYMBOLS
    return [sector_rotation, defensive]


PORTFOLIO_CONFIG = {
    "name": "SectorRotationWithDefensiveFallback",
    "description": (
        "Rotate monthly into the strongest sector ETF when at least one sector clears "
        "its 200-day trend filter; otherwise allocate to IEF as an explicit defensive sleeve."
    ),
    "strategies": [
        {
            "slippage": "0.0001 * fill_price",
            "name": "SectorRotationRiskOn",
            "side": "long",
            "symbols": SECTOR_SYMBOLS,
            "entry_setup": "(EndOfMonth == 1) & (C > ma_200)",
            "exit_rule": "EndOfMonth == 1",
            "setup_score": "roc_126",
            "max_positions": 1,
            "qty_type": "percent",
            "quantity": 1.0,
            "indicators": ["ma"],
        },
        {
            "slippage": "0.0001 * fill_price",
            "name": "DefensiveFallbackIEF",
            "side": "long",
            "symbols": DEFENSIVE_SYMBOLS,
            "entry_setup": "Extern(@SectorRotationRiskOn, Shares = 0) & (EndOfMonth == 1)",
            "exit_rule": "EndOfMonth == 1",
            "setup_score": "1",
            "max_positions": 1,
            "qty_type": "percent",
            "quantity": 1.0,
        },
    ],
    "data_source": "yfinance:XLB,XLE,XLF,XLI,XLK,XLP,XLU,XLV,XLY,IEF",
    "start_date": "2015-01-01",
    "end_date": "2024-01-01",
    "initial_capital": 100000.0,
    "engine_options": {
        "engine": "advanced_fast",
        "allocator_mode": "fast",
        "shared_cash": True,
        "return_portfolio": True,
    },
}


if __name__ == "__main__":
    from examples.strategy_library._common import (
        ensure_repo_root_on_path,
        load_data_source,
        print_portfolio_results,
    )

    ensure_repo_root_on_path()

    from photontest.engine_advanced_fast import run_backtest_advanced_fast

    print("Loading sector and defensive daily data...")
    data = load_data_source(
        PORTFOLIO_CONFIG["data_source"],
        start=PORTFOLIO_CONFIG["start_date"],
        end=PORTFOLIO_CONFIG["end_date"],
    )
    strategies = create_strategies()
    results = run_backtest_advanced_fast(
        strategies,
        data,
        initial_capital=PORTFOLIO_CONFIG["initial_capital"],
        options=PORTFOLIO_CONFIG["engine_options"],
    )
    if isinstance(results, list):
        print_portfolio_results(results, PORTFOLIO_CONFIG["name"])
    else:
        raise RuntimeError("Expected shared-cash portfolio results for sector rotation example")
