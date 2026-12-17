"""Core-satellite portfolio with capped volatility-aware sleeves.

Idea: Combine a trend-filtered SPY core, a sector momentum satellite, and a
defensive sleeve in a shared-cash portfolio.
Mechanism: Rebalance monthly, cap each sleeve, scale the satellite with a
range-based size expression, and use an explicit cross-strategy empty check.
Knobs: Sleeve weights, sector universe, lookbacks, size clamps, and cadence.
Not: A full portfolio optimizer, strict realized-volatility targeting engine,
or claim that the fixed sleeves reduce risk.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy


CORE_SYMBOLS = ["SPY"]
SATELLITE_SYMBOLS = ["XLK", "XLY", "XLV", "XLP", "XLU", "XLI"]
DEFENSIVE_SYMBOLS = ["IEF"]


def create_strategies() -> list["AdvancedStrategy"]:
    """Create core, satellite, and defensive sleeves."""
    from photontest.advanced_strategy import AdvancedStrategy

    core = AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="CoreTrendSPY",
        side="long",
        entry_setup="(EndOfMonth == 1) & (C > ma_200)",
        exit_rule="EndOfMonth == 1",
        qty_type="percent",
        quantity=0.60,
        indicators=["ma"],
    )
    core.symbols = CORE_SYMBOLS

    satellite = AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="SatelliteSectorMomentum",
        side="long",
        entry_setup="(EndOfMonth == 1) & (C > ma_200)",
        exit_rule="(EndOfMonth == 1) | (C < ma_200)",
        setup_score="0.7 * roc_126 + 0.3 * roc_63",
        max_positions=1,
        qty_type="percent",
        quantity=0.20,
        quantity_expr="min(0.25, max(0.08, 0.12 / max(0.10, (H - L) / C * 7.9373)))",
        indicators=["ma"],
    )
    satellite.symbols = SATELLITE_SYMBOLS

    defensive = AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="DefensiveIEF",
        side="long",
        entry_setup="Extern(@CoreTrendSPY, Shares = 0) & (EndOfMonth == 1)",
        exit_rule="EndOfMonth == 1",
        qty_type="percent",
        quantity=0.75,
    )
    defensive.symbols = DEFENSIVE_SYMBOLS
    return [core, satellite, defensive]


PORTFOLIO_CONFIG = {
    "name": "CoreSatelliteVolTarget",
    "description": (
        "Monthly core-satellite portfolio with a 60% SPY core, a volatility-aware "
        "sector momentum satellite, and an IEF defensive sleeve when the core trend filter is off."
    ),
    "strategies": [
        {
            "slippage": "0.0001 * fill_price",
            "name": "CoreTrendSPY",
            "side": "long",
            "symbols": CORE_SYMBOLS,
            "entry_setup": "(EndOfMonth == 1) & (C > ma_200)",
            "exit_rule": "EndOfMonth == 1",
            "qty_type": "percent",
            "quantity": 0.60,
            "indicators": ["ma"],
        },
        {
            "slippage": "0.0001 * fill_price",
            "name": "SatelliteSectorMomentum",
            "side": "long",
            "symbols": SATELLITE_SYMBOLS,
            "entry_setup": "(EndOfMonth == 1) & (C > ma_200)",
            "exit_rule": "(EndOfMonth == 1) | (C < ma_200)",
            "setup_score": "0.7 * roc_126 + 0.3 * roc_63",
            "max_positions": 1,
            "qty_type": "percent",
            "quantity": 0.20,
            "quantity_expr": "min(0.25, max(0.08, 0.12 / max(0.10, (H - L) / C * 7.9373)))",
            "indicators": ["ma"],
        },
        {
            "slippage": "0.0001 * fill_price",
            "name": "DefensiveIEF",
            "side": "long",
            "symbols": DEFENSIVE_SYMBOLS,
            "entry_setup": "Extern(@CoreTrendSPY, Shares = 0) & (EndOfMonth == 1)",
            "exit_rule": "EndOfMonth == 1",
            "qty_type": "percent",
            "quantity": 0.75,
        },
    ],
    "data_source": "yfinance:SPY,IEF,XLK,XLY,XLV,XLP,XLU,XLI",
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

    print("Loading core, satellite, and defensive data...")
    data = load_data_source(
        PORTFOLIO_CONFIG["data_source"],
        start=PORTFOLIO_CONFIG["start_date"],
        end=PORTFOLIO_CONFIG["end_date"],
    )
    results = run_backtest_advanced_fast(
        create_strategies(),
        data,
        initial_capital=PORTFOLIO_CONFIG["initial_capital"],
        options=PORTFOLIO_CONFIG["engine_options"],
    )
    if isinstance(results, list):
        print_portfolio_results(results, PORTFOLIO_CONFIG["name"])
    else:
        raise RuntimeError("Expected shared-cash portfolio results for core-satellite showcase")
