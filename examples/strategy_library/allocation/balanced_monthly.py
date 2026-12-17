"""Balanced Allocation - Monthly Rebalance.

Idea: Keep equal fixed weights across a small diversified ETF set.
Mechanism: Enter and exit each sleeve on the monthly schedule when its trend
and momentum filters pass.
Knobs: Symbols, equal weights, moving-average and ROC lookbacks, and cadence.
Not: A true drift-band allocator, optimizer, or evidence of allocation skill.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy

# Default symbols for balanced allocation
DEFAULT_SYMBOLS = ["SPY", "TLT", "GLD", "VNQ"]
WEIGHT_PER_ASSET = 0.25  # Equal weight

def create_strategy(symbol: str, weight: float = WEIGHT_PER_ASSET) -> "AdvancedStrategy":
    """Create strategy for a single asset in the balanced portfolio."""
    from photontest.advanced_strategy import AdvancedStrategy
    strategy = AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name=f"Balanced_{symbol}",
        side="long",
        entry_setup="(EndOfMonth == 1) & (C > ma_200) & (roc_63 > 0)",
        exit_rule="(EndOfMonth == 1) & ((C < ma_200) | (roc_21 < 0))",
        setup_score="roc_63",
        max_positions=1,
        qty_type="percent",
        quantity=weight,
        indicators=["ma", "roc"],
    )
    strategy.symbols = [symbol]
    return strategy

def create_strategies(symbols: list[str] = None) -> list["AdvancedStrategy"]:
    """Create balanced allocation strategies for all symbols."""
    symbols = symbols or DEFAULT_SYMBOLS
    weight = 1.0 / len(symbols)
    return [create_strategy(sym, weight) for sym in symbols]

# GUI Preset configuration
PORTFOLIO_CONFIG = {
    "name": "BalancedAllocationMonthly",
    "description": "Trend-aware fixed-weight allocation across SPY/TLT/GLD/VNQ with monthly momentum checks",
    "strategies": [
        {"slippage": "0.0001 * fill_price", "name": f"Balanced_{sym}", "side": "long",
         "symbols": [sym],
         "entry_setup": "(EndOfMonth == 1) & (C > ma_200) & (roc_63 > 0)",
         "exit_rule": "(EndOfMonth == 1) & ((C < ma_200) | (roc_21 < 0))",
         "setup_score": "roc_63",
         "indicators": ["ma", "roc"],
         "max_positions": 1, "qty_type": "percent", "quantity": 0.25}
        for sym in DEFAULT_SYMBOLS
    ],
    "data_source": "yfinance:SPY,TLT,GLD,VNQ",
    "start_date": "2015-01-01",
    "end_date": "2024-01-01",
    "initial_capital": 100000.0,
    "engine_options": {"engine": "advanced_fast", "allocator_mode": "fast", "shared_cash": True},
}

if __name__ == "__main__":
    from examples.strategy_library._common import ensure_repo_root_on_path, load_yfinance_data, print_named_results
    ensure_repo_root_on_path()
    from photontest.engine_advanced_fast import run_backtest_advanced_fast
    
    print("Loading data...")
    data = load_yfinance_data(DEFAULT_SYMBOLS, start="2015-01-01", end="2024-01-01")
    print(f"Loaded {len(data)} rows for {data.index.get_level_values('symbol').nunique()} symbols")
    
    strategies = create_strategies()
    print(f"Running {len(strategies)} strategies...")
    
    results = run_backtest_advanced_fast(
        strategies, data,
        initial_capital=100000,
        options={"allocator_mode": "fast", "shared_cash": True, "return_portfolio": True}
    )
    
    # Print per-strategy and combined results
    print_named_results(results, strategies, "BalancedAllocationMonthly")

