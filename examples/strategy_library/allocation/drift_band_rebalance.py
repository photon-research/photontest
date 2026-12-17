"""Balanced Allocation - Drift Band Rebalance approximation.

Idea: Demonstrate a fixed-weight allocation recipe with a drift-band-shaped
parameter surface.
Mechanism: The shipped rule uses a monthly trend and momentum check as a
deterministic proxy for sleeve rebalancing.
Knobs: Symbols, target weights, drift threshold input, and indicator lookbacks.
Not: A genuine position-weight drift calculator or a claim of lower turnover.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy

# Default symbols for balanced allocation
DEFAULT_SYMBOLS = ["SPY", "TLT", "GLD"]
TARGET_WEIGHT = 0.333  # Equal weight for 3 assets
DRIFT_THRESHOLD = 0.05  # 5% drift triggers rebalance

def create_strategy(symbol: str, target_weight: float = TARGET_WEIGHT, 
                   drift_pct: float = DRIFT_THRESHOLD) -> "AdvancedStrategy":
    """Create drift-band rebalance strategy for a single asset.
    
    Entry: When position is underweight (current < target - drift)
    Exit: When position is overweight (current > target + drift)
    
    Note: This is a simplified approximation. True drift-band rebalancing
    would require position-level weight tracking which is handled differently
    in real portfolios.
    """
    # Approximation: Use monthly check as a proxy for drift evaluation
    # In practice, we check at month-end and rebalance if needed
    from photontest.advanced_strategy import AdvancedStrategy
    strategy = AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name=f"DriftBand_{symbol}",
        side="long",
        entry_setup="(EndOfMonth == 1) & (C > ma_200) & (roc_63 > 0)",
        exit_rule="(EndOfMonth == 1) & ((C < ma_200) | (roc_21 < 0))",
        setup_score="roc_63",
        max_positions=1,
        qty_type="percent",
        quantity=target_weight,
        indicators=["ma", "roc"],
    )
    strategy.symbols = [symbol]
    return strategy

def create_strategies(symbols: list[str] = None, 
                     drift_threshold: float = DRIFT_THRESHOLD) -> list["AdvancedStrategy"]:
    """Create drift-band allocation strategies for all symbols."""
    symbols = symbols or DEFAULT_SYMBOLS
    weight = 1.0 / len(symbols)
    return [create_strategy(sym, weight, drift_threshold) for sym in symbols]

# GUI Preset configuration
PORTFOLIO_CONFIG = {
    "name": "BalancedAllocationDriftBand",
    "description": "Trend-aware fixed-weight allocation (SPY/TLT/GLD) with a drift-band-inspired monthly check",
    "strategies": [
        {"slippage": "0.0001 * fill_price", "name": f"DriftBand_{sym}", "side": "long",
         "symbols": [sym],
         "entry_setup": "(EndOfMonth == 1) & (C > ma_200) & (roc_63 > 0)",
         "exit_rule": "(EndOfMonth == 1) & ((C < ma_200) | (roc_21 < 0))",
         "setup_score": "roc_63",
         "indicators": ["ma", "roc"],
         "max_positions": 1, "qty_type": "percent", "quantity": round(1/len(DEFAULT_SYMBOLS), 3)}
        for sym in DEFAULT_SYMBOLS
    ],
    "data_source": "yfinance:SPY,TLT,GLD",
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
    
    print_named_results(results, strategies, "BalancedAllocationDriftBand")

