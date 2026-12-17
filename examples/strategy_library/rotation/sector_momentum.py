"""Sector Rotation Momentum.

Idea: Allocate across the strongest members of a bounded sector ETF universe.
Mechanism: Rebalance monthly, rank sectors by 60-day ROC, and hold the top N
with equal weights.
Knobs: Sector symbols, top-N count, momentum lookback, and rebalance cadence.
Not: A sector forecast, a defensive overlay, or a claim that relative strength
will persist.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy

# Sector ETFs
DEFAULT_SYMBOLS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP"]
TOP_N = 3  # Hold top 3 sectors

def create_strategy(symbols: list[str] = None, top_n: int = TOP_N) -> "AdvancedStrategy":
    """Create sector rotation momentum strategy."""
    from photontest.advanced_strategy import AdvancedStrategy
    symbols = symbols or DEFAULT_SYMBOLS
    strategy = AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="SectorRotation",
        side="long",
        # Entry: Monthly rebalance, rank by momentum
        entry_setup="EndOfMonth == 1",
        # Exit: Monthly rebalance
        exit_rule="EndOfMonth == 1",
        # Rank by 3-month momentum (higher = better)
        setup_score="roc_60",
        max_positions=top_n,
        qty_type="percent",
        quantity=1.0 / top_n,  # Equal weight among selected
    )
    strategy.symbols = symbols
    return strategy

# GUI Preset configuration
PORTFOLIO_CONFIG = {
    "name": "SectorRotationMomentum",
    "description": "Monthly rotation into top 3 momentum sectors (XLK, XLF, XLE, etc.)",
    "strategies": [
        {"slippage": "0.0001 * fill_price", "name": "SectorRotation", "side": "long",
         "entry_setup": "EndOfMonth == 1",
         "exit_rule": "EndOfMonth == 1",
         "setup_score": "roc_60", "max_positions": 3,
         "qty_type": "percent", "quantity": 0.33,
         "indicators": ["roc"]},
    ],
    "data_source": "yfinance:XLK,XLF,XLE,XLV,XLI,XLY,XLP",
    "start_date": "2015-01-01",
    "end_date": "2024-01-01",
    "initial_capital": 100000.0,
    "engine_options": {"engine": "advanced_fast", "allocator_mode": "fast"},
}

if __name__ == "__main__":
    from examples.strategy_library._common import ensure_repo_root_on_path, load_yfinance_data, print_results
    ensure_repo_root_on_path()
    from photontest.engine_advanced_fast import run_backtest_advanced_fast
    
    print("Loading sector ETF data...")
    data = load_yfinance_data(DEFAULT_SYMBOLS, start="2015-01-01", end="2024-01-01")
    print(f"Loaded {len(data)} rows for {data.index.get_level_values('symbol').nunique()} sectors")
    
    strategy = create_strategy()
    print(f"Running {strategy.name} (top {TOP_N} sectors)...")
    
    result = run_backtest_advanced_fast(
        strategy, data,
        initial_capital=100000,
        options={"allocator_mode": "fast"}
    )
    print_results(result, strategy.name)

