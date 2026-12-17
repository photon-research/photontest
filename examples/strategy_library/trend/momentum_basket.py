"""Large Cap Momentum Basket.

Idea: Hold the strongest members of a bounded large-cap ETF basket.
Mechanism: Require price above the 50-day moving average and positive 20-day
ROC, then rank candidates by that ROC.
Knobs: Symbols, maximum positions, lookbacks, and per-position weight.
Not: A claim that momentum persists, a market-cap model, or a complete risk
management system.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy

# Large-cap ETFs
DEFAULT_SYMBOLS = ["SPY", "QQQ", "DIA", "IWB", "VTI"]
MAX_POSITIONS = 3

def create_strategy(symbols: list[str] = None, max_pos: int = MAX_POSITIONS) -> "AdvancedStrategy":
    """Create large-cap momentum basket strategy."""
    from photontest.advanced_strategy import AdvancedStrategy
    symbols = symbols or DEFAULT_SYMBOLS
    strategy = AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="MomentumBasket",
        side="long",
        # Entry: Price above 50-day MA AND positive 20-day momentum
        entry_setup="(C > ma_50) & (roc_20 > 0)",
        # Exit: Price below 50-day MA OR momentum turns negative
        exit_rule="(C < ma_50) | (roc_20 < -5)",
        # Rank by momentum strength
        setup_score="roc_20",
        max_positions=max_pos,
        qty_type="percent",
        quantity=0.30,
    )
    strategy.symbols = symbols
    return strategy

# GUI Preset configuration
PORTFOLIO_CONFIG = {
    "name": "LargeCapMomentumBasket",
    "description": "Hold top momentum large-cap ETFs above their 50-day MA",
    "strategies": [
        {"slippage": "0.0001 * fill_price", "name": "MomentumBasket", "side": "long",
         "entry_setup": "(C > ma_50) & (roc_20 > 0)",
         "exit_rule": "(C < ma_50) | (roc_20 < -5)",
         "setup_score": "roc_20", "max_positions": 3,
         "qty_type": "percent", "quantity": 0.30,
         "indicators": ["ma", "roc"]},
    ],
    "data_source": "yfinance:SPY,QQQ,DIA,IWB,VTI",
    "start_date": "2015-01-01",
    "end_date": "2024-01-01",
    "initial_capital": 100000.0,
    "engine_options": {"engine": "advanced_fast", "allocator_mode": "fast"},
}

if __name__ == "__main__":
    from examples.strategy_library._common import ensure_repo_root_on_path, load_yfinance_data, print_results
    ensure_repo_root_on_path()
    from photontest.engine_advanced_fast import run_backtest_advanced_fast
    
    print("Loading large-cap ETF data...")
    data = load_yfinance_data(DEFAULT_SYMBOLS, start="2015-01-01", end="2024-01-01")
    print(f"Loaded {len(data)} rows for {data.index.get_level_values('symbol').nunique()} symbols")
    
    strategy = create_strategy()
    print(f"Running {strategy.name}...")
    
    result = run_backtest_advanced_fast(
        strategy, data,
        initial_capital=100000,
        options={"allocator_mode": "fast"}
    )
    print_results(result, strategy.name)

