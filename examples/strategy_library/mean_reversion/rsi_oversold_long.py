"""RSI Oversold Mean Reversion (Long).

Idea: Buy bounded oversold weakness in liquid instruments.
Mechanism: Enter below RSI 30 and below the 20-day moving average, rank by
oversoldness, then exit above RSI 50 or after ten bars.
Knobs: Symbols, RSI and moving-average lookbacks, thresholds, position count,
and time stop.
Not: A claim of effectiveness, a short-side strategy, or a regime-independent
risk control.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy

# Default universe: liquid ETFs
DEFAULT_SYMBOLS = ["SPY", "QQQ", "IWM", "DIA"]

def create_strategy(symbols: list[str] = None) -> "AdvancedStrategy":
    """Create RSI oversold mean reversion strategy."""
    from photontest.advanced_strategy import AdvancedStrategy
    symbols = symbols or DEFAULT_SYMBOLS
    strategy = AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="RSIOversoldLong",
        side="long",
        # Entry: RSI < 30 and price below MA (oversold in downtrend)
        entry_setup="(rsi_14 < 30) & (C < ma_20)",
        # Exit: RSI recovers or time limit
        exit_rule="(rsi_14 > 50) | (bars_held >= 10)",
        # Rank by how oversold (lower RSI = higher priority)
        setup_score="-rsi_14",
        max_positions=3,
        qty_type="percent",
        quantity=0.20,
    )
    strategy.symbols = symbols
    return strategy

# GUI Preset configuration
PORTFOLIO_CONFIG = {
    "name": "MeanReversionRSILong",
    "description": "Buy when RSI < 30 and below MA, sell when RSI > 50",
    "strategies": [
        {"slippage": "0.0001 * fill_price", "name": "RSIOversoldLong", "side": "long",
         "entry_setup": "(rsi_14 < 30) & (C < ma_20)",
         "exit_rule": "(rsi_14 > 50) | (bars_held >= 10)",
         "setup_score": "-rsi_14", "max_positions": 3,
         "qty_type": "percent", "quantity": 0.20,
         "indicators": ["rsi", "ma"]},
    ],
    "data_source": "yfinance:SPY,QQQ,IWM,DIA",
    "start_date": "2015-01-01",
    "end_date": "2024-01-01",
    "initial_capital": 100000.0,
    "engine_options": {"engine": "advanced_fast", "allocator_mode": "fast", "instrument_metadata_by_symbol": {
        symbol: {"price_currency": "USD", "point_value": 1}
        for symbol in DEFAULT_SYMBOLS
    }},
}

if __name__ == "__main__":
    from examples.strategy_library._common import ensure_repo_root_on_path, load_yfinance_data, print_results
    ensure_repo_root_on_path()
    from photontest.engine_advanced_fast import run_backtest_advanced_fast
    
    print("Loading data...")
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

