"""Trend Filter with Volatility Sizing.

Idea: Follow a simple trend while varying money size with the daily range.
Mechanism: Enter when the 20-day average is above the 50-day average, size
from a clamped range-based expression, and exit when the trend reverses.
Knobs: Symbols, moving-average lookbacks, range proxy, size clamps, and weight.
Not: A realized-volatility target, a leverage guarantee, or a claim that lower
range predicts better returns.
"""
from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy

# Default universe
DEFAULT_SYMBOLS = ["SPY", "TLT", "GLD", "EFA"]

def create_strategy(symbols: list[str] = None) -> "AdvancedStrategy":
    """Create trend strategy with range-based volatility sizing."""
    from photontest.advanced_strategy import AdvancedStrategy
    symbols = symbols or DEFAULT_SYMBOLS
    strategy = AdvancedStrategy(
        name="TrendVolSizing",
        side="long",
        # Entry: Price above 20-day MA and 50-day MA (confirmed uptrend)
        entry_setup="(C > ma_20) & (ma_20 > ma_50)",
        # Exit: Price below 20-day MA or trend reversal
        exit_rule="(C < ma_20) | (ma_20 < ma_50)",
        # Rank by trend strength (distance from MA)
        setup_score="(C - ma_50) / ma_50 * 100",
        max_positions=2,
        # Use a simple range-based volatility proxy: lower range = larger size.
        qty_type="money",
        quantity_expr="clamp(10000 * 0.02 / max(0.01, (H - L) / C), 5000, 20000)",
        # Keep slippage on a plain percentage model; indicator-dependent
        # slippage does not compile on the current example path.
        slippage="0.0005 * fill_price",
        indicators=["ma", "atr"],
    )
    strategy.symbols = symbols
    return strategy

# GUI Preset configuration
PORTFOLIO_CONFIG = {
    "name": "TrendFilterWithVolatilitySizing",
    "description": "Trend following with range-based volatility sizing and plain percentage slippage",
    "strategies": [
        {"name": "TrendVolSizing", "side": "long",
         "entry_setup": "(C > ma_20) & (ma_20 > ma_50)",
         "exit_rule": "(C < ma_20) | (ma_20 < ma_50)",
         "setup_score": "(C - ma_50) / ma_50 * 100", "max_positions": 2,
         "qty_type": "money", "quantity_expr": "clamp(10000 * 0.02 / max(0.01, (H - L) / C), 5000, 20000)",
            "slippage": "0.0005 * fill_price",
         "indicators": ["ma", "atr"]},
    ],
    "data_source": "yfinance:SPY,TLT,GLD,EFA",
    "start_date": "2015-01-01",
    "end_date": "2024-01-01",
    "initial_capital": 100000.0,
    "engine_options": {"engine": "advanced_fast", "allocator_mode": "fast"},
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

