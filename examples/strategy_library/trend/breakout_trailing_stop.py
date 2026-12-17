"""Breakout with Trailing Stop.

Idea: Follow breakouts across a bounded ETF universe.
Mechanism: Enter above the prior 20-day high and exit below a 2x ATR trailing
stop measured from the close high since entry.
Knobs: Symbols, breakout lookback, ATR period and multiplier, and position size.
Not: A claim that breakouts trend, a portfolio risk model, or a live stop order.
"""
from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy

# Default universe: liquid ETFs
DEFAULT_SYMBOLS = ["SPY", "QQQ", "IWM", "EFA"]

def create_strategy(symbols: list[str] = None) -> "AdvancedStrategy":
    """Create breakout strategy with ATR trailing stop."""
    from photontest.advanced_strategy import AdvancedStrategy
    symbols = symbols or DEFAULT_SYMBOLS
    strategy = AdvancedStrategy(
        name="BreakoutTrailingStop",
        side="long",
        # Entry: Close above 20-day high (breakout)
        entry_setup="C > HHV(H, 20)[1]",
        # Exit: Close below trailing stop or time-based exit
        # Trailing stop = highest close since entry - 2*ATR
        exit_rule="(C < close_high_since_entry - 2 * atr_14) | (bars_held >= 60)",
        setup_score="roc_20",  # Prefer stronger breakouts
        max_positions=2,
        qty_type="percent",
        quantity=0.25,
    )
    strategy.symbols = symbols
    return strategy

# GUI Preset configuration
PORTFOLIO_CONFIG = {
    "name": "BreakoutWithTrailingStop",
    "description": "Buy on 20-day high breakout, exit on 2x ATR trailing stop",
    "strategies": [
        {"name": "BreakoutTrailingStop", "side": "long",
         "entry_setup": "C > HHV(H, 20)[1]",
         "exit_rule": "(C < close_high_since_entry - 2 * atr_14) | (bars_held >= 60)",
         "setup_score": "roc_20", "max_positions": 2,
         "qty_type": "percent", "quantity": 0.25,
         "indicators": ["atr", "hhv", "roc"]},
    ],
    "data_source": "yfinance:SPY,QQQ,IWM,EFA",
    "start_date": "2015-01-01",
    "end_date": "2024-01-01",
    "initial_capital": 100000.0,
    "engine_options": {"engine": "photon", "allocator_mode": "fast", "instrument_metadata_by_symbol": {
        symbol: {"price_currency": "USD", "point_value": 1}
        for symbol in DEFAULT_SYMBOLS
    }},
}

if __name__ == "__main__":
    from examples.strategy_library._common import ensure_repo_root_on_path, load_yfinance_data, print_results
    ensure_repo_root_on_path()
    from photontest.engine import run_backtest
    
    print("Loading data...")
    data = load_yfinance_data(DEFAULT_SYMBOLS, start="2015-01-01", end="2024-01-01")
    print(f"Loaded {len(data)} rows for {data.index.get_level_values('symbol').nunique()} symbols")
    
    strategy = create_strategy()
    print(f"Running {strategy.name}...")
    
    result = run_backtest(
        strategy,
        data,
        initial_capital=100000,
        options={"engine": "photon", "allocator_mode": "fast"},
    )
    print_results(result, strategy.name)

