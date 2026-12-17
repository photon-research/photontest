"""Mean Reversion RSI with Limit Entry.

Idea: Buy short-term weakness with a bounded long mean-reversion rule.
Mechanism: Require a trend filter and low RSI, place a discounted limit order,
then exit on RSI recovery, a time stop, or a fill-price stop.
Knobs: Symbol, RSI thresholds, limit discount, stop distance, and time stop.
Not: A promise that limit orders fill, a low-risk guarantee, or a live order
management example.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy

DEFAULT_SYMBOLS = ["SPY", "QQQ", "IWM"]

def create_strategy(
    symbol: str = None,
    entry_rsi_threshold: int = 28,
    exit_rsi_threshold: int = 55,
    limit_discount: float = 0.005,
    stop_loss_pct: float = 0.05,
) -> "AdvancedStrategy":
    """Create trend-filtered mean reversion strategy with limit entry."""
    from photontest.advanced_strategy import AdvancedStrategy
    strategy = AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="RSI_LimitEntry",
        side="long",
        entry_setup=(
            f"(C > ma_200) & (rsi_5 < {entry_rsi_threshold}) & (C < ma_20)"
        ),
        exit_rule=f"(rsi_5 > {exit_rsi_threshold}) | (bars_held >= 5)",
        entry_limit=f"C * {1.0 - limit_discount}",
        exit_stop=f"fill_price * {1.0 - stop_loss_pct}",
        setup_score="-rsi_5",
        max_positions=2,
        qty_type="percent",
        quantity=0.20,
        indicators=["rsi", "ma"],
    )
    if symbol:
        strategy.symbols = [symbol]
    return strategy

def create_strategies(symbols: list[str] = None) -> list["AdvancedStrategy"]:
    """Create strategies for a list of symbols."""
    from photontest.advanced_strategy import AdvancedStrategy
    symbols = symbols or DEFAULT_SYMBOLS
    # For multi-symbol, we create one strategy that applies to all
    return [AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="RSI_LimitEntry",
        side="long",
        entry_setup="(C > ma_200) & (rsi_5 < 28) & (C < ma_20)",
        exit_rule="(rsi_5 > 55) | (bars_held >= 5)",
        entry_limit="C * 0.995",
        exit_stop="fill_price * 0.95",
        setup_score="-rsi_5",
        max_positions=2,
        qty_type="percent",
        quantity=0.20,
        indicators=["rsi", "ma"],
    )]

# GUI Preset configuration
PORTFOLIO_CONFIG = {
    "name": "MeanReversionLimitEntry",
    "description": (
        "Trend-filtered pullback mean reversion with a 0.5% limit entry, fast RSI recovery exit, "
        "and a 5% protective stop."
    ),
    "strategies": [
        {
            "slippage": "0.0001 * fill_price",
            "name": "RSI_LimitEntry",
            "side": "long",
            "symbols": DEFAULT_SYMBOLS,
            "entry_setup": "(C > ma_200) & (rsi_5 < 28) & (C < ma_20)",
            "exit_rule": "(rsi_5 > 55) | (bars_held >= 5)",
            "entry_limit": "C * 0.995",
            "exit_stop": "fill_price * 0.95",
            "setup_score": "-rsi_5",
            "max_positions": 2,
            "qty_type": "percent",
            "quantity": 0.20,
            "indicators": ["rsi", "ma"],
        }
    ],
    "data_source": "yfinance:SPY,QQQ,IWM",
    "start_date": "2015-01-01",
    "end_date": "2024-01-01",
    "initial_capital": 100000.0,
    "engine_options": {"engine": "photon"},
}

if __name__ == "__main__":
    from examples.strategy_library._common import ensure_repo_root_on_path, load_yfinance_data, print_named_results
    ensure_repo_root_on_path()
    from photontest.engine_advanced_fast import run_backtest_advanced_fast
    
    print("Loading data...")
    data = load_yfinance_data(DEFAULT_SYMBOLS, start="2015-01-01", end="2024-01-01")
    print(f"Loaded {len(data)} rows for {data.index.get_level_values('symbol').nunique()} symbols")
    
    strategies = create_strategies()
    print(f"Running {len(strategies)} strategies with limit orders...")
    print(f"  Entry limit: C * 0.99 (1% below close)")
    print(f"  Exit stop: fill_price * 0.92 (8% stop loss)")
    
    results = run_backtest_advanced_fast(
        strategies, data,
        initial_capital=100000,
        options={"allocator_mode": "fast", "shared_cash": True, "return_portfolio": True}
    )
    
    print_named_results(results, strategies, "MeanReversionLimitEntry")

