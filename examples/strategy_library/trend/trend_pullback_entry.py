"""Trend-filtered pullback entry.

Idea: Buy short pullbacks inside a primary uptrend.
Mechanism: Require price above the 200-day moving average, price below its
20-day average, and low five-day RSI; exit on recovery, trend loss, or time.
Knobs: Symbols, moving-average and RSI lookbacks, thresholds, position cap,
and twelve-bar time stop.
Not: A pure mean-reversion rule, a trend forecast, or a claim that pullbacks
recover quickly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy


DEFAULT_SYMBOLS = ["SPY", "QQQ", "DIA", "IWM"]


def create_strategy(symbols: list[str] | None = None) -> "AdvancedStrategy":
    """Create a long-only pullback strategy inside a primary uptrend."""
    from photontest.advanced_strategy import AdvancedStrategy

    strategy = AdvancedStrategy(
        name="TrendPullbackEntry",
        side="long",
        entry_setup="(C > ma_200) & (C < ma_20) & (rsi_5 < 35)",
        exit_rule="(rsi_5 > 55) | (C < ma_50) | (bars_held >= 12)",
        setup_score="-rsi_5",
        max_positions=2,
        qty_type="percent",
        quantity=0.25,
        slippage="0.001 * fill_price",
        indicators=["ma", "rsi"],
    )
    strategy.symbols = symbols or DEFAULT_SYMBOLS
    return strategy


PORTFOLIO_CONFIG = {
    "name": "TrendPullbackEntry",
    "description": (
        "Buy pullbacks only when price remains above the 200-day trend filter, "
        "is below the 20-day mean, and RSI(5) is washed out; exit on recovery, "
        "medium-term trend failure, or a 12-bar time stop."
    ),
    "strategies": [
        {
            "name": "TrendPullbackEntry",
            "side": "long",
            "entry_setup": "(C > ma_200) & (C < ma_20) & (rsi_5 < 35)",
            "exit_rule": "(rsi_5 > 55) | (C < ma_50) | (bars_held >= 12)",
            "setup_score": "-rsi_5",
            "max_positions": 2,
            "qty_type": "percent",
            "quantity": 0.25,
            "slippage": "0.001 * fill_price",
            "indicators": ["ma", "rsi"],
        }
    ],
    "data_source": "yfinance:SPY,QQQ,DIA,IWM",
    "start_date": "2015-01-01",
    "end_date": "2024-01-01",
    "initial_capital": 100000.0,
    "engine_options": {"engine": "advanced_fast", "allocator_mode": "fast"},
}


if __name__ == "__main__":
    from examples.strategy_library._common import ensure_repo_root_on_path, load_data_source, print_results

    ensure_repo_root_on_path()

    from photontest.engine_advanced_fast import run_backtest_advanced_fast

    print("Loading daily ETF data...")
    data = load_data_source(
        PORTFOLIO_CONFIG["data_source"],
        start=PORTFOLIO_CONFIG["start_date"],
        end=PORTFOLIO_CONFIG["end_date"],
    )
    print(f"Loaded {len(data)} rows for {data.index.get_level_values('symbol').nunique()} symbols")

    strategy = create_strategy()
    print(f"Running {strategy.name}...")

    result = run_backtest_advanced_fast(
        strategy,
        data,
        initial_capital=PORTFOLIO_CONFIG["initial_capital"],
        options=PORTFOLIO_CONFIG["engine_options"],
    )
    print_results(result, strategy.name)
