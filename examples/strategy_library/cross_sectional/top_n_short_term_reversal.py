"""Top-N short-term reversal portfolio.

Idea: Rank recent losers for a bounded long rebound portfolio.
Mechanism: Require price above the 200-day moving average, select names with a
5-day loss below the threshold, and rank the weakest names first.
Knobs: The universe, loss threshold, top-N count, RSI exit, and five-bar time
stop are set in ``create_strategy``.
Not: A value strategy, a claim that every dip reverts, or a complete risk model.

Universe: the default names were selected today. This is a ranking toy with
survivorship and selection bias, not historical point-in-time membership.

"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy


DEFAULT_SYMBOLS = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "AVGO", "LLY", "JPM", "XOM"]


def create_strategy(symbols: list[str] | None = None) -> "AdvancedStrategy":
    """Create a ranked short-horizon reversal strategy over large caps."""
    from photontest.advanced_strategy import AdvancedStrategy

    strategy = AdvancedStrategy(
        name="TopNShortTermReversal",
        side="long",
        entry_setup="(C > ma_200) & (roc_5 < -0.03)",
        exit_rule="(bars_held >= 5) | (rsi_5 > 55)",
        setup_score="-roc_5",
        max_positions=3,
        qty_type="percent",
        quantity=0.30,
        slippage="0.0015 * fill_price",
        indicators=["ma", "rsi"],
    )
    strategy.symbols = symbols or DEFAULT_SYMBOLS
    return strategy


PORTFOLIO_CONFIG = {
    "name": "TopNShortTermReversal",
    "description": (
        "Buy the three weakest recent large-cap pullbacks only when they remain "
        "above the 200-day trend filter, then exit on a fast rebound or a 5-bar time stop. "
        "Today-selected fixed names; not a point-in-time universe."
    ),
    "strategies": [
        {
            "name": "TopNShortTermReversal",
            "side": "long",
            "entry_setup": "(C > ma_200) & (roc_5 < -0.03)",
            "exit_rule": "(bars_held >= 5) | (rsi_5 > 55)",
            "setup_score": "-roc_5",
            "max_positions": 3,
            "qty_type": "percent",
            "quantity": 0.30,
            "slippage": "0.0015 * fill_price",
            "indicators": ["ma", "rsi"],
        }
    ],
    "data_source": "yfinance:AAPL,MSFT,NVDA,AMZN,META,GOOGL,AVGO,LLY,JPM,XOM",
    "start_date": "2015-01-01",
    "end_date": "2024-01-01",
    "initial_capital": 100000.0,
    "engine_options": {"engine": "advanced_fast", "allocator_mode": "fast"},
}


if __name__ == "__main__":
    from examples.strategy_library._common import ensure_repo_root_on_path, load_data_source, print_results

    ensure_repo_root_on_path()

    from photontest.engine_advanced_fast import run_backtest_advanced_fast

    print("Loading large-cap daily data...")
    data = load_data_source(
        PORTFOLIO_CONFIG["data_source"],
        start=PORTFOLIO_CONFIG["start_date"],
        end=PORTFOLIO_CONFIG["end_date"],
    )
    strategy = create_strategy()
    result = run_backtest_advanced_fast(
        strategy,
        data,
        initial_capital=PORTFOLIO_CONFIG["initial_capital"],
        options=PORTFOLIO_CONFIG["engine_options"],
    )
    print_results(result, strategy.name)
