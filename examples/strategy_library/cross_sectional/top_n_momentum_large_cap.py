"""Top-N large-cap momentum portfolio.

Idea: Hold the strongest names in a bounded large-cap universe.
Mechanism: On month-end, require positive 126-day rate of change and price
above the 200-day moving average, then rank by that same momentum score.
Knobs: The symbol universe, lookback, top-N count, and per-position weight are
set on ``create_strategy``.
Not: A claim that momentum is positive in every selected trade or a complete
universe, liquidity, or risk-management model.

Universe: the default names were selected today. This is a ranking toy with
survivorship and selection bias, not historical point-in-time membership.

"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy


DEFAULT_SYMBOLS = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "AVGO", "LLY", "JPM", "XOM"]


def create_strategy(symbols: list[str] | None = None) -> "AdvancedStrategy":
    """Create a monthly Top-N momentum rotation over liquid large caps."""
    from photontest.advanced_strategy import AdvancedStrategy

    strategy = AdvancedStrategy(
        name="TopNMomentumLargeCap",
        side="long",
        entry_setup="(EndOfMonth == 1) & (C > ma_200) & (roc_126 > 0)",
        exit_rule="EndOfMonth == 1",
        setup_score="roc_126",
        max_positions=3,
        qty_type="percent",
        quantity=0.30,
        slippage="0.001 * fill_price",
        indicators=["ma", "roc"],
    )
    strategy.symbols = symbols or DEFAULT_SYMBOLS
    return strategy


PORTFOLIO_CONFIG = {
    "name": "TopNMomentumLargeCap",
    "description": (
        "Rebalance monthly into the three strongest large-cap names with positive "
        "6-month momentum and price above the 200-day trend filter. "
        "Today-selected fixed names; not a point-in-time universe."
    ),
    "strategies": [
        {
            "name": "TopNMomentumLargeCap",
            "side": "long",
            "entry_setup": "(EndOfMonth == 1) & (C > ma_200) & (roc_126 > 0)",
            "exit_rule": "EndOfMonth == 1",
            "setup_score": "roc_126",
            "max_positions": 3,
            "qty_type": "percent",
            "quantity": 0.30,
            "slippage": "0.001 * fill_price",
            "indicators": ["ma", "roc"],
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
