"""Short overbought reversal with explicit risk containment.

Idea: Short a narrow, weak-trend universe after an overbought bounce.
Mechanism: Require a downtrend, very high two-day RSI, and price above its
short moving average; cover on RSI recovery, a one-bar time stop, or a hard
fill-price stop.
Knobs: Symbols, trend and RSI lookbacks, stop distance, and position size.
Not: Equity-core alpha, an unconstrained shorting recipe, or a claim that the
stop prevents losses.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy


DEFAULT_SYMBOLS = ["XBI", "SMH"]


def create_strategy(symbols: list[str] | None = None) -> "AdvancedStrategy":
    """Create a narrow high-beta short weak-bounce reversal strategy."""
    from photontest.advanced_strategy import AdvancedStrategy

    strategy = AdvancedStrategy(
        name="ShortOverboughtReversal",
        side="short",
        entry_setup="(C < ma_200) & (ma_20 < ma_50) & (rsi_2 > 93) & (C > ma_5)",
        exit_rule="(rsi_2 < 65) | (bars_held >= 1)",
        exit_stop="fill_price * 1.012",
        setup_score="rsi_2",
        max_positions=1,
        qty_type="percent",
        quantity=0.08,
        slippage="0.0015 * fill_price",
        indicators=["ma", "rsi"],
    )
    strategy.symbols = symbols or DEFAULT_SYMBOLS
    return strategy


PORTFOLIO_CONFIG = {
    "name": "ShortOverboughtReversal",
    "description": (
        "Short only the most extreme one-day failed bounces in XBI and SMH when the broader "
        "trend is already down, then cover quickly on RSI normalization or a tight stop."
    ),
    "strategies": [
        {
            "name": "ShortOverboughtReversal",
            "side": "short",
            "symbols": DEFAULT_SYMBOLS,
            "entry_setup": "(C < ma_200) & (ma_20 < ma_50) & (rsi_2 > 93) & (C > ma_5)",
            "exit_rule": "(rsi_2 < 65) | (bars_held >= 1)",
            "exit_stop": "fill_price * 1.012",
            "setup_score": "rsi_2",
            "max_positions": 1,
            "qty_type": "percent",
            "quantity": 0.08,
            "slippage": "0.0015 * fill_price",
            "indicators": ["ma", "rsi"],
        }
    ],
    "data_source": "yfinance:XBI,SMH",
    "start_date": "2015-01-01",
    "end_date": "2024-01-01",
    "initial_capital": 100000.0,
    "engine_options": {"engine": "advanced_fast", "allocator_mode": "fast"},
}


if __name__ == "__main__":
    from examples.strategy_library._common import ensure_repo_root_on_path, load_data_source, print_results

    ensure_repo_root_on_path()

    from photontest.engine_advanced_fast import run_backtest_advanced_fast

    print("Loading daily stock and ETF data...")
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
