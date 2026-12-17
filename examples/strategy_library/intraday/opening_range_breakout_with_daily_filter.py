"""Opening-range breakout with a higher-timeframe daily filter.

This module is the canonical intraday momentum example for the strategy library:
- 5-minute bars only
- explicit session-window logic via `SessionBarNum`
- higher-timeframe confirmation via `Daily(...)`

Important gotchas:
- this is intentionally tied to the shipped QQQ 5-minute fixture for direct-run
  reproducibility rather than a live fetch path
- the breakout logic uses recent bars as the opening-range approximation because
  that is the supported intraday execution surface today

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy


SYMBOLS = ["QQQ"]
ENGINE_OPTIONS = {"engine": "advanced_fast", "timeframe": "5m", "bars_per_session": 78}


def create_strategy() -> "AdvancedStrategy":
    """Create a 5-minute opening-range breakout with a daily trend filter."""
    from photontest.advanced_strategy import AdvancedStrategy

    strategy = AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="OpeningRangeBreakoutDailyFilter",
        side="long",
        entry_setup=(
            "Daily(C) > Daily(MA(C, 20))"
            " & H > H[1]"
            " & H > H[2]"
            " & SessionBarNum > 3"
            " & SessionBarNum <= 12"
        ),
        exit_rule="EndOfDay == 1",
        exit_stop="fill_price * 0.995",
        max_positions=1,
        qty_type="percent",
        quantity=0.95,
    )
    strategy.symbols = SYMBOLS
    return strategy


PORTFOLIO_CONFIG = {
    "name": "OpeningRangeBreakoutDailyFilter",
    "description": (
        "Trade a 5-minute opening-range breakout in QQQ only when the higher-timeframe "
        "daily close remains above its 20-day moving average."
    ),
    "strategies": [
        {
            "slippage": "0.0001 * fill_price",
            "name": "OpeningRangeBreakoutDailyFilter",
            "side": "long",
            "entry_setup": (
                "Daily(C) > Daily(MA(C, 20))"
                " & H > H[1]"
                " & H > H[2]"
                " & SessionBarNum > 3"
                " & SessionBarNum <= 12"
            ),
            "exit_rule": "EndOfDay == 1",
            "exit_stop": "fill_price * 0.995",
            "max_positions": 1,
            "qty_type": "percent",
            "quantity": 0.95,
        }
    ],
    "data_source": "tests/fixtures/data/qqq_5m.parquet",
    "start_date": "2024-06-01",
    "end_date": "2024-08-31",
    "initial_capital": 100000.0,
    "engine_options": ENGINE_OPTIONS,
}


if __name__ == "__main__":
    from examples.strategy_library._common import ensure_repo_root_on_path, load_data_source, print_results

    ensure_repo_root_on_path()

    from photontest.engine_advanced_fast import run_backtest_advanced_fast

    print("Loading 5-minute QQQ fixture...")
    data = load_data_source(
        PORTFOLIO_CONFIG["data_source"],
        start=PORTFOLIO_CONFIG["start_date"],
        end=PORTFOLIO_CONFIG["end_date"],
    )
    result = run_backtest_advanced_fast(
        create_strategy(),
        data,
        initial_capital=PORTFOLIO_CONFIG["initial_capital"],
        options=PORTFOLIO_CONFIG["engine_options"],
    )
    print_results(result, PORTFOLIO_CONFIG["name"])
