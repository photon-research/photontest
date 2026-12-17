"""Gap fade with higher-timeframe regime filter.

This module demonstrates a bounded intraday mean-reversion pattern on liquid
ETF fixtures: fade downside gaps only when the daily trend is constructive.

Important gotchas:
- the regime filter is what keeps this from becoming a blind every-gap fade
- profit-taking remains tied to the prior daily close because that is the clean,
  auditable gap-fill anchor on the current intraday DSL surface

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy


SYMBOLS = ["SPY", "QQQ"]
ENGINE_OPTIONS = {"engine": "advanced_fast", "timeframe": "5m", "bars_per_session": 78}


def create_strategy(symbols: list[str] | None = None) -> "AdvancedStrategy":
    """Create a 5-minute micro-gap fade with a daily trend filter."""
    from photontest.advanced_strategy import AdvancedStrategy

    strategy = AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="GapFadeWithRegimeFilter",
        side="long",
        entry_setup=(
            "Daily(C) > Daily(MA(C, 50))"
            " & O < Daily(C) * 0.996"
            " & C < O * 0.9985"
            " & SessionBarNum > 3"
            " & SessionBarNum < 10"
        ),
        exit_rule="EndOfDay == 1",
        exit_limit="O * 1.001",
        exit_stop="fill_price * 0.9965",
        setup_score="(O - C) / O",
        max_positions=1,
        qty_type="percent",
        quantity=0.30,
    )
    strategy.symbols = symbols or SYMBOLS
    return strategy


PORTFOLIO_CONFIG = {
    "name": "GapFadeWithRegimeFilter",
    "description": (
        "Fade only sharp early-session micro-gaps in SPY and QQQ when the daily trend is "
        "constructive, then exit on a modest open reversion target or a tight intraday stop."
    ),
    "strategies": [
        {
            "slippage": "0.0001 * fill_price",
            "name": "GapFadeWithRegimeFilter",
            "side": "long",
            "symbols": SYMBOLS,
            "entry_setup": (
                "Daily(C) > Daily(MA(C, 50))"
                " & O < Daily(C) * 0.996"
                " & C < O * 0.9985"
                " & SessionBarNum > 3"
                " & SessionBarNum < 10"
            ),
            "exit_rule": "EndOfDay == 1",
            "exit_limit": "O * 1.001",
            "exit_stop": "fill_price * 0.9965",
            "setup_score": "(O - C) / O",
            "max_positions": 1,
            "qty_type": "percent",
            "quantity": 0.30,
        }
    ],
    "data_source": "tests/fixtures/data/etfs_5m.parquet",
    "start_date": "2024-06-01",
    "end_date": "2024-08-31",
    "initial_capital": 100000.0,
    "engine_options": ENGINE_OPTIONS,
}


if __name__ == "__main__":
    from examples.strategy_library._common import ensure_repo_root_on_path, load_data_source, print_results

    ensure_repo_root_on_path()

    from photontest.engine_advanced_fast import run_backtest_advanced_fast

    print("Loading 5-minute ETF fixture...")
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
