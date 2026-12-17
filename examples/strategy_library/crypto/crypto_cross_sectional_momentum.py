"""Crypto cross-sectional momentum on a caller-owned Binance USD-M cache.

Monthly ranking within a fixed chosen major-coin panel demonstrates the strategy
API; it is not a selection-free historical top-N universe. Defaults use
completed daily signals and next-open fills.

Supply your own daily Binance USD-M bars in `binancevision_um_top200_5y.parquet`
or set `PORTFOLIO_CONFIG["data_source"]` to your own Parquet file. Supply venue
and account metadata for the chosen data. USD-M linear
perpetual economics require funding and a taker fee plus spread model; this
configuration does not charge funding or certify those costs. Use 365-day
annualization when reporting daily crypto metrics. No live execution is implied.

"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy


DEFAULT_SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "BNBUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "AAVEUSDT",
    "ALGOUSDT",
    "APTUSDT",
]


def create_strategy(symbols: list[str] | None = None) -> "AdvancedStrategy":
    """Create a monthly crypto cross-sectional momentum strategy."""
    from photontest.advanced_strategy import AdvancedStrategy

    strategy = AdvancedStrategy(
        name="CryptoCrossSectionalMomentum",
        side="long",
        entry_setup="(EndOfMonth == 1) & (C > ma_100) & (roc_63 > 0)",
        exit_rule="EndOfMonth == 1",
        setup_score="0.6 * roc_63 + 0.4 * roc_21",
        max_positions=3,
        qty_type="percent",
        quantity=0.25,
        indicators=["ma"],
    )
    strategy.symbols = symbols or DEFAULT_SYMBOLS
    return strategy


PORTFOLIO_CONFIG = {
    "name": "CryptoCrossSectionalMomentum",
    "description": (
        "Rebalance monthly into the three strongest major cryptocurrencies from the "
        "caller-owned Binance USD-M cache when they remain above their 100-day trend filter. "
        "Fixed chosen panel; not PIT, and funding/cost realism must be supplied."
    ),
    "strategies": [
        {
            "name": "CryptoCrossSectionalMomentum",
            "side": "long",
            "symbols": DEFAULT_SYMBOLS,
            "entry_setup": "(EndOfMonth == 1) & (C > ma_100) & (roc_63 > 0)",
            "exit_rule": "EndOfMonth == 1",
            "setup_score": "0.6 * roc_63 + 0.4 * roc_21",
            "max_positions": 3,
            "qty_type": "percent",
            "quantity": 0.25,
            "indicators": ["ma"],
        }
    ],
    "data_source": "binancevision_um_top200_5y.parquet",
    "start_date": "2021-01-01",
    "end_date": "2024-12-31",
    "initial_capital": 100000.0,
    "engine_options": {"engine": "advanced_fast", "allocator_mode": "fast"},
    "tags": ["crypto", "cross_sectional"],
}


if __name__ == "__main__":
    from examples.strategy_library._common import ensure_repo_root_on_path, load_data_source, print_results

    ensure_repo_root_on_path()

    from photontest.engine_advanced_fast import run_backtest_advanced_fast

    data = load_data_source(
        PORTFOLIO_CONFIG["data_source"],
        start=PORTFOLIO_CONFIG["start_date"],
        end=PORTFOLIO_CONFIG["end_date"],
        symbols=DEFAULT_SYMBOLS,
    )
    result = run_backtest_advanced_fast(
        create_strategy(),
        data,
        initial_capital=PORTFOLIO_CONFIG["initial_capital"],
        options=PORTFOLIO_CONFIG["engine_options"],
    )
    print_results(result, PORTFOLIO_CONFIG["name"])
