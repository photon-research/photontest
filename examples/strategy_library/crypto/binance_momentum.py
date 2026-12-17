"""Momentum breakout strategy using Binance Vision daily data.

This example demonstrates:
- Using binancevision:um as data source
- Date-specific top-N ranking on lagged 20-day dollar volume
- Configuration walk-through only; no perp funding/performance claim
- Simple momentum breakout with ATR-based stop loss
- Extra field usage (QV = Quote Volume if available)

The saved portfolio config expects your own daily Binance USD-M panel at
`binancevision_um_top200_5y.parquet`. Set `data_source` to use a different
Parquet file. The cache walkthrough below inspects downloaded data directly.

Usage:
    # First sync data:
    from photontest.data_sources.binance_vision import BinanceVisionProvider
    provider = BinanceVisionProvider(market="um")
    provider.ensure_synced("2024-01-01", "2024-12-01", symbols=["BTCUSDT", "ETHUSDT", ...])
    
    # Then run the example:
    from examples.strategy_library.crypto.binance_momentum import run_example
    run_example()
"""
from dataclasses import dataclass

# Lazy imports to avoid heavy dependencies at module load
def _get_portfolio_config():
    from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
    return PortfolioConfig, StrategyConfig


@dataclass
class BinanceMomentumBreakout:
    """Momentum breakout strategy for crypto markets.
    
    Entry: Close breaks above 20-day high
    Exit: 20-bar rolling high of closes minus 2 ATR (not since-entry trailing)
    
    Caller supplies a historical panel including delisted contracts. A curated
    cache cannot establish a survivorship-free universe.
    """
    name: str = "Binance Momentum Breakout"
    description: str = "Prior-high breakout with rolling-high ATR exit"
    
    # Strategy parameters
    lookback: int = 20
    atr_period: int = 14
    atr_mult: float = 2.0
    allocation_pct: float = 0.05  # 5% per position
    
    def get_entry_expr(self) -> str:
        """Entry expression: close breaks above N-day high."""
        return f"C > HHV(H, {self.lookback})[1]"
    
    def get_exit_expr(self) -> str:
        """Exit expression: price falls below ATR trailing stop."""
        return f"C < Highest(C, {self.lookback}) - ATR({self.atr_period}) * {self.atr_mult}"
    
    def get_position_size_expr(self) -> str:
        """Position size as fraction of equity."""
        return f"{self.allocation_pct}"
    
    def to_strategy_config(self):
        """Convert to GUI StrategyConfig."""
        PortfolioConfig, StrategyConfig = _get_portfolio_config()
        return StrategyConfig(
            name=self.name,
            side="long",
            entry_setup=f"(liquidity_rank <= 20) & ({self.get_entry_expr()})",
            exit_rule=self.get_exit_expr(),
            qty_type="percent",
            quantity=self.allocation_pct,
            max_positions=10,
        )


def create_binance_momentum_portfolio(
    name: str = "Crypto Momentum",
    lookback: int = 20,
    atr_period: int = 14,
    atr_mult: float = 2.0,
) -> "PortfolioConfig":
    """Create a portfolio config for the Binance momentum strategy.
    
    Args:
        name: Portfolio name
        lookback: Lookback period for breakout
        atr_period: ATR period for stop calculation
        atr_mult: ATR multiplier for stop distance
    
    Returns:
        PortfolioConfig ready for use with binancevision:um data source
    """
    PortfolioConfig, StrategyConfig = _get_portfolio_config()
    
    strategy = BinanceMomentumBreakout(
        lookback=lookback,
        atr_period=atr_period,
        atr_mult=atr_mult,
    )
    
    return PortfolioConfig(
        name=name,
        description="Momentum breakout strategy for Binance Vision perpetual futures",
        strategies=[strategy.to_strategy_config()],
        # User-supplied panel: add_liquidity_rank must run before native execution.
        # No market data is bundled or redistributed by this example.
        data_source="binancevision_um_top200_5y.parquet",
        engine_options={
            "engine": "advanced_fast",
            "allocator_mode": "fast",
        },
    )


def add_liquidity_rank(data, lookback=20):
    """Rank each date using strictly earlier dollar volume, never future coverage.

    Missing observations remain missing; a full prior window is required.
    Lexicographic symbol order breaks ties deterministically. Rows for today's
    not-yet-observed/listed symbols are never made eligible by future volume.
    """
    import numpy as np
    panel = (data["C"] * data["V"]).unstack("symbol").sort_index().sort_index(axis=1)
    score = panel.rolling(lookback, min_periods=lookback).mean().shift(1)
    rank = score.rank(axis=1, ascending=False, method="first")
    result = data.copy()
    result["liquidity_rank"] = rank.stack(future_stack=True).reindex(data.index).fillna(np.inf)
    return result


def run_example():
    """Inspect the offline cache/config. This does not execute a backtest."""
    from photontest.data_sources.binance_vision import BinanceVisionProvider
    provider = BinanceVisionProvider(market="um")
    cache_info = provider.describe_cache()
    if not cache_info.symbols or not cache_info.date_range:
        raise RuntimeError("No cached Binance Vision panel; sync your data explicitly first.")
    start, end = cache_info.date_range
    df = add_liquidity_rank(provider.load(start_date=start, end_date=end))
    latest = df.index.get_level_values("date").max()
    eligible = df.xs(latest, level="date").query("liquidity_rank <= 20")
    print(f"Cache: {len(cache_info.symbols)} symbols, {start} .. {end}")
    print(f"Latest date {latest}: {len(eligible)} eligible symbols using PRIOR volume")
    portfolio = create_binance_momentum_portfolio()
    print(f"Portfolio: {portfolio.name}")
    for strategy in portfolio.strategies:
        print(f"  - {strategy.name}: {strategy.entry_setup}")
    print("Native recipe: run add_liquidity_rank(panel), then pass that enriched panel")
    print("with this strategy to run_backtest_advanced_fast. Do not freeze today's top-N.")
    print("Configuration only: venue fees, spread, funding and full historical universe")
    print("are required before reporting perpetual-futures performance.")


if __name__ == "__main__":
    run_example()
