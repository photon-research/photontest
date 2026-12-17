"""Use BTC above its 100-day moving average to gate a long strategy.

An efficiency ratio above 0.4 adds a simple trend filter. `Extern()` makes
both signals available to every symbol in the portfolio.

Important:
- `BTCUSDT` must be present in the loaded universe.
- Supply `binancevision_um_top200_5y.parquet` with daily Binance USD-M bars,
  or set `data_source` on the portfolio to your own Parquet file.
- The example uses a fixed list of coins selected today.
- Supply licensed bars, venue/account metadata, funding, and taker fee plus spread
  costs before interpreting perpetual results; this config does not charge funding.
- Daily crypto metrics require 365-day annualization. Signals use completed daily
  observations and default next-open fills; this is not a live support claim.

"""

from __future__ import annotations

from dataclasses import dataclass


DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]


def _get_portfolio_types():
    from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig

    return PortfolioConfig, StrategyConfig


def build_btc_regime_library(*, regime_ma_period: int = 100, ker_period: int = 15) -> dict[str, str]:
    """Share BTC's moving-average and efficiency signals across symbols."""
    return {
        "btc_above_average": f"Extern(BTCUSDT, C > MA(C, {regime_ma_period}))",
        "btc_below_average": f"Extern(BTCUSDT, C < MA(C, {regime_ma_period}))",
        "btc_trend_quality": f"Extern(BTCUSDT, KER({ker_period}) > 0.4)",
    }


@dataclass
class BTCRegimeRecipeExample:
    """Simple portfolio config that uses the documented BTC regime recipe."""

    name: str = "BTC Regime Recipe"
    allocation_pct: float = 0.08
    trend_period: int = 30
    hold_bars: int = 12
    regime_ma_period: int = 100
    ker_period: int = 15

    def to_portfolio_config(self):
        PortfolioConfig, StrategyConfig = _get_portfolio_types()
        library = build_btc_regime_library(
            regime_ma_period=self.regime_ma_period,
            ker_period=self.ker_period,
        )
        strategy = StrategyConfig(
            name="btc_trend_example",
            side="long",
            symbols=DEFAULT_SYMBOLS,
            entry_setup=(
                f"btc_above_average & btc_trend_quality & (C > MA(C, {self.trend_period}))"
            ),
            exit_rule=f"btc_below_average | (bars_held >= {self.hold_bars})",
            qty_type="percent",
            quantity=self.allocation_pct,
            max_positions=3,
        )
        return PortfolioConfig(
            name=self.name,
            description=(
                "BTC moving-average and efficiency filters shared with Extern(). "
                "Requires BTCUSDT in a user-supplied Binance USD-M panel. "
                "Fixed chosen panel; funding, costs and 365-day metrics need explicit treatment."
            ),
            library=library,
            strategies=[strategy],
            data_source="binancevision_um_top200_5y.parquet",
            engine_options={
                "use_library_data_block": True,
                "rt_library_use_available_bars": True,
            },
            tags=["crypto", "recipe", "extern"],
        )


def create_btc_regime_portfolio(**kwargs):
    """Convenience wrapper for building the recipe example portfolio."""
    return BTCRegimeRecipeExample(**kwargs).to_portfolio_config()


PORTFOLIO_CONFIG = create_btc_regime_portfolio().to_dict()
