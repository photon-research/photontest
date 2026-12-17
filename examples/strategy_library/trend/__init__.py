"""Trend following strategies."""

from .breakout_trailing_stop import PORTFOLIO_CONFIG as BreakoutWithTrailingStop
from .momentum_basket import PORTFOLIO_CONFIG as LargeCapMomentumBasket
from .trend_pullback_entry import PORTFOLIO_CONFIG as TrendPullbackEntry
from .volatility_sizing import PORTFOLIO_CONFIG as TrendFilterWithVolatilitySizing

__all__ = [
	"BreakoutWithTrailingStop",
	"LargeCapMomentumBasket",
	"TrendFilterWithVolatilitySizing",
	"TrendPullbackEntry",
]








