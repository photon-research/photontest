"""Intraday strategy presets.

Important gotchas:
- these examples are intentionally tied to bounded 5-minute fixture datasets
  for direct-run reproducibility
- session semantics belong to the example contract and should stay explicit in
  each module's top-level summary
"""

from .gap_fade_with_regime_filter import PORTFOLIO_CONFIG as GapFadeWithRegimeFilter
from .opening_range_breakout_with_daily_filter import PORTFOLIO_CONFIG as OpeningRangeBreakoutDailyFilter
from .selector_first_opening_shock_continuation import PORTFOLIO_CONFIG as SelectorFirstOpeningShockContinuation
from .selector_first_premarket_gap_and_go import PORTFOLIO_CONFIG as SelectorFirstPremarketGapAndGo

__all__ = [
  "GapFadeWithRegimeFilter",
  "OpeningRangeBreakoutDailyFilter",
  "SelectorFirstOpeningShockContinuation",
  "SelectorFirstPremarketGapAndGo",
]
