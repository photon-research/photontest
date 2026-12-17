"""PhotonTest Strategy Library - Generic trading strategy examples."""
from .allocation.balanced_monthly import PORTFOLIO_CONFIG as BALANCED_MONTHLY
from .allocation.drift_band_rebalance import PORTFOLIO_CONFIG as DRIFT_BAND
from .allocation.two_asset_sweep import PORTFOLIO_CONFIG as TWO_ASSET_SWEEP
from .cross_sectional.top_n_momentum_large_cap import PORTFOLIO_CONFIG as TOP_N_MOMENTUM
from .cross_sectional.top_n_short_term_reversal import PORTFOLIO_CONFIG as TOP_N_REVERSAL
from .rotation.risk_on_risk_off import PORTFOLIO_CONFIG as RISK_ON_RISK_OFF
from .rotation.sector_momentum import PORTFOLIO_CONFIG as SECTOR_MOMENTUM
from .rotation.sector_rotation_with_defensive_fallback import PORTFOLIO_CONFIG as SECTOR_DEFENSIVE
from .trend.breakout_trailing_stop import PORTFOLIO_CONFIG as BREAKOUT_TRAILING
from .trend.momentum_basket import PORTFOLIO_CONFIG as MOMENTUM_BASKET
from .trend.trend_pullback_entry import PORTFOLIO_CONFIG as TREND_PULLBACK
from .trend.volatility_sizing import PORTFOLIO_CONFIG as VOL_SIZING
from .intraday.gap_fade_with_regime_filter import PORTFOLIO_CONFIG as GAP_FADE_INTRADAY
from .intraday.opening_range_breakout_with_daily_filter import PORTFOLIO_CONFIG as ORB_DAILY_FILTER
from .intraday.selector_first_opening_shock_continuation import PORTFOLIO_CONFIG as SELECTOR_FIRST_OPENING_SHOCK
from .intraday.selector_first_premarket_gap_and_go import PORTFOLIO_CONFIG as SELECTOR_FIRST_PREMARKET_GAP_AND_GO
from .mean_reversion.rsi_oversold_long import PORTFOLIO_CONFIG as RSI_OVERSOLD
from .mean_reversion.rsi_limit_entry import PORTFOLIO_CONFIG as RSI_LIMIT_ENTRY
from .mean_reversion.short_overbought_reversal import PORTFOLIO_CONFIG as SHORT_OVERBOUGHT
from .relative_value.etf_pairs_reversion import PORTFOLIO_CONFIG as ETF_PAIRS_REVERSION
from .crypto.btc_regime_recipe import PORTFOLIO_CONFIG as BTC_REGIME_RECIPE
from .crypto.crypto_cross_sectional_momentum import PORTFOLIO_CONFIG as CRYPTO_CS_MOMENTUM
from .showcase.complete_demo_portfolio import PORTFOLIO_CONFIG as COMPLETE_DEMO
from .showcase.core_satellite_vol_target import PORTFOLIO_CONFIG as CORE_SATELLITE

# Strategy library presets (24 source recipes plus 4 product starters)
STRATEGY_LIBRARY_PRESETS = {
    # Allocation (3)
    "BalancedAllocationMonthly": BALANCED_MONTHLY,
    "BalancedAllocationDriftBand": DRIFT_BAND,
    "TwoAssetAllocationSweep": TWO_ASSET_SWEEP,
    # Cross Sectional (2)
    "TopNMomentumLargeCap": TOP_N_MOMENTUM,
    "TopNShortTermReversal": TOP_N_REVERSAL,
    # Rotation (3)
    "RiskOnRiskOffMomentumSwitch": RISK_ON_RISK_OFF,
    "SectorRotationMomentum": SECTOR_MOMENTUM,
    "SectorRotationWithDefensiveFallback": SECTOR_DEFENSIVE,
    # Trend (4)
    "BreakoutWithTrailingStop": BREAKOUT_TRAILING,
    "LargeCapMomentumBasket": MOMENTUM_BASKET,
    "TrendPullbackEntry": TREND_PULLBACK,
    "TrendFilterWithVolatilitySizing": VOL_SIZING,
    # Intraday (3)
    "OpeningRangeBreakoutDailyFilter": ORB_DAILY_FILTER,
    "GapFadeWithRegimeFilter": GAP_FADE_INTRADAY,
    "SelectorFirstOpeningShockContinuation": SELECTOR_FIRST_OPENING_SHOCK,
    "SelectorFirstPremarketGapAndGo": SELECTOR_FIRST_PREMARKET_GAP_AND_GO,
    # Mean Reversion (3)
    "MeanReversionRSILong": RSI_OVERSOLD,
    "MeanReversionLimitEntry": RSI_LIMIT_ENTRY,  # Uses limit entry + stop loss
    "ShortOverboughtReversal": SHORT_OVERBOUGHT,
    # Relative Value (1)
    "ETFPairsReversion": ETF_PAIRS_REVERSION,
    # Crypto (2)
    "BTCRegimeRecipe": BTC_REGIME_RECIPE,
    "CryptoCrossSectionalMomentum": CRYPTO_CS_MOMENTUM,
    # Showcase (2)
    "CompleteDemoMultiStrategy": COMPLETE_DEMO,
    "CoreSatelliteVolTarget": CORE_SATELLITE,
}

from .product_starters import DOMAIN_DEMOS, PRODUCT_STARTERS

# Source checkout presets, PhotonDesk starters, and the installed example list
# share these four product-level recipes and the two strategy-library recipes.
_PRODUCT_BUILTIN_NAMES = {
    "intraday-rth-demo": "IntradayRTHSessionDemo",
    "always-in-single-instrument": "MA10TrendFilter",
    "multi-etf-rotation": "TwoMovingAverageSleeves",
}
for _starter_id, _builtin_name in _PRODUCT_BUILTIN_NAMES.items():
    STRATEGY_LIBRARY_PRESETS[_builtin_name] = PRODUCT_STARTERS[_starter_id]["portfolio_config"]

STRATEGY_LIBRARY_SOURCE_PATHS = {
    starter["portfolio_config"]["name"]: starter["source_example"]
    for starter in PRODUCT_STARTERS.values()
}

from .research_presets import RESEARCH_PRESETS, RESEARCH_SOURCE_PATHS

STRATEGY_LIBRARY_PRESETS.update(RESEARCH_PRESETS)
STRATEGY_LIBRARY_SOURCE_PATHS.update(RESEARCH_SOURCE_PATHS)

def get_preset_names() -> list[str]:
    """Get list of available preset names."""
    return list(STRATEGY_LIBRARY_PRESETS.keys())

def get_preset(name: str) -> dict | None:
    """Get a strategy library preset by name."""
    return STRATEGY_LIBRARY_PRESETS.get(name)
