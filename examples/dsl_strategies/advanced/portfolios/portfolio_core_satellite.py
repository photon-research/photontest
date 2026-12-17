"""Core Trend + MR Satellite Portfolio

Classic institutional "core + satellite" allocation on liquid ETFs:
- Core: dual MA trend following (long-term, larger allocation)
- Satellite: RSI(2) extreme-dip mean reversion (short-term, smaller allocation)

Why it works: the core trend sleeve provides steady exposure to uptrends,
riding the equity risk premium. The satellite MR sleeve adds alpha by
buying extreme dips that the core ignores. Different holding periods
(weeks vs days) reduce strategy correlation within the portfolio.

Universe: SPY, QQQ, IWM, DIA, EFA — liquid broad-market ETFs.
Timeframe: daily bars.

DSL features showcased: multi-strategy portfolio with asymmetric sizing,
different holding periods per sleeve, MA() trend + RSI() counter-trend,
setup_score ranking across both sleeves.

Reusable portfolio factories live in
examples/strategy_library/showcase/core_satellite_vol_target.py.
This compact DSL how-to keeps its distinct MA crossover, RSI(2), and fixed sizing.

"""
from photontest.advanced_strategy import AdvancedStrategy

SYMBOLS = ["SPY", "QQQ", "IWM", "DIA", "EFA"]

core_trend = AdvancedStrategy(
    name="CoreTrend",
    side="long",
    entry_setup="MA(C, 20) > MA(C, 50) & C > MA(C, 50)",
    exit_rule="MA(C, 20) < MA(C, 50)",
    exit_stop="fill_price * 0.92",                 # 8% hard stop
    setup_score="ROC(20)",                         # strongest momentum first
    max_positions=3,
    qty_type="percent",
    quantity=0.20,                                 # 20% each, 60% max core
)

satellite_mr = AdvancedStrategy(
    name="SatelliteMR",
    side="long",
    entry_setup="RSI(2) < 5",                      # extreme dips only
    exit_rule="RSI(2) > 60 | bars_held >= 4",     # quick recovery exit
    setup_score="-RSI(2)",                         # most oversold first
    max_positions=2,
    qty_type="percent",
    quantity=0.15,                                 # 15% each, 30% max satellite
)

strategies = [core_trend, satellite_mr]
