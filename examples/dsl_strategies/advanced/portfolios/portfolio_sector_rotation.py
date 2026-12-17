"""Sector Rotation + Momentum Re-Entry Portfolio

Two-layer sector ETF portfolio:
- Rotation: monthly rebalance into top momentum sectors (core allocation)
- Re-entry: buy sector dips during the month if still in long-term uptrend

Why it works: pure monthly rotation misses mid-month opportunities. The
re-entry sleeve buys sectors that dip below the 20-day MA but remain above
the 200-day trend, capturing pullback entries between rebalance dates.
Together they provide continuous sector exposure with tactical optimization.

Universe: XLK, XLF, XLE, XLV, XLI, XLY, XLP — SPDR sector ETFs.
Timeframe: daily bars.

DSL features showcased: multi-strategy on same universe with different
rebalance frequencies, EndOfMonth for rotation, MA() for trend + dip
detection, setup_score with different ranking criteria per sleeve.

Reusable sector-rotation factories live in
examples/strategy_library/rotation/sector_rotation_with_defensive_fallback.py.
This DSL how-to keeps a separate dip-reentry sleeve rather than a defensive fallback.

"""
from photontest.advanced_strategy import AdvancedStrategy

SECTOR_ETFS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP"]

monthly_rotation = AdvancedStrategy(
    name="SectorRotation",
    side="long",
    entry_setup="EndOfMonth == 1 & C > MA(C, 200)",
    exit_rule="EndOfMonth == 1",                   # rebalance monthly
    setup_score="ROC(60)",                         # 3-month momentum rank
    max_positions=3,
    qty_type="percent",
    quantity=0.20,                                 # 20% each, 60% max rotation
)

dip_reentry = AdvancedStrategy(
    name="SectorDipReentry",
    side="long",
    entry_setup=(
        "C < MA(C, 20)"                           # below short-term mean
        " & C > MA(C, 200)"                        # but above long-term trend
        " & RSI(14) < 40"                          # with some oversold confirmation
    ),
    exit_rule="C > MA(C, 20) | bars_held >= 15",  # exit when mean recaptured
    setup_score="-RSI(14)",                        # most oversold sector first
    max_positions=2,
    qty_type="percent",
    quantity=0.15,                                 # 15% each, 30% max dip
)

strategies = [monthly_rotation, dip_reentry]
