"""MACD Signal-Line Crossover

The classic Gerald Appel momentum system: go long when MACD crosses above
its signal line in positive territory, exit on bearish crossover.

Why it works: MACD captures the convergence/divergence of two EMAs —
when the fast EMA pulls away from the slow EMA, momentum is accelerating.
The signal line crossover provides a smoothed timing trigger.

Universe: SPY, QQQ — trending large-cap ETFs.
Timeframe: daily bars.

DSL features showcased: MACD(12,26), MACDS(12,26,9) signal line,
EMA() for trend filter, setup_score with momentum strength.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

SYMBOLS = ["SPY", "QQQ"]
# MACD/MACDS/EMA require the arrays engine path
ENGINE_OPTIONS = {"use_arrays_single": True, "use_arrays_multi": True}

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="MACD_Trend",
    side="long",
    entry_setup=(
        "MACD(12, 26) > MACDS(12, 26, 9)"       # bullish crossover
        " & MACD(12, 26) > 0"                     # positive MACD (uptrend)
        " & C > EMA(C, 50)"                       # above EMA trend filter
    ),
    exit_rule="MACD(12, 26) < MACDS(12, 26, 9)",  # bearish crossover
    exit_stop="fill_price * 0.93",                 # 7% hard stop
    setup_score="MACD(12, 26)",                    # strongest momentum first
    max_positions=2,
    qty_type="percent",
    quantity=0.45,
)
