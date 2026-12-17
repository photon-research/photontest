"""MTF: Weekly Trend Filter + Intraday Pullback (5-min bars)

Three-timeframe alignment: weekly uptrend confirms the macro direction,
daily provides the immediate context, and 5-min RSI catches pullback entries.

Why it works: trading in the direction of the weekly trend greatly reduces
false breakouts. Adding the daily trend as a second filter creates a
high-conviction setup. The 5-min RSI entry optimizes timing.

Universe: SPY, QQQ, IWM — liquid broad-market ETFs.
Timeframe: 5-min bars.

DSL features showcased: Weekly() MTF function for highest timeframe,
Daily() for intermediate filter, triple-timeframe alignment,
setup_score, SessionBarNum, EndOfDay flatten.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="Weekly_Trend_Pullback",
    side="long",
    entry_setup=(
        "Weekly(C) > Weekly(MA(C, 10))"             # weekly uptrend (10-week MA)
        " & Daily(C) > Daily(MA(C, 20))"            # daily uptrend (20-day MA)
        " & RSI(14) < 30"                           # 5-min pullback
        " & SessionBarNum > 6"                      # skip first 30 min
    ),
    exit_rule="RSI(14) > 60 | EndOfDay == 1",       # exit on recovery or EOD
    exit_stop="fill_price * 0.993",                  # 0.7% intraday stop
    setup_score="-RSI(14)",                          # most oversold first
    max_positions=2,
    qty_type="percent",
    quantity=0.45,
)

ENGINE_OPTIONS = {"timeframe": "5m", "bars_per_session": 78, "calendar": "XNYS", "bar_label": "start"}  # declared early closes end EndOfDay
SYMBOLS = ["SPY", "QQQ", "IWM"]
