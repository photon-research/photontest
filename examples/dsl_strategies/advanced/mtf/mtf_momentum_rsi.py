"""MTF: Daily momentum + RSI dip-buy (5-min, multi-ETF)

Two-level timeframe filter:
  - Daily: above 20-day MA (uptrend) AND RSI(14) < 55 (not overbought)
  - Intraday: price dropped > 0.2% from yesterday's close (intraday dip)
  - After first 30 min, rank by drop size (biggest dip first)
  - Exit: intraday RSI recovery or end of day, 1% stop

Rationale: buying intraday dips when daily trend is positive but RSI not
overbought is one of the highest edge-per-trade systematic patterns.
The daily filter avoids catching falling knives in downtrends.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="MTF_Mom_RSI",
    side="long",
    entry_setup=(
        "Daily(C) > Daily(MA(C, 20))"
        " & Daily(RSI(14)) < 55"
        " & (Daily(C) - C) / Daily(C) > 0.002"
        " & SessionBarNum > 6"
    ),
    exit_rule="RSI(14) > 60 | EndOfDay == 1",
      setup_score="(Daily(C) - C) / Daily(C)",
    exit_stop="fill_price * 0.99",
    max_positions=2,
    qty_type="percent",
    quantity=0.45,
)

ENGINE_OPTIONS = {"timeframe": "5m", "bars_per_session": 78, "calendar": "XNYS", "bar_label": "start"}  # declared early closes end EndOfDay
