"""MTF: Daily trend filter + intraday breakout (5-min bars)

Classic institutional intraday pattern:
  - Daily filter: price above 20-day SMA (uptrend)
  - Intraday entry: fresh short-term high after first 30 min, confirming direction
  - Exit: end of day or 0.7% stop loss

Rationale: only trade breakouts WITH the daily trend. Avoids mean-reversion
traps in trending markets and breakout fakeouts in downtrends.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="MTF_Trend_Breakout",
    side="long",
  entry_setup="Daily(C) > Daily(MA(C, 20)) & H > SessionHigh[1] & SessionBarNum > 6",
    exit_rule="EndOfDay == 1",
    exit_stop="fill_price * 0.993",
    max_positions=1,
    qty_type="percent",
    quantity=0.95,
)

ENGINE_OPTIONS = {"timeframe": "5m", "bars_per_session": 78, "calendar": "XNYS", "bar_label": "start"}  # declared early closes end EndOfDay
