"""MTF: Daily ATR volatility-scaled intraday mean reversion (5-min, multi-ETF)

Classic volatility-adaptive mean reversion:
  - Daily ATR(10) scales the entry threshold dynamically
  - Enter when intraday price drops sufficiently below yesterday's close
  - Rank by largest drop (most oversold first)
  - Exit on RSI recovery or end of day

Rationale: fixed-threshold MR fails in low-vol regimes (too few entries) and
high-vol regimes (stops hit). ATR-scaled thresholds adapt automatically.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="MTF_Vol_MR",
    side="long",
    entry_setup=(
        "(Daily(C) - C) > Daily(ATR(10)) * 0.15"
        " & SessionBarNum > 6"
    ),
    exit_rule="RSI(14) > 55 | EndOfDay == 1",
      setup_score="Daily(C) - C",
    exit_stop="fill_price * 0.99",
    max_positions=2,
    qty_type="percent",
    quantity=0.45,
)

ENGINE_OPTIONS = {"timeframe": "5m", "bars_per_session": 78, "calendar": "XNYS", "bar_label": "start"}  # declared early closes end EndOfDay
