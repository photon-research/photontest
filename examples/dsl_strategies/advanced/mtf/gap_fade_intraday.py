"""Intraday Gap Fade — MTF strategy (5-min bars)

Fade morning gaps: when a stock opens significantly above yesterday's close,
short-term profit-takers tend to push price back toward the prior close.

Entry: gap-down > 0.3% below yesterday's close, buy the dip expecting
reversion toward the prior close. Wait for first 15 min to stabilize.
Exit: take profit near gap fill (yesterday's close) or end of day.

Why it works: overnight gaps in liquid ETFs partially revert during the
first 1-2 hours as liquidity absorbs the imbalance.

DSL features showcased: Daily(C) for yesterday's close,
exit_limit (profit target), exit_stop, SessionBarNum, EndOfDay.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="GapFade_Long",
    side="long",
    # Gap-down fade: open below yesterday's close, buy the dip
    entry_setup=(
        "C < Daily(C) * 0.997"                 # still trading > 0.3% below prev close
        " & SessionBarNum > 3"                  # wait 15 min
        " & SessionBarNum < 24"                 # only first 2 hours
    ),
    exit_rule="C > Daily(C) | EndOfDay == 1",   # close at gap fill or EOD
    exit_stop="fill_price * 0.995",              # 0.5% hard stop
    exit_limit="Daily(C) * 0.999",               # take profit near gap fill
    max_positions=1,
    qty_type="percent",
    quantity=0.95,
)

ENGINE_OPTIONS = {"timeframe": "5m", "bars_per_session": 78, "calendar": "XNYS", "bar_label": "start"}  # declared early closes end EndOfDay
SYMBOLS = ["SPY", "QQQ"]
