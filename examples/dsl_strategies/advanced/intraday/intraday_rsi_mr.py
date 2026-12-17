"""Intraday RSI Mean Reversion (5-min bars, multi-instrument)

Buy oversold ETFs intraday (RSI(14) on 5-min bars < 25).
Exit when RSI recovers above 50, or flatten at end of day.
Rank by most oversold.

Why it works: intraday mean-reversion captures temporary liquidity
imbalances visible in the 5-min RSI. The multi-instrument approach
lets capital flow to whichever ETF is most dislocated at any moment.

Universe: SPY, QQQ, IWM — liquid ETFs on 5-min bars.
Timeframe: 5-min bars (78 bars per session).

DSL features showcased: RSI(14) on intraday bars, EndOfDay flatten,
setup_score="-RSI(14)" ranking, SessionBarNum entry gate, multi-position.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

INTRADAY_ETFS = ["SPY", "QQQ", "IWM"]

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="ID_RSI_MR",
    side="long",
    entry_setup="RSI(14) < 25 & SessionBarNum > 6",
    exit_rule="RSI(14) > 50 | EndOfDay == 1",
    setup_score="-RSI(14)",
    max_positions=2,
    qty_type="percent",
    quantity=0.45,
)

ENGINE_OPTIONS = {"engine": "photon", "timeframe": "5m", "bars_per_session": 78, "calendar": "XNYS", "bar_label": "start"}  # declared early closes end EndOfDay
