"""RSI(2) Mean Reversion with Limit Entry + Stop/Target

Buy oversold dips via limit order (below current price) for better fills,
with both a stop loss and a profit target. This showcases all three
advanced order types simultaneously.

Why it works: limit entry improves average cost basis on MR trades.
The exit_limit (profit target) locks in gains before the reversion fades,
while exit_stop caps downside on continued selloffs.

Universe: SPY, QQQ, IWM, DIA, EFA — liquid diversified ETFs.
Timeframe: daily bars.

DSL features showcased: entry_limit (buy below market), exit_stop,
exit_limit, ATR() for adaptive pricing, setup_score ranking.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

SYMBOLS = ["SPY", "QQQ", "IWM", "DIA", "EFA"]

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="RSI_LimitEntry",
    side="long",
    entry_setup="RSI(2) < 10",                      # extreme oversold
    entry_limit="C - ATR(14) * 0.1",                # limit: buy slightly below close
    exit_rule="RSI(2) > 65 | bars_held >= 5",       # exit on recovery or time
    exit_stop="fill_price * 0.97",                   # 3% hard stop
    exit_limit="fill_price * 1.03",                  # 3% profit target
    setup_score="-RSI(2)",                           # most oversold first
    max_positions=3,
    qty_type="percent",
    quantity=0.30,
)
