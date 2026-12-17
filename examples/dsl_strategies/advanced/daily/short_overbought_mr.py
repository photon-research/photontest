"""Short Overbought Mean Reversion

Short ETFs when RSI(2) spikes above 95 (extreme greed), cover when RSI
drops below 50 or after 5 days — the mirror image of classic long MR.

Why it works: mean-reversion on the short side captures snap-back after
extended 2-day rallies. Works best in choppy or range-bound regimes.

Universe: SPY, QQQ, IWM — liquid ETFs with active options hedging.
Timeframe: daily bars.

DSL features showcased: side="short", RSI(), bars_held time exit,
setup_score for ranking by overbought extremity, multi-position.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

SYMBOLS = ["SPY", "QQQ", "IWM"]

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="Short_Overbought_MR",
    side="short",
    entry_setup="RSI(2) > 95 & C > MA(C, 200)",   # extreme overbought + uptrend
    exit_rule="RSI(2) < 50 | bars_held >= 5",       # cover on reversion or time
    exit_stop="fill_price * 1.03",                   # 3% stop (buy back above)
    setup_score="RSI(2)",                            # most overbought first
    max_positions=2,
    qty_type="percent",
    quantity=0.30,
)
