"""Donchian Channel Breakout (Turtle-Style)

The legendary Turtle Trading system adapted for ETFs: enter on a 20-day
high breakout via buy-stop order, exit on a 10-day low or 15% catastrophic stop.

Why it works: trend following captures fat tails. Donchian channels
naturally adapt breakout levels to recent range expansion.

Universe: SPY, QQQ, GLD, TLT — diversified trend targets.
Timeframe: daily bars.

DSL features showcased: Highest(), Lowest(), entry_stop (buy-stop order),
exit_stop (percentage trailing), setup_score for ranking breakout strength.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

SYMBOLS = ["SPY", "QQQ", "GLD", "TLT"]

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="Donchian_Breakout",
    side="long",
    entry_setup="C > MA(C, 50)",                         # trend filter
    entry_stop="Highest(H, 20)[1]",                      # buy-stop at 20-day high
    exit_rule="C < Lowest(L, 10)[1]",                    # exit on 10-day low break
    exit_stop="fill_price * 0.85",                        # 15% catastrophic stop
    setup_score="C / Lowest(L, 20)[1] - 1",              # rank by breakout strength
    max_positions=3,
    qty_type="percent",
    quantity=0.30,
)
