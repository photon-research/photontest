"""Volume-Confirmed Breakout

Enter breakouts only when accompanied by a volume surge — the strongest
confirmation that institutional money is driving the move, not noise.

Why it works: volume validates price action. Breakouts on thin volume
often fail (false breakouts), while high-volume breakouts signal genuine
demand imbalance and tend to follow through.

Universe: SPY, QQQ, IWM — liquid ETFs with meaningful volume signals.
Timeframe: daily bars.

DSL features showcased: V (volume) in expressions, volume surge filter,
Highest() for breakout level, MA() for trend context.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

SYMBOLS = ["SPY", "QQQ", "IWM"]
# Volume expressions with offsets require the arrays engine path
ENGINE_OPTIONS = {"use_arrays_single": True, "use_arrays_multi": True}

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="Volume_Breakout",
    side="long",
    entry_setup=(
        "C > Highest(H, 20)[1]"                  # price breakout above 20-day high
        " & V > V[1] * 1.3"                      # volume 30%+ above yesterday
        " & C > MA(C, 50)"                        # above intermediate trend
    ),
    exit_rule="C < MA(C, 20)",                    # exit on trend weakness
    exit_stop="fill_price * 0.95",                # 5% hard stop
    setup_score="C / Highest(H, 20)[1] - 1",     # strongest breakout first
    max_positions=2,
    qty_type="percent",
    quantity=0.45,
)
