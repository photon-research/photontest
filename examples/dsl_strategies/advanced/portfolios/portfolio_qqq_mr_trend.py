"""QQQ Mean-Reversion + Trend Portfolio

Combines two complementary strategies on QQQ in one shared-cash portfolio:
- RSI(3) mean reversion: buys sharp dips, exits on recovery (short-term)
- Near-high trend: stays invested when near 52-week highs (long-term)

Why it works: during uptrends, the near-high strategy captures the bulk of
the move. During corrections, it steps aside — but the MR strategy fires on
the sharpest dips, picking up short-term profits. The two strategies are
active at different times, making efficient use of capital.

Universe: QQQ — single liquid index ETF.
Timeframe: daily bars.

DSL features showcased: multi-strategy list with shared capital, strategies
with different holding periods on same instrument, complementary timing,
Highest() with [1] lag, RSI() mean reversion.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

rsi_mr = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="QQQ_RSI_MR",
    side="long",
    entry_setup="RSI(3) < 20",                    # buy sharp dips
    exit_rule="RSI(3) > 50 | bars_held >= 5",     # exit on recovery or time
    max_positions=1,
    qty_type="percent",
    quantity=0.40,                                 # 40% of capital
)

near_high_trend = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="QQQ_NearHigh",
    side="long",
    entry_setup="C > Highest(C, 250)[1] * 0.90",  # within 10% of 52-week high
    exit_rule="C < Highest(C, 250)[1] * 0.90",    # exit on deeper correction
    max_positions=1,
    qty_type="percent",
    quantity=0.55,                                 # 55% of capital
)

strategies = [rsi_mr, near_high_trend]
