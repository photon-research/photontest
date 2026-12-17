"""S&P 500 Momentum Rotation (selection-free universe)

Classic Jegadeesh & Titman momentum: monthly rebalance into the top 20
stocks by 12-month return, filtered by 200-day MA for trend confirmation.

Why it works: momentum is the strongest documented equity anomaly. Stocks
that outperformed over the past year tend to continue outperforming for
1-3 months. The 200d MA filter avoids catching falling knives.

Universe: S&P 500 (point-in-time via flexdata, survivorship-bias-free).
Timeframe: daily bars.

DSL features showcased: EndOfMonth rebalancing, ROC(252) as setup_score
for cross-sectional ranking, MA(C, 200) trend filter, large universe
with max_positions=20.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="SP500_Momentum",
    side="long",
    entry_setup="EndOfMonth == 1 & C > MA(C, 200) & ROC(252) > 0",
    exit_rule="EndOfMonth == 1",                   # rebalance monthly
    exit_stop="fill_price * 0.85",                 # 15% hard stop
    setup_score="ROC(252)",                        # 12-month momentum rank
    max_positions=20,
    qty_type="percent",
    quantity=0.05,                                 # 5% each, 100% max
)

ENGINE_OPTIONS = {"use_arrays_single": True, "use_arrays_multi": True}
