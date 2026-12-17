"""Dual Moving Average Crossover with Percentage Stop

The most famous systematic strategy: go long when the fast MA crosses above
the slow MA (golden cross), exit on cross-under or a 7% stop from entry.

Why it works: captures sustained trends by riding the momentum between two
smoothing horizons. The percentage stop caps downside on false signals.

Universe: SPY, QQQ — trending large-cap ETFs.
Timeframe: daily bars.

DSL features showcased: MA(), exit_stop with fill_price, ROC(), setup_score.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

SYMBOLS = ["SPY", "QQQ"]

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="DualMA_ATRTrail",
    side="long",
    entry_setup="MA(C, 20) > MA(C, 50) & C > MA(C, 50)",
    exit_rule="MA(C, 20) < MA(C, 50)",
    exit_stop="fill_price * 0.93",
    setup_score="ROC(20)",
    max_positions=2,
    qty_type="percent",
    quantity=0.45,
)
