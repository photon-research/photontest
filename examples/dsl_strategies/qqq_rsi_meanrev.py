"""QQQ RSI(3) Mean Reversion

Buy QQQ when RSI(3) drops below 20 (extreme oversold).
Exit when RSI(3) recovers above 50 or after 5 trading days.

Why it works: short-term RSI extremes on liquid index ETFs tend to revert
within a few days as mean-reversion traders and market makers absorb the
imbalance. One of the simplest and best-documented anomalies.

Universe: QQQ — single liquid index ETF.
Timeframe: daily bars.

DSL features showcased: RSI(), bars_held time exit, single-instrument setup.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="QQQ_RSI3_MR",
    side="long",
    entry_setup="RSI(3) < 20",
    exit_rule="RSI(3) > 50 | bars_held >= 5",
    max_positions=1,
    qty_type="percent",
    quantity=0.95,
)
