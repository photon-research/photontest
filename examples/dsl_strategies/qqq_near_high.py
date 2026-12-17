"""QQQ Near-High Trend Following

Hold QQQ when it trades within 10% of its rolling 250-day closing high.
Exit when drawdown from the rolling high exceeds 10%.

Why it works: a simple regime filter — markets spend most time near highs
during secular uptrends. Stepping aside during corrections avoids the
worst drawdowns while capturing the bulk of the trend.

Universe: QQQ — single liquid index ETF.
Timeframe: daily bars.

DSL features showcased: Highest(C, 250)[1] with lag to avoid lookahead,
percentage-based entry/exit thresholds, minimal parameter count.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="QQQ_NearHigh",
    side="long",
    entry_setup="C > Highest(C, 250)[1] * 0.90",
    exit_rule="C < Highest(C, 250)[1] * 0.90",
    max_positions=1,
    qty_type="percent",
    quantity=0.95,
)
