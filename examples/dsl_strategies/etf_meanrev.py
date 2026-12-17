"""Multi-ETF RSI(2) Mean Reversion

Buy the most oversold ETFs when RSI(2) < 10.
Exit when RSI(2) recovers above 60 or after 5 days.
Rank candidates by most oversold (lowest RSI first).

Why it works: diversifying the RSI MR signal across multiple ETFs
improves consistency versus single-instrument. The setup_score ranking
ensures capital is allocated to the most extreme (highest-probability)
opportunities first.

Universe: SPY, QQQ, IWM, DIA, EFA — liquid broad-market ETFs.
Timeframe: daily bars.

DSL features showcased: RSI(), setup_score="-RSI(2)" for ranking,
multi-position portfolio, bars_held time exit.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

LIQUID_ETFS = ["SPY", "QQQ", "IWM", "DIA", "EFA"]

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="ETF_RSI2_MR",
    side="long",
    entry_setup="RSI(2) < 10",
    exit_rule="RSI(2) > 60 | bars_held >= 5",
    setup_score="-RSI(2)",
    max_positions=3,
    qty_type="percent",
    quantity=0.30,
)
