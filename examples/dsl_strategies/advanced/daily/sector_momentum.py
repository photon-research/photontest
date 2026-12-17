"""Sector ETF Momentum Rotation

Monthly rotation into the top 3 sector ETFs ranked by 3-month momentum.
Only enter sectors in an uptrend (above 200-day MA). Rebalance at month-end.

Why it works: sector momentum is persistent — sectors that led over
the past quarter tend to continue outperforming. Monthly rebalancing
balances responsiveness with turnover costs. The MA(200) filter avoids
buying into downtrending sectors during bear markets.

Universe: XLK, XLF, XLE, XLV, XLI, XLY, XLP — SPDR sector ETFs.
Timeframe: daily bars.

DSL features showcased: EndOfMonth calendar rebalancing, MA(C,200) trend
filter, ROC(60) as setup_score for ranking, multi-position portfolio.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

SECTOR_ETFS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP"]

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="SectorMomentum",
    side="long",
    entry_setup="C > MA(C, 200) & EndOfMonth == 1",
    exit_rule="EndOfMonth == 1",
    setup_score="ROC(60)",
    max_positions=3,
    qty_type="percent",
    quantity=0.30,
)
