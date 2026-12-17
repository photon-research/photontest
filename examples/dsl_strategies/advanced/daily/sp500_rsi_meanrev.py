"""S&P 500 RSI(2) Mean Reversion (selection-free universe)

Buy extreme RSI dips across the S&P 500, ranking by most oversold.
Only trades stocks above the 200-day MA (long-term uptrend filter)
to avoid value traps and delisting candidates.

Why it works: short-term mean reversion on liquid large-caps is one
of the most robust effects in equity markets. The large universe
provides many opportunities even with an RSI < 10 threshold.

Universe: S&P 500 (point-in-time via flexdata, survivorship-bias-free).
Timeframe: daily bars.

DSL features showcased: RSI(2) on large universe, setup_score="-RSI(2)"
for cross-sectional oversold ranking, MA(C, 200) regime filter,
bars_held time exit, 500-symbol backtest.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="SP500_RSI_MR",
    side="long",
    entry_setup="RSI(2) < 10 & C > MA(C, 200)",    # dip in uptrend
    exit_rule="RSI(2) > 70 | bars_held >= 3",       # exit on bounce or time
    setup_score="-RSI(2)",                          # most oversold first
    max_positions=10,
    qty_type="percent",
    quantity=0.10,                                  # 10% each, 100% max
)

ENGINE_OPTIONS = {"use_arrays_single": True, "use_arrays_multi": True}
