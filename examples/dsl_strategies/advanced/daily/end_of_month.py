"""End-of-Month Calendar Effect

A well-documented anomaly: equity markets tend to rally in the last few
trading days of each month and the first day of the next (pension fund
flows, window dressing, payroll-driven buying).

Entry: decide at the last trading close of the month, fill next trading open.
Exit: decide when bars_held >= 3, then fill the following trading open.

Why it works: structural fund flows create a small but persistent edge
at month boundaries, documented since the 1980s.

Universe: SPY — broadest equity exposure.
Timeframe: daily bars.

DSL features showcased: EndOfMonth calendar variable, bars_held time exit.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

SYMBOLS = ["SPY"]

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="EndOfMonth_Effect",
    side="long",
    entry_setup="EndOfMonth == 1 & C > MA(C, 200)",    # month-end close signal; next-open fill
    exit_rule="bars_held >= 3",                          # three-bar exit decision; next-open fill
    max_positions=1,
    qty_type="percent",
    quantity=0.95,
)
