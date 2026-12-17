"""Day-of-Week Calendar Effect (daily bars)

Demonstrates a "Turn-of-Week" calendar rule: decide after Monday close
and buy at the next trading open. Decide the exit after the first Wednesday-or-later close
(or the three-bar time stop), then sell at the next trading open.
Well-documented in academic literature since Gibbons & Hess (1981):
Monday tends to have negative returns, followed by a Tuesday-Wednesday
recovery. The strategy captures this reversal.

Universe: SPY — single liquid index ETF.
Timeframe: daily bars.

DSL features showcased: DayOfWeek calendar variable (1=Mon..5=Fri),
bars_held time exit, MA() trend filter.
"""
from photontest.advanced_strategy import AdvancedStrategy

strategy = AdvancedStrategy(
    name="DayOfWeek_Effect",
    side="long",
    entry_setup="DayOfWeek == 1 & C > MA(C, 200)",  # Monday-close signal; next-open fill
    exit_rule="DayOfWeek >= 3 | bars_held >= 3",     # Wednesday-or-later exit decision; next-open fill
    max_positions=1,
    qty_type="percent",
    quantity=0.95,
)
