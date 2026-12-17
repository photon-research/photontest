"""Bollinger Band Mean Reversion

Buy when price drops below the lower Bollinger Band (2 standard deviations
below the 20-day mean), exit when price returns to the mean.

Why it works: extreme deviations from the volatility envelope tend to revert.
Unlike fixed-threshold RSI, Bollinger Bands adapt to each instrument's own
volatility regime — wider bands in volatile markets, tighter in calm ones.

Universe: SPY, QQQ, IWM, DIA, EFA — liquid ETFs.
Timeframe: daily bars.

DSL features showcased: StdDev(), MA(), volatility-relative entries,
setup_score for ranking by band penetration depth.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

SYMBOLS = ["SPY", "QQQ", "IWM", "DIA", "EFA"]
# StdDev() requires the arrays engine path
ENGINE_OPTIONS = {"use_arrays_single": True, "use_arrays_multi": True}

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="Bollinger_MR",
    side="long",
    entry_setup=(
        "C < MA(C, 20) - StdDev(C, 20) * 2"    # below lower Bollinger Band
        " & C > MA(C, 200)"                      # long-term uptrend filter
    ),
    exit_rule="C > MA(C, 20) | bars_held >= 10",  # revert to mean or time exit
    exit_stop="fill_price * 0.95",                 # 5% hard stop
    setup_score="MA(C, 20) - C",                   # deepest below band first
    max_positions=3,
    qty_type="percent",
    quantity=0.30,
)
