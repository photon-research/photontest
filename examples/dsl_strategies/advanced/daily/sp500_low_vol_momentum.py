"""S&P 500 Low-Volatility Momentum (selection-free universe)

Combines momentum with a volatility penalty: ranks stocks by
ROC(126) / StdDev(C, 60) — a rolling Sharpe-like ratio. This
selects stocks with strong half-year returns relative to their
recent volatility, producing smoother portfolio returns.

Why it works: pure momentum can be whipsaw-prone. Normalizing by
volatility tilts toward steady gainers rather than speculative
spikes. Academic evidence (Novy-Marx 2012, Asness 2014) supports
combining momentum with quality/low-vol factors.

Universe: S&P 500 (point-in-time via flexdata, survivorship-bias-free).
Timeframe: daily bars.

DSL features showcased: StdDev() in setup_score, composite ranking
expression (ROC/StdDev), EndOfMonth rebalancing, arrays engine
required for StdDev, large-universe portfolio.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="SP500_LowVol_Mom",
    side="long",
    entry_setup=(
        "EndOfMonth == 1"
        " & C > MA(C, 200)"                        # uptrend filter
        " & ROC(126) > 0"                          # positive 6m momentum
    ),
    exit_rule="EndOfMonth == 1",                   # rebalance monthly
    exit_stop="fill_price * 0.85",                 # 15% hard stop
    setup_score="ROC(126) / StdDev(C, 60)",        # Sharpe-like momentum rank
    max_positions=20,
    qty_type="percent",
    quantity=0.05,                                 # 5% each, 100% max
)

ENGINE_OPTIONS = {"use_arrays_single": True, "use_arrays_multi": True}
