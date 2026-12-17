"""Long/Short ETF Portfolio

Combines a long momentum strategy with a short mean-reversion strategy
in a shared-cash portfolio. Demonstrates multi-strategy backtesting.

Long sleeve: buy ETFs with strong momentum (ROC(20) > 5%, above 50-day MA).
Short sleeve: short ETFs with extreme RSI(2) > 95, cover on RSI(2) < 50.

Why it works: combining orthogonal alpha sources (momentum + short MR)
in a single portfolio reduces correlation to the market and smooths equity
curves. The long side captures trends; the short side profits from
overbought snap-backs, partially hedging long exposure.

Universe: SPY, QQQ, IWM, DIA, EFA — liquid broad-market ETFs.
Timeframe: daily bars.

DSL features showcased: multi-strategy list (strategies=[...]),
side="long" + side="short" in one portfolio, use_arrays_multi=True,
bars_held time exit, setup_score ranking.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

LIQUID_ETFS = ["SPY", "QQQ", "IWM", "DIA", "EFA"]

long_momentum = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="LongMomentum",
    side="long",
    entry_setup="C > MA(C, 50) & ROC(20) > 5",
    exit_rule="C < MA(C, 50) | bars_held >= 60",
    setup_score="ROC(20)",
    max_positions=3,
    qty_type="percent",
    quantity=0.15,
)

short_overbought = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="ShortOverbought",
    side="short",
    entry_setup="RSI(2) > 95",
    exit_rule="RSI(2) < 50 | bars_held >= 5",
    setup_score="RSI(2)",
    max_positions=2,
    qty_type="percent",
    quantity=0.10,
)

strategies = [long_momentum, short_overbought]
