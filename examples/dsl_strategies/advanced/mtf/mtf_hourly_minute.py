"""MTF: Hourly Trend + Minute-Level Precision Entry (5-min bars)

Triple-screen inspired: use hourly RSI for intermediate direction, then
enter on 5-min pullbacks within the hourly trend.

Why it works: the hourly timeframe smooths noise while the 5-min entry
gets better fills during pullbacks within the larger move.

DSL features showcased: Hourly() MTF function, TF(H1, ...) generic form,
multi-timeframe with non-Daily higher TF, SessionBarNum, exit_stop.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="Hourly_5m_Pullback",
    side="long",
    entry_setup=(
        "Hourly(RSI(14)) > 40"                  # hourly trend not oversold
        " & Hourly(RSI(14)) < 65"               # but not overbought either
        " & Hourly(C) > Hourly(MA(C, 10))"      # hourly uptrend
        " & RSI(14) < 30"                        # 5-min pullback (oversold)
        " & SessionBarNum > 6"                   # skip first 30 min
    ),
    exit_rule="RSI(14) > 60 | EndOfDay == 1",
    exit_stop="fill_price * 0.993",
    setup_score="-RSI(14)",                      # most oversold first
    max_positions=2,
    qty_type="percent",
    quantity=0.45,
)

ENGINE_OPTIONS = {"engine": "photon", "timeframe": "5m", "bars_per_session": 78, "calendar": "XNYS", "bar_label": "start"}  # declared early closes end EndOfDay
SYMBOLS = ["SPY", "QQQ", "IWM"]
