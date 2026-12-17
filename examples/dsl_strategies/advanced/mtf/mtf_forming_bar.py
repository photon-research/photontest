"""MTF: Forming-Bar (lag=0) Intraday Reversal (5-min bars)

Uses Daily(C, 0) — the *forming* daily close — to detect when today's
price is trading below yesterday's close, signalling an intraday dip.

Why it works: with lag=1 (default), Daily(C) reflects yesterday's close.
With lag=0, Daily(C, 0) returns the current 5-min close as the forming
daily close — a live proxy for "where the day stands now". This lets us
buy intraday when price dips below yesterday's close in an uptrend.

Universe: QQQ — single liquid index ETF (kept small for lag=0 speed).
Timeframe: 5-min bars.

Timing: observe the completed 5-minute signal bar and fill the next bar open.
Daily(C, 0) is the daily value forming as of that signal bar, not the final
close of the current day. It must not be filled at the signal bar open.

DSL features showcased: lag=0 forming bar (Daily(expr, 0)), mixing lag=0
and lag=1 in the same expression, live-updating higher-TF value.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="FormingBar_DipBuy",
    side="long",
    entry_setup=(
        "Daily(C, 0) < Daily(C) * 0.997"            # forming close 0.3%+ below yesterday
        " & Daily(C) > Daily(MA(C, 20))"            # yesterday close above 20d MA
        " & SessionBarNum > 12"                     # wait 1 hour into session
    ),
    exit_rule="EndOfDay == 1",                       # flatten end of day
    exit_stop="fill_price * 0.993",                  # 0.7% intraday stop
    max_positions=1,
    qty_type="percent",
    quantity=0.95,
)

ENGINE_OPTIONS = {"timeframe": "5m", "bars_per_session": 78, "calendar": "XNYS", "bar_label": "start"}  # declared early closes end EndOfDay
SYMBOLS = ["SPY", "QQQ", "IWM"]
