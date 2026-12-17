"""Intraday Opening-Range Breakout (5-min bars)

Buy when price makes a new session high within the first hour.
Exit at end of day (flatten before close) or on a 0.5% stop loss.

Uses recent-bar highs plus SessionBarNum to approximate opening-range
breakouts on the currently supported intraday execution path.

Single-instrument intraday strategy on QQQ.
Demonstrates: EndOfDay, SessionBarNum, recent-bar breakout logic, intraday stop.

The reusable filtered recipe lives in
examples/strategy_library/intraday/opening_range_breakout_with_daily_filter.py.
This session-high variant keeps its distinct unfiltered breakout rule.
Completed-bar observations produce next-bar fills.

"""
from photontest.advanced_strategy import AdvancedStrategy

strategy = AdvancedStrategy(
    name="ORB_QQQ",
    side="long",
    entry_setup="H > SessionHigh[1] & SessionBarNum > 1 & SessionBarNum <= 12",
    exit_rule="EndOfDay == 1",
    exit_stop="fill_price * 0.995",
    max_positions=1,
    qty_type="percent",
    quantity=0.95,
)

ENGINE_OPTIONS = {"engine": "photon", "timeframe": "5m", "bars_per_session": 78, "calendar": "XNYS", "bar_label": "start"}  # declared early closes end EndOfDay
