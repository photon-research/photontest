"""MTF completed-bar alignment audit and semantics guard for Bug 36.

The confirmed Bug 36 cause is the exit-timing ledger, not MTF lookahead. This
module therefore freezes the completed-bar contract: Daily() and Weekly() may
only expose completed higher-timeframe bars. It does not attribute V1 profits
to lookahead.
"""
from __future__ import annotations

import pandas as pd

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

OPTS = {"timeframe": "5m", "bars_per_session": 78}


def _three_day_5m() -> pd.DataFrame:
    rows = []
    for base, day in ((100.0, "2024-01-02"), (200.0, "2024-01-03"), (300.0, "2024-01-04")):
        for ts in pd.date_range(f"{day} 09:30", periods=78, freq="5min"):
            rows.append(
                {"date": ts, "symbol": "QQQ", "O": base, "H": base + 1,
                 "L": base - 1, "C": base, "V": 1000.0}
            )
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def _four_week_daily() -> pd.DataFrame:
    rows = []
    for week, close in enumerate((100.0, 200.0, 300.0, 400.0)):
        for date in pd.date_range(
            pd.Timestamp("2024-01-01") + pd.Timedelta(days=week * 7),
            periods=5,
            freq="B",
        ):
            rows.append(
                {
                    "date": date,
                    "symbol": "QQQ",
                    "O": close,
                    "H": close + 1.0,
                    "L": close - 1.0,
                    "C": close,
                    "V": 1000.0,
                }
            )
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def test_daily_on_intraday_sees_only_completed_days() -> None:
    df = _three_day_5m()
    strat = AdvancedStrategy(
        name="mtf-align", side="long", entry_setup="Daily(C) > 150",
        exit_rule="bars_held >= 1", max_positions=1, qty_type="shares", quantity=1.0,
    )
    result = run_backtest(strat, df, 100_000.0, dict(OPTS))
    trades = result["trades"]
    assert trades, "the completed day-2 close (200) must eventually signal"
    first_entry = min(int(t["entry_date"]) for t in trades)
    day3_start = 2 * 78
    # Signal on day 3's first bar, next-bar entry fill on its second bar.
    assert first_entry == day3_start + 1


def test_weekly_on_daily_sees_only_completed_weeks() -> None:
    """Weekly(C) first becomes true on week 3 after week 2 closes at 200."""
    df = _four_week_daily()
    expected_weekly_closes = [100.0, 200.0, 300.0, 400.0]
    actual_weekly_closes = [
        float(df.xs("QQQ", level="symbol").iloc[start + 4]["C"])
        for start in (0, 5, 10, 15)
    ]
    assert actual_weekly_closes == expected_weekly_closes

    strat = AdvancedStrategy(
        name="weekly-align",
        side="long",
        entry_setup="Weekly(C) > 150",
        entry_time="this_close",
        exit_rule="bars_held >= 1",
        exit_time="this_close",
        max_positions=1,
        qty_type="shares",
        quantity=1.0,
    )
    result = run_backtest(strat, df, 100_000.0, {"timeframe": "1d"})

    first_signal_bar = min(int(trade["entry_date"]) for trade in result["trades"])
    assert first_signal_bar == 10
