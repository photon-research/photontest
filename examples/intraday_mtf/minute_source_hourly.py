"""Minute-source variant of ``daily_daily_hourly.py``.

The same three clock declarations run over one-minute source bars while the
requested test clock remains hourly.  The minute bars are synthetic and cover
three 60-minute periods per day, so this example needs no provider or calendar
service.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest
from examples.intraday_mtf.daily_daily_hourly import (
    INITIAL_CAPITAL,
    _common_strategy_fields,
)


ENGINE_OPTIONS: dict[str, Any] = {
    "timeframe": "1h",
    "bars_per_session": 3,
    "time_index_guard": "off",
    "liquidate_on_end": True,
    "allocator_mode": "realtest",
    "selector_mode": "realtest",
    "fee_model": "commission",
    "stats_groups": {
        "Combined": {
            "members": ["DailyLimit", "DailyNextOpen", "Hourly"],
            "max_same_symbol": 2,
        }
    },
}


def synthetic_minute_data() -> pd.DataFrame:
    """Expand the core example's nine hourly OHLC bars into 540 one-minute rows."""
    hourly_rows = [
        (100, 101, 99, 100),
        (101, 102, 100, 101),
        (102, 104, 101, 103),
        (103, 105, 102, 104),
        (104, 106, 103, 105),
        (105, 107, 104, 106),
        (106, 108, 105, 107),
        (107, 109, 106, 108),
        (108, 110, 107, 109),
    ]
    rows: list[tuple[pd.Timestamp, str, float, float, float, float, float]] = []
    for block, (day, hour) in enumerate(
        (day, hour) for day in (6, 7, 8) for hour in (9, 10, 11)
    ):
        open_, high, low, close = hourly_rows[block]
        labels = pd.date_range(
            f"2025-01-{day:02d} {hour:02d}:01",
            periods=60,
            freq="min",
        )
        closes = np.linspace(open_, close, num=60)
        for minute, timestamp in enumerate(labels):
            touch_low = 98.0 if (day, hour, minute) == (7, 10, 30) else min(open_, close)
            rows.append(
                (
                    timestamp,
                    "SYNTH",
                    open_ if minute == 0 else float(closes[minute - 1]),
                    high if minute == 59 else max(open_, close),
                    touch_low,
                    float(closes[minute]),
                    1000.0 / 60.0,
                )
            )
    frame = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
    frame = frame.set_index(["date", "symbol"])
    frame.attrs.update(timeframe="1m", bar_label="end")
    return frame


def minute_strategies() -> list[AdvancedStrategy]:
    """Keep the daily declarations and use close values for hourly boundaries."""
    common = _common_strategy_fields()
    return [
        AdvancedStrategy(
            name="DailyLimit",
            decision_timeframe="1d",
            daily_setup="V > 0",
            entry_setup="C > 100",
            entry_time="intraday",
            entry_limit="C - 5",
            exit_rule="BarDate == 20250107",
            exit_time="this_close",
            **common,
        ),
        AdvancedStrategy(
            name="DailyNextOpen",
            decision_timeframe="1d",
            daily_setup="V > 0",
            entry_setup="BarDate == 20250107 and C > 100",
            entry_time="next_open",
            exit_rule="BarDate == 20250108",
            exit_time="this_close",
            **common,
        ),
        AdvancedStrategy(
            name="Hourly",
            decision_timeframe="1h",
            entry_setup="BarDate == 20250106 and C == 100",
            entry_time="this_close",
            exit_rule="C == 101",
            exit_time="this_close",
            **common,
        ),
    ]


def run_minute_example() -> list[dict[str, Any]]:
    """Run the same daily/hourly intent with one-minute source bars."""
    result = run_backtest(
        minute_strategies(),
        synthetic_minute_data(),
        initial_capital=INITIAL_CAPITAL,
        options=dict(ENGINE_OPTIONS),
    )
    if not isinstance(result, list):
        raise TypeError(f"expected portfolio result list, got {type(result).__name__}")
    return result


def main() -> None:
    results = run_minute_example()
    print("Synthetic minute-source/hourly-test example; mechanics only, not performance evidence.")
    for result in results:
        if result.get("strategy_name") in {"PORTFOLIO", "UNALLOCATED_CASH"}:
            continue
        for trade in result.get("trades", []):
            print(
                f"{result['strategy_name']}: {trade['entry_timestamp']} "
                f"{trade['entry_price']:g} -> {trade['exit_timestamp']} "
                f"{trade['exit_price']:g} ({trade['entry_kind']}, pnl={trade['pnl']:g})"
            )
    portfolio = next(row for row in results if row.get("strategy_name") == "PORTFOLIO")
    print(f"Minute-source portfolio final equity: {portfolio['final_equity']:.2f}")


if __name__ == "__main__":
    main()
