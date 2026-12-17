"""Offline session-Data/RelVol/SameBar example with adequate history.

Four three-bar sessions provide two completed sessions before the first
eligible ``RelVol(2)`` and ``SameBarAvg(..., 2)`` values.  ``SessionClose`` is
a named Data item scoped to the ``rth`` session.  The run is a mechanics and
warmup demonstration, not a performance claim.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest


INITIAL_CAPITAL = 100_000.0


def synthetic_session_data() -> pd.DataFrame:
    """Return four complete three-bar sessions with rising volume."""
    rows: list[tuple[pd.Timestamp, str, float, float, float, float, float]] = []
    for day, closes in zip(
        (6, 7, 8, 9),
        ((101.0, 102.0, 103.0), (201.0, 202.0, 203.0),
         (301.0, 302.0, 303.0), (401.0, 402.0, 403.0)),
    ):
        for hour, close in zip((9, 10, 11), closes):
            rows.append(
                (
                    pd.Timestamp(f"2025-01-{day:02d} {hour:02d}:00Z"),
                    "SYNTH",
                    close,
                    close,
                    close,
                    close,
                    10.0 * (day - 5),
                )
            )
    frame = pd.DataFrame(
        rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]
    ).set_index(["date", "symbol"])
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def session_data_strategy() -> AdvancedStrategy:
    """Use named session Data plus elapsed-session history functions."""
    return AdvancedStrategy(
        name="SessionData",
        side="long",
        decision_timeframe="1h",
        session="rth",
        entry_setup=(
            "RelVol(2) > 1 and SameBarAvg(SessionClose, 2) > 100"
        ),
        entry_time="this_close",
        exit_rule="False",
        qty_type="shares",
        quantity=1,
        max_positions=1,
    )


ENGINE_OPTIONS: dict[str, Any] = {
    "timeframe": "1h",
    "sessions": {"rth": "08:00 - 11:00"},
    "data_definitions": {
        "SessionClose": {
            "expression": "C",
            "bar_size": "1h",
            "session": "rth",
        }
    },
    "liquidate_on_end": True,
    "time_index_guard": "off",
}


def run_example() -> dict[str, Any]:
    """Run the session Data/RelVol/SameBar example."""
    result = run_backtest(
        session_data_strategy(),
        synthetic_session_data(),
        initial_capital=INITIAL_CAPITAL,
        options=dict(ENGINE_OPTIONS),
    )
    if not isinstance(result, dict):
        raise TypeError(f"expected one strategy result, got {type(result).__name__}")
    return result


def main() -> None:
    result = run_example()
    trade = result["trades"][0]
    print("Session Data/RelVol/SameBar example; warmup mechanics only.")
    print(
        f"first eligible entry: {trade['entry_timestamp']} at {trade['entry_price']:g}; "
        f"exit: {trade['exit_timestamp']} at {trade['exit_price']:g}; "
        f"final equity: {result['final_equity']:.2f}"
    )


if __name__ == "__main__":
    main()
