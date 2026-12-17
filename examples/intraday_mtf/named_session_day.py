"""Show Bar expiry versus Day carry across a named session's lunch break."""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest


def run_example(tif="day"):
    labels = pd.date_range("2025-01-06 08:30Z", "2025-01-06 14:00Z", freq="30min")
    frame = pd.DataFrame(
        {"O": 110., "H": 111., "L": 109., "C": 110., "V": 1000.},
        index=pd.MultiIndex.from_product([labels, ["SYNTH"]], names=["date", "symbol"]),
    )
    frame.loc[(pd.Timestamp("2025-01-06 09:00Z"), "SYNTH"), ["C", "L"]] = [100., 99.]
    # A touch during the break cannot fill. A later in-session touch can.
    frame.loc[(pd.Timestamp("2025-01-06 10:30Z"), "SYNTH"), "L"] = 80.
    frame.loc[(pd.Timestamp("2025-01-06 14:00Z"), "SYNTH"), "L"] = 85.
    frame.attrs.update(timeframe="30m", bar_label="end")
    strategy = AdvancedStrategy(
        name="NamedDayLimit", side="long", decision_timeframe="1h", session="split",
        entry_setup="C == 100", entry_time="intraday", entry_limit="C - 10",
        entry_order_tif=tif, exit_rule="False", qty_type="shares", quantity=1,
        max_positions=1,
    )
    return run_backtest(strategy, frame, initial_capital=100_000., options={
        "timeframe": "30m", "sessions": {"split": "08:00 - 10:00, 12:00 - 14:00"},
        "liquidate_on_end": True,
        "time_index_guard": "off",
    })


if __name__ == "__main__":
    for tif in ("bar", "day"):
        result = run_example(tif)
        print(f"{tif}: {len(result['trades'])} trades")
        for trade in result["trades"]:
            print(f"  {trade['entry_timestamp']} at {trade['entry_price']}")
