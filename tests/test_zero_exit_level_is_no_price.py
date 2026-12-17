"""An ExitLimit or ExitStop of exactly 0 is no price (RTS_LANGUAGE.md section 9), as for an entry leg.

`IF(switch, level, 0)` turns a target or a stop off. A long's target and a short's stop at 0 were real
levels, through at once, so the position closed at the next open instead of by its rule (2026-12-16,
the limit-order variants of the quickstart book). Each core must leave the position to its ExitRule."""
from __future__ import annotations

import pandas as pd
import pytest

from photontest.realtest_execution import run_rts

SCRIPT = """Settings:
    DataFile: {data}
    BarSize: Daily
    StartDate: Earliest
    EndDate: Latest
    AccountSize: 100000

Strategy: Zero
    Side: {side}
    EntrySetup: BarNum = 2
    EntryTime: ThisClose
    {field}: IF(BarNum > 1000, H, 0)
    ExitRule: BarsHeld >= 3
    ExitTime: ThisClose
    QtyType: Shares
    Quantity: 100
"""


@pytest.mark.parametrize("options", [{"core": "rust_only"}, {"core": "python"},
                                     {"core": "python", "bar_core": "off"}], ids=["rust", "kernel", "loop"])
@pytest.mark.parametrize("field,side", [("ExitLimit", "Long"), ("ExitStop", "Short")])
def test_a_zero_exit_level_places_no_order(tmp_path, field, side, options):
    dates = pd.bdate_range("2024-01-01", periods=8)
    bars = pd.DataFrame({"date": dates, "symbol": "AAA", "O": 100.0, "H": 101.0, "L": 99.0, "C": 100.0,
                         "V": 1e6}).set_index(["date", "symbol"])
    bars.to_parquet(tmp_path / "bars.parquet")
    script = tmp_path / "zero.rts"
    script.write_text(SCRIPT.format(data=tmp_path / "bars.parquet", side=side, field=field))
    result = run_rts(script, engine_options=options)
    trades = [trade for raw in result.results for trade in raw.get("trades") or []
              if trade.get("strategy") != trade.get("strategy") or trade.get("strategy") is None]
    assert [(int(t["entry_date"]), int(t["exit_date"])) for t in trades] == [(1, 4)], trades
