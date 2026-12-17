"""A partial ExitStop/ExitLimit (ExitQty < 1) on a strategy clock coarser than the bars fills once per owner period:
the order is placed once per period and a fill consumes it; the next period places it again ([PY] driver.py
_eval_intrabar_exits, RealTest). Before 2026-11-29 the Rust core re-filled it on every bar of a native clock period
(4h over 1h: the stop sold half of the rest every hour)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest


def _frame(freq: str, periods: int, start: str) -> pd.DataFrame:
    dates = pd.date_range(start, periods=periods, freq=freq, tz="UTC")
    close = np.full(periods, 100.0)
    close[periods // 3:] = np.linspace(99.0, 80.0, periods - periods // 3)  # through the stop, and it stays below
    frame = pd.DataFrame({"O": close, "H": close + 0.2, "L": close - 0.2, "C": close, "V": 1000.0},
                         index=pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"]))
    frame.attrs.update(timeframe="1h" if freq == "h" else "1d", bar_label="end")
    return frame


def _trades(core: str, frame: pd.DataFrame, clock: str, timeframe: str, kind: str):
    levels = ({"exit_stop": "FillPrice * 0.98", "exit_stop_qty": "0.5"} if kind == "stop"
              else {"exit_limit": "FillPrice * 0.98", "exit_limit_qty": "0.5"})
    side = "long" if kind == "stop" else "short"
    strategy = AdvancedStrategy(name="P", side=side, entry_setup="BarNum = 3", exit_rule="0", decision_timeframe=clock,
                                qty_type="shares", quantity=16, max_positions=1, **levels)
    result = run_backtest(strategy, frame, options={"timeframe": timeframe, "bar_label": "end", "core": core,
                                                    "market": "crypto"})
    if core == "rust_only":
        assert result["core_path"] == "rust"
    return [(t["entry_date"], t["exit_date"], t["shares"], round(t["exit_price"], 6)) for t in result["trades"]]


@pytest.mark.parametrize("kind", ["stop", "limit"])
@pytest.mark.parametrize("clock,freq,timeframe,periods,start", [
    ("4h", "h", "1h", 96, "2025-01-06 00:00"),
    ("1d", "h", "1h", 24 * 8, "2025-01-06 00:00"),
])
def test_partial_level_fills_once_per_owner_period(kind, clock, freq, timeframe, periods, start):
    pytest.importorskip("photon_rust_core")
    frame = _frame(freq, periods, start)
    rust = _trades("rust_only", frame, clock, timeframe, kind)
    assert rust == _trades("python", frame, clock, timeframe, kind)
    exits = [exit_row for _, exit_row, _, _ in rust]
    assert len(exits) > 2
    period = 4 if clock == "4h" else 24
    # one partial fill per owner period: no two fills in the same period
    assert len({row // period for row in exits}) == len(exits)
