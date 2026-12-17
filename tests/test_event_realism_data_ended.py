"""EVT-2 for costs: a forced close on a row without event state (a wholly missing row) reads no
event-realism cost. The 1d data_ended close of a symbol whose data ended raised before
("event_realism requires finite SpreadBps"), loop and core."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest


def _frame():
    dates = pd.bdate_range("2025-01-06", periods=12)
    rows = []
    for k, date in enumerate(dates):
        for symbol in ("A", "END"):
            if symbol == "END" and k > 3:
                continue  # END's data ends on its 4th bar, without a delisting record
            price = 100.0 + k
            rows.append((date, symbol, price, price + 1, price - 1, price, 1000.0, 20.0, 0.0, 0.0))
    frame = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V", "SpreadBps", "HaltState",
                                        "LuldState"]).set_index(["date", "symbol"]).sort_index()
    return frame


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_data_ended_close_reads_no_event_realism_cost(bar_core, monkeypatch):
    import photontest.engine.run as run_module

    real, paths = run_module.run_simulation, []

    def tracked(portfolio, **kwargs):
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", tracked)
    strategy = AdvancedStrategy(name="S", side="long", symbols=["END"], entry_setup="BarNum == 1",
                                entry_time="this_close", exit_rule="False", qty_type="shares", quantity=10)
    result = run_backtest([strategy], _frame(), initial_capital=100_000.0, options={
        "liquidate_on_end": False, "event_realism": True, "event_realism_spread_slippage_factor": 1.0,
        "fee_bps": 0.0, "slippage_bps": 0.0, "bar_core": bar_core})
    assert paths == (["core"] if bar_core == "auto" else [None])
    trade, = result["trades"]
    assert trade["exit_kind"] == "data_ended"
    # the entry on a real bar pays its 20 bp spread; the close at the carried 103 close reads none
    assert trade["entry_price"] == pytest.approx(100.0 * 1.002)
    assert trade["exit_price"] == pytest.approx(103.0)
