"""The global price_round_step (a Photon option, directional) and RealTest PriceRound on order
levels: the step first, PriceRound last at every site (ledger PRS-1), so an order price lies on
the strategy's PriceRound grid as RealTest's trade prices do (RealTest rounds every trade price
with PriceRound, the symbol's TickSize by default). Before PRS-1 entry levels took PriceRound
first and the step last, exit levels and sparse direct sizing the reverse.

Long EntryLimit 10.3 with PriceRound 0.25 and price_round_step_ge1 0.2: the step floors it to
10.2, PriceRound takes it to 10.25 (the old order gave PriceRound 10.25, then the step 10.2).
"""
from __future__ import annotations

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

DAYS = pd.bdate_range("2025-01-06", periods=8)
# (open, high, low, close) per day; the limit is placed from day 2 (decided on day 1)
BARS = [(11.0, 11.0, 11.0, 11.0)] * 2 + [(11.0, 11.0, 10.22, 10.8)] * 2 + [(11.0, 11.0, 11.0, 11.0)] * 4


def _frame() -> pd.DataFrame:
    rows = [{"date": day, "symbol": "AAA", "O": o, "H": h, "L": lo, "C": c, "V": 1_000_000.0}
            for day, (o, h, lo, c) in zip(DAYS, BARS)]
    return pd.DataFrame(rows).set_index(["date", "symbol"])


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("scheduled", [False, True])
def test_entry_limit_takes_the_global_step_then_price_round(scheduled, bar_core, monkeypatch) -> None:
    import photontest.engine.run as run_module

    real = run_module.run_simulation
    paths = []

    def forced(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", forced)
    strategy = AdvancedStrategy(
        name="L", symbols=["AAA"], side="long", entry_setup="BarDate == 20250107" if scheduled else "True",
        entry_limit="10.3", exit_rule="False", qty_type="shares", quantity=10, max_positions=1,
        price_round=0.25, **({"decision_timeframe": "1d"} if scheduled else {}),
    )
    result = run_backtest(
        [strategy, AdvancedStrategy(name="idle", symbols=["AAA"], side="long", entry_setup="False",
                                    exit_rule="False", qty_type="shares", quantity=1)],
        _frame(),
        options={"price_round_step_ge1": 0.2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )
    assert paths == (["core"] if bar_core == "auto" else [None])
    trades = [tr for item in result if item["strategy_name"] == "L" for tr in item["trades"]]
    assert [tr["entry_price"] for tr in trades] == [10.25]
