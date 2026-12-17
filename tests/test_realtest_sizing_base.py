"""RealTest sizing base for ThisClose, NextOpen and NextClose entries (plan step 5, item 1).

RealTest 2.0.99.22 evaluates S.Alloc at the start of each date, so an entry sizes from the
account at the close of the bar before its fill bar: the decision bar's close for NextOpen and
NextClose, the previous close for ThisClose (jobs 23b0e684, 8abbbb05, afa29b90 in
S5-1_sizing_base of docs/plans/core_step_sessions/realtest_settlement_20261001/cases.tar.gz). Photon's
``Equity`` and Percent base follow that allocation.
"""
from __future__ import annotations

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

DATES = ["2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09", "2025-01-10", "2025-01-13"]
OPTIONS = {"working_orders_mode": "creation_time", "allocator_mode": "realtest",
           "selector_mode": "realtest", "rt_selection_mode": "turns", "rt_source_lifecycle": True,
           "liquidate_on_end": True, "qty_round_step": 1.0, "allow_opposite_same_sym": True}
TIMES = {"TC": "this_close", "NO": "next_open", "NC": "next_close"}


def _frame(paths: dict[str, dict[str, tuple[float, float, float, float]]], symbols) -> pd.DataFrame:
    rows = []
    for day in DATES:
        for symbol in symbols:
            o, h, l, c = paths.get(symbol, {}).get(day, (100.0, 100.0, 100.0, 100.0))
            rows.append({"date": pd.Timestamp(day), "symbol": symbol, "O": o, "H": h, "L": l,
                         "C": c, "V": 1_000_000.0})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1d")
    return frame


def _run(strategies, frame, bar_core, monkeypatch, *, capital=1_000_000.0, options=None):
    import photontest.engine.run as run_module

    real = run_module.run_simulation
    paths = []

    def forced(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", forced)
    result = run_backtest(strategies, frame, options={**OPTIONS, **(options or {})},
                          initial_capital=capital)
    assert paths == (["core"] if bar_core == "auto" else [None])
    items = result if isinstance(result, list) else [result]
    return {(item["strategy_name"], trade["symbol"]): trade["shares"]
            for item in items for trade in item["trades"]}


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_entries_size_from_the_close_before_the_fill_bar(bar_core, monkeypatch) -> None:
    """Shared account (job 23b0e684): HOLD gains 100,000 on the 1/8 close and 100,000 more
    at the 1/9 open; STP stops out at 80 inside 1/8 (-20,000). The account is 1,000,000 at
    the end of 1/7, 1,080,000 at the end of 1/8 and 1,180,000 at the 1/9 open. Decided on
    1/8: ThisClose sizes from 1,000,000 (100 shares), NextOpen, NextClose and a NextOpen
    limit from 1,080,000 (108). Photon gave 118 for NextOpen and NextClose."""
    paths = {"HOLD": {"2025-01-08": (100.0, 200.0, 100.0, 200.0),
                      "2025-01-09": (300.0, 400.0, 300.0, 400.0),
                      "2025-01-10": (400.0,) * 4, "2025-01-13": (400.0,) * 4},
             "STP": {"2025-01-08": (100.0, 100.0, 50.0, 100.0)}}
    probes = [f"{t}{k}" for t in TIMES for k in "PE"] + ["NOL"]
    frame = _frame(paths, ["HOLD", "STP", *probes])
    common = dict(side="long", exit_rule="0", max_positions=1)
    strategies = [
        AdvancedStrategy(name="seed", symbols=["HOLD"], entry_setup="BarDate == 20250106",
                         entry_time="next_open", qty_type="shares", quantity=1000, **common),
        AdvancedStrategy(name="seed_stop", symbols=["STP"], entry_setup="BarDate == 20250106",
                         entry_time="next_open", qty_type="shares", quantity=1000,
                         exit_stop="fill_price - 20", **common),
    ]
    for t, entry_time in TIMES.items():
        strategies.append(AdvancedStrategy(
            name=f"{t}P", symbols=[f"{t}P"], entry_setup="BarDate == 20250108",
            entry_time=entry_time, qty_type="percent", quantity=0.01, **common))
        strategies.append(AdvancedStrategy(
            name=f"{t}E", symbols=[f"{t}E"], entry_setup="BarDate == 20250108",
            entry_time=entry_time, qty_type="shares", quantity_expr="Equity / 10000", **common))
    strategies.append(AdvancedStrategy(
        name="NOL", symbols=["NOL"], entry_setup="BarDate == 20250108", entry_time="next_open",
        entry_limit="C", qty_type="percent", quantity=0.01, **common))
    shares = _run(strategies, frame, bar_core, monkeypatch)
    assert {name: shares[(name, name)] for name in probes} == {
        "TCP": 100.0, "TCE": 100.0, "NOP": 108.0, "NOE": 108.0, "NCP": 108.0, "NCE": 108.0,
        "NOL": 108.0,
    }


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_this_close_sizes_from_the_previous_close_not_the_open(bar_core, monkeypatch) -> None:
    """Job afa29b90: HOLD gaps from 100 to 150 at the 1/8 open (1,000,000 -> 1,050,000).
    ThisClose decided 1/8 and NextOpen decided 1/7 (filling at the 1/8 open) both size from
    the 1/7 close: 100 shares. Photon gave 105."""
    paths = {"HOLD": {"2025-01-08": (150.0, 200.0, 150.0, 200.0),
                      "2025-01-09": (300.0, 400.0, 300.0, 400.0),
                      "2025-01-10": (400.0,) * 4, "2025-01-13": (400.0,) * 4}}
    frame = _frame(paths, ["HOLD", "TCP", "NO7P"])
    common = dict(side="long", exit_rule="0", max_positions=1, qty_type="percent", quantity=0.01)
    strategies = [
        AdvancedStrategy(name="seed", symbols=["HOLD"], entry_setup="BarDate == 20250106",
                         entry_time="next_open", side="long", exit_rule="0", max_positions=1,
                         qty_type="shares", quantity=1000),
        AdvancedStrategy(name="TCP", symbols=["TCP"], entry_setup="BarDate == 20250108",
                         entry_time="this_close", **common),
        AdvancedStrategy(name="NO7P", symbols=["NO7P"], entry_setup="BarDate == 20250107",
                         entry_time="next_open", **common),
    ]
    shares = _run(strategies, frame, bar_core, monkeypatch)
    assert (shares[("TCP", "TCP")], shares[("NO7P", "NO7P")]) == (100.0, 100.0)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_start_percent_sleeves_size_from_their_own_close_before_the_fill_bar(bar_core, monkeypatch) -> None:
    """StartPercent sleeves (job 8abbbb05): each 8% sleeve (80,000) buys 400 HOLD, worth
    120,000 at the 1/8 close and 160,000 at the 1/9 open; PRB costs 50. Decided on 1/8,
    10% of the sleeve or ``Equity / 500`` (RealTest S.Alloc / 500): ThisClose 160 (80,000),
    NextOpen and NextClose 240 (120,000). Photon gave 320 for NextOpen and NextClose."""
    paths = {"HOLD": {"2025-01-08": (100.0, 200.0, 100.0, 200.0),
                      "2025-01-09": (300.0, 400.0, 300.0, 400.0),
                      "2025-01-10": (400.0,) * 4, "2025-01-13": (400.0,) * 4},
             "PRB": {day: (50.0,) * 4 for day in DATES}}
    frame = _frame(paths, ["HOLD", "PRB"])
    setup = "(BarDate == 20250106 and C > 75) or (BarDate == 20250108 and C < 75)"
    strategies = []
    for t, entry_time in TIMES.items():
        for k, expr in (("P", None), ("A", "if(C > 75, 400, Equity / 500)")):
            sizing = ({"qty_type": "percent", "quantity_expr": "if(C > 75, 0.5, 0.1)"} if expr is None
                      else {"qty_type": "shares", "quantity_expr": expr})
            strategies.append(AdvancedStrategy(
                name=f"{t}{k}", symbols=["HOLD", "PRB"], entry_setup=setup, entry_time=entry_time,
                side="long", exit_rule="0", max_positions=2, allocation=0.08, **sizing))
    shares = _run(strategies, frame, bar_core, monkeypatch,
                  options={"shared_cash": False, "use_combined_equity": False})
    assert {name: shares[(name, "PRB")] for name in ("TCP", "TCA", "NOP", "NOA", "NCP", "NCA")} == {
        "TCP": 160.0, "TCA": 160.0, "NOP": 240.0, "NOA": 240.0, "NCP": 240.0, "NCA": 240.0,
    }
    assert {shares[(f"{t}{k}", "HOLD")] for t in TIMES for k in "PA"} == {400.0}
