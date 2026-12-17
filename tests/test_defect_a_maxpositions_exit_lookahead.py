"""Defect A: a NextOpen exit releases its MaxPositions slot one bar early (look-ahead).

Native RealTest 2.0.99.22 cases:
- a_exit_lookahead: AAA held from Jan 4; its ExitRule (C < 99.5) is true
  only at the Jan 9 close, so it exits Jan 10 open. BBB's setup at the Jan 8 close orders
  for Jan 9 open: native "Skip Long ... max positions" on Jan 9.
- a_exit_sameday_ctrl: BBB setup at the Jan 9 close enters Jan 10 open,
  in the slot AAA's NextOpen exit frees that morning.
- a_noexit_ctrl: no AAA exit; BBB skipped on Jan 9.

Photon (rt_selection_mode="turns", the importer's default) released AAA's slot at the
Jan 9 open from the exit rule's Jan 9 row, which is only known at the Jan 9 close
(driver.py _rt_next_open_exit_release_mask, core/kernel.py _release_mask); fixed in 0.10.0.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import photontest as pt
from photontest.app_services.adapters.photontest_adapter import build_advanced_strategies_from_config
from photontest.loader import load_with_notes
from photontest.realtest_execution import load_ohlcv_csv

DAYS = ["2024-01-%02d" % d for d in (2, 3, 4, 5, 8, 9, 10, 11, 12, 15, 16, 17, 18, 19)]
SCRIPT = """Import:
    DataSource: CSV
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume,Extra
    CSVFile: {csv}
    BarSize: Daily
    StartDate: Earliest
    EndDate: Latest

Settings:
    BarSize: Daily
    StartDate: 2024-01-02
    EndDate: 2024-01-19
    AccountSize: 100000

Strategy: S
    Side: Long
    EntrySetup: Extra = 103 or Extra = {bbb_setup}
    ExitRule: C < 99.5
    MaxPositions: 1
    ExitTime: NextOpen
    Quantity: 10
    QtyType: Shares
    Commission: 0
    Slippage: 0
"""


def _run(tmp_path: Path, bar_core: str, *, bbb_setup: int, aaa_jan9_close: float) -> pd.DataFrame:
    tmp_path.mkdir(parents=True, exist_ok=True)
    rows = ["Date,Symbol,Open,High,Low,Close,Volume,Extra"]
    for day in DAYS:
        for sym, code in (("AAA", 100), ("BBB", 200)):
            close = aaa_jan9_close if (sym, day) == ("AAA", "2024-01-09") else 100.0
            rows.append(f"{day},{sym},100.0,101.0,99.0,{close},100000,{code + int(day[-2:])}")
    csv = tmp_path / "prices.csv"
    csv.write_text("\n".join(rows) + "\n")
    script = tmp_path / "a.rts"
    script.write_text(SCRIPT.format(csv=csv, bbb_setup=bbb_setup))
    config, notes = load_with_notes(script)
    assert not [n for n in notes if n.level == "error"]
    result = pt.run_backtest_advanced_fast(
        build_advanced_strategies_from_config(config), load_ohlcv_csv(config.data_source),
        initial_capital=config.initial_capital,
        options={**config.engine_options, "bar_core": bar_core, "liquidate_on_end": True},
    )
    trades = pt.trades_frame(result)
    if trades.empty:
        return pd.DataFrame(columns=["symbol", "entry_day", "shares", "entry_price"])
    return trades.assign(entry_day=trades["entry_date"].dt.strftime("%Y-%m-%d"))


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_exit_on_the_same_bar_frees_the_slot_control(tmp_path, bar_core):
    trades = _run(tmp_path, bar_core, bbb_setup=209, aaa_jan9_close=99.0)
    assert list(zip(trades["symbol"], trades["entry_day"])) == [("AAA", "2024-01-04"), ("BBB", "2024-01-10")]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_next_bar_exit_signal_does_not_free_the_slot(tmp_path, bar_core):
    trades = _run(tmp_path, bar_core, bbb_setup=208, aaa_jan9_close=99.0)
    # native a_exit_lookahead: BBB is skipped (max positions) on Jan 9
    assert list(zip(trades["symbol"], trades["entry_day"])) == [("AAA", "2024-01-04")]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_jan9_open_decision_ignores_the_jan9_close(tmp_path, bar_core):
    # the two runs differ only in AAA's Jan 9 close, after BBB's Jan 9 open decision
    with_exit = _run(tmp_path / "exit", bar_core, bbb_setup=208, aaa_jan9_close=99.0)
    without = _run(tmp_path / "hold", bar_core, bbb_setup=208, aaa_jan9_close=100.0)
    jan9 = lambda t: sorted(t.loc[t["entry_day"] == "2024-01-09", "symbol"])
    assert jan9(with_exit) == jan9(without) == []
