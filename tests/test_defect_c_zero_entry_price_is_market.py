"""Defect C: an entry stop or limit of exactly 0 is a market order natively; Photon drops it.

Native RealTest 2.0.99.22 (EntryLimit/EntryStop doc: 0 means "always enter"). AAA ranks first with
the tested price, BBB second with a finite order touched on Jan 5; MaxPositions 1; bar O100 H101 L99 C100.
- 0 is a market order, both legs and both sides: c_limit0_long, c_limit0_short,
  c_stop0_long, c_stop0_short: AAA fills at the Jan 5 open (100); BBB "max positions".
- 0 in a stop+limit drops that leg: c_stoplimit_limit0_long fills as a stop at
  100.5; c_stoplimit_stop0_long fills as a limit at 99.5.
- A 0 limit alone is a market order sized at the decision close: c_limit0_pct_long
  Percent 30, close 100, open 110 -> 300 shares at 110.
- A negative price is a literal order price: c_limitneg_long and
  c_stopneg_short never fill and hold the slot (AAA "limit/stop not hit",
  BBB "max positions"); c_limitneg_short and c_stopneg_long fill
  at the open. With a price-based QtyType it sizes to zero: c_limitneg_pct_short
  "Skip Short ... zero quantity".

Photon sized the candidate at its order price (the 0 or negative limit/stop), calc_shares
returned 0 for a non-positive price even for QtyType Shares, and the allocator dropped the
zero-share candidate without a slot, so BBB filled; a 0 leg of a stop+limit order was a
literal price. Fixed in 0.10.0 (driver _entry_order_price / _entry_zero_market, kernel
_entry_rows, calc_shares): a 0 leg is absent, no leg left is a market order sized at the
decision close, and a share count ignores the price.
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
HEAD = """Import:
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
{settings}
"""


def _run(tmp_path: Path, strategy: str, bar_core: str, *, settings: str = "",
         bars: dict | None = None) -> pd.DataFrame:
    """Import a native case script (two symbols, default bar O100 H101 L99 C100,
    Extra = 100 * symbol number + day of month) and run it on the import-guide path."""
    rows = ["Date,Symbol,Open,High,Low,Close,Volume,Extra"]
    for day in DAYS:
        for sym, code in (("AAA", 100), ("BBB", 200)):
            bar = {"O": 100.0, "H": 101.0, "L": 99.0, "C": 100.0, **(bars or {}).get((day, sym), {})}
            rows.append(f"{day},{sym},{bar['O']},{bar['H']},{bar['L']},{bar['C']},100000,{code + int(day[-2:])}")
    csv = tmp_path / "prices.csv"
    csv.write_text("\n".join(rows) + "\n")
    script = tmp_path / "case.rts"
    script.write_text(HEAD.format(csv=csv, settings=settings) + "\n" + strategy)
    config, notes = load_with_notes(script)
    assert not [n for n in notes if n.level == "error"], [n.message for n in notes if n.level == "error"]
    result = pt.run_backtest_advanced_fast(
        build_advanced_strategies_from_config(config), load_ohlcv_csv(config.data_source),
        initial_capital=config.initial_capital,
        options={**config.engine_options, "bar_core": bar_core, "liquidate_on_end": True},
    )
    trades = pt.trades_frame(result)
    if trades.empty:
        return pd.DataFrame(columns=["symbol", "entry_day", "shares", "entry_price"])
    return trades.assign(entry_day=trades["entry_date"].dt.strftime("%Y-%m-%d"))


def _fills(trades: pd.DataFrame) -> list[tuple]:
    return [(r.symbol, r.entry_day, float(r.shares), round(float(r.entry_price), 4))
            for r in trades.itertuples()]


def _ranked(side: str, prices: str) -> str:
    return f"""Strategy: S
    Side: {side}
    EntrySetup: Extra = 104 or Extra = 204
{prices}
    SetupScore: IF(Extra < 200, 2, 1)
    MaxPositions: 1
    ExitRule: BarsHeld >= 3
    ExitTime: NextOpen
    Quantity: 10
    QtyType: Shares
    Commission: 0
    Slippage: 0
"""


AAA_OPEN = [("AAA", "2024-01-05", 10.0, 100.0)]
CASES = {
    # case: (side, price lines, native fills)
    "c_limit0_long": ("Long", "    EntryLimit: IF(Extra < 200, 0, 99.5)", AAA_OPEN),
    "c_limit0_short": ("Short", "    EntryLimit: IF(Extra < 200, 0, 100.5)", AAA_OPEN),
    "c_stop0_long": ("Long", "    EntryStop: IF(Extra < 200, 0, 100.5)", AAA_OPEN),
    "c_stop0_short": ("Short", "    EntryStop: IF(Extra < 200, 0, 99.5)", AAA_OPEN),
    "c_limitneg_long": ("Long", "    EntryLimit: IF(Extra < 200, -1, 99.5)", []),
    "c_limitneg_short": ("Short", "    EntryLimit: IF(Extra < 200, -1, 100.5)", AAA_OPEN),
    "c_stopneg_long": ("Long", "    EntryStop: IF(Extra < 200, -1, 100.5)", AAA_OPEN),
    "c_stopneg_short": ("Short", "    EntryStop: IF(Extra < 200, -1, 99.5)", []),
}


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_zero_is_market_and_negative_is_a_literal_price(tmp_path, bar_core, case):
    side, prices, native = CASES[case]
    assert _fills(_run(tmp_path, _ranked(side, prices), bar_core)) == native


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("legs,native", [
    ("    EntryStop: 100.5\n    EntryLimit: 0", [("AAA", "2024-01-05", 10.0, 100.5)]),  # c_stoplimit_limit0_long
    ("    EntryStop: 0\n    EntryLimit: 99.5", [("AAA", "2024-01-05", 10.0, 99.5)]),   # c_stoplimit_stop0_long
], ids=["limit0", "stop0"])
def test_zero_leg_of_a_stop_limit_order_is_absent(tmp_path, bar_core, legs, native):
    strategy = _ranked("Long", legs).replace("Extra = 104 or Extra = 204", "Extra = 104")
    assert _fills(_run(tmp_path, strategy, bar_core)) == native


def _alone(side: str, prices: str) -> str:
    return _ranked(side, prices).replace("Extra = 104 or Extra = 204", "Extra = 104").replace(
        "Quantity: 10\n    QtyType: Shares", "Quantity: 30\n    QtyType: Percent")


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_zero_limit_market_order_sizes_from_the_decision_close(tmp_path, bar_core):
    gap = {("2024-01-05", "AAA"): {"O": 110.0, "H": 111.0, "L": 109.0, "C": 110.0}}
    trades = _run(tmp_path, _alone("Long", "    EntryLimit: 0"), bar_core, bars=gap)
    assert _fills(trades) == [("AAA", "2024-01-05", 300.0, 110.0)]  # c_limit0_pct_long


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_negative_price_with_percent_quantity_is_a_zero_quantity_skip_control(tmp_path, bar_core):
    trades = _run(tmp_path, _alone("Short", "    EntryLimit: -1"), bar_core)
    assert _fills(trades) == []  # c_limitneg_pct_short: Skip Short, zero quantity
