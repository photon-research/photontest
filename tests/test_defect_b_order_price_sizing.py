"""Defect B: Percent and Value entries are sized from the fill price, not the order price.

Native RealTest 2.0.99.22 sizes at setup selection from the OrderPrice (QtyType doc:
"Quantity is calculated ... based on the OrderPrice"; QtyPrice: FillPrice opts into the
fill price). AAA setup at the Jan 3 close (100),
NextOpen market fill on Jan 4:
- b_pct30_gapup: Percent 30, open 110 -> 300 shares (fill-price size 272).
- b_value_gapup: Value 30000, open 110 -> 300 shares.
- b_pct30_gapdown: Percent 30, open 90 -> 300 shares (fill-price size 333).
- b_pct30_gapup_fillprice: QtyPrice FillPrice -> 272 (Photon refuses the key).

Photon (fill_time, the importer's default before 0.10.0) sized from the order price and then
took the minimum with the fill-price size (driver.py _compute_entry_shares, core/kernel.py
_size_entry). It was not entry_quantity_expr_timing: the quantity row is the setup bar; only
the price divisor was the fill price. Fixed in 0.10.0: the order price sizes the entry.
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


def _strategy(qty: str, qty_type: str) -> str:
    return f"""Strategy: S
    Side: Long
    EntrySetup: Extra = 103
    ExitRule: BarsHeld >= 3
    ExitTime: NextOpen
    Quantity: {qty}
    QtyType: {qty_type}
    Commission: 0
    Slippage: 0
"""


GAP_UP = {("2024-01-04", "AAA"): {"O": 110.0, "H": 111.0, "L": 109.0, "C": 110.0}}
GAP_DOWN = {("2024-01-04", "AAA"): {"O": 90.0, "H": 91.0, "L": 89.0, "C": 90.0}}


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_gap_down_sizes_from_the_order_price_control(tmp_path, bar_core):
    trades = _run(tmp_path, _strategy("30", "Percent"), bar_core, bars=GAP_DOWN)
    assert _fills(trades) == [("AAA", "2024-01-04", 300.0, 90.0)]  # b_pct30_gapdown


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("qty,qty_type", [("30", "Percent"), ("30000", "Value")])
def test_gap_up_sizes_from_the_order_price(tmp_path, bar_core, qty, qty_type):
    trades = _run(tmp_path, _strategy(qty, qty_type), bar_core, bars=GAP_UP)
    assert _fills(trades) == [("AAA", "2024-01-04", 300.0, 110.0)]  # b_pct30_gapup, b_value_gapup


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("selector_mode", ["sequential", "turns", "global"])
def test_python_selectors_size_from_the_order_price(bar_core, selector_mode):
    """A NextOpen market order's price is the decision close; the Python selectors' fills
    sized there and then clipped to the fill price. The fill price no longer shrinks the size:
    30% of 100,000 at the 100 close is 300 shares, also when the next open gaps to 110."""
    import numpy as np

    from photontest import AdvancedStrategy
    from photontest.engine.compiler import compile_portfolio
    from photontest.engine.driver import run_simulation

    o = np.asarray([[100.0], [110.0], [110.0], [110.0]])
    c = np.asarray([[100.0], [110.0], [110.0], [110.0]])
    mats = {"O": o, "H": o + 1.0, "L": o - 1.0, "C": c, "V": np.full((4, 1), 1e6),
            "is_in_universe": np.ones((4, 1), dtype=bool), "sig": np.asarray([[True], [False], [False], [False]])}
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="sig", entry_time="next_open",
                                exit_rule="False", max_positions=1, qty_type="percent", quantity=0.3)
    options = {"use_prev_bar_for_entries": True, "liquidate_on_end": False, "qty_round_step": 1.0,
               "fee_bps": 0.0, "slippage_bps": 0.0, "bar_core": bar_core}
    portfolio = compile_portfolio([strategy], mats, options=options, initial_capital=100_000.0)
    state = run_simulation(portfolio, selector_mode=selector_mode, options=options)
    assert float(state.shares[0, 0]) == 300.0
    assert float(state.fill_price[0, 0]) == 110.0
