"""P3-b8a (row 42): the FillPrice basis under rt_fillprice_pre_fee on the base clock, one case per call site.

A probe only: no engine change. The fixture keeps the order price, the raw fill and the execution fill apart (a limit
entry the open gaps through: order = limit, raw = open; a Slippage formula moves the execution price off the raw fill;
no fee_bps, which both cores embed in the fill). Each call site: Rust (``core="rust_only"``) ==
Python loop, bar-exact, under rt_fillprice_pre_fee True and False:

- held exit: ExitStop / ExitLimit read FillPrice on a position held from an earlier bar ([PY] driver.py
  _formula_fill_price: the execution fill under both settings);
- entry-bar attached level: an intraday ExitStop set on the entry bar ([PY] attached_order_price);
- since-entry watermark seed: HighSinceEntry starts at state.fill_price, the raw fill under True and the execution
  fill under False ([PY] _reset_trailing_watermarks); the Rust core keeps the raw seed and refuses False (spec.py);
- pyramid add averaging: FillPrice after an add;
- trade P&L: entry/exit prices, raw prices and P&L of every trade (compare_results case mode);
- spilled remainder: its money-cap reservation at state.fill_price ([PY] _reserved_order_values); the core reserves
  a market remainder at its order's anchor, so spill with a market entry beside money caps stays refused (spec.py).

Finding: no site differs on the base clock. [PY] formulas read the execution fill under both settings
(_formula_fill_price prefers fill_price_exec under True; state.fill_price is the execution fill under False), as the
Rust core's Pos.fill_price; the sites where the setting changes Python's value (watermark seed, Orders seed, managed
clocks) are refused by spec.py.
The Orders seed refuses rt_fillprice_pre_fee=False (spec.py, tests/test_rust_orders_seed.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import photontest.engine.run as run_module
from photontest import AdvancedStrategy
from photontest.engine.rust.compare import compare_results

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

RT = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
          working_orders_mode="creation_time", qty_round_step=0)
CAPITAL = 1_000_000.0
# slippage in price units: entries and exits pay different amounts, so the execution fill differs from the raw fill
SLIPPAGE = "if(IsExit, 0.002, 0.004) * FillPrice"
PRE_FEE = pytest.mark.parametrize("pre_fee", [True, False])


def _rows(result):
    return result if isinstance(result, list) else [result]


def _frame(n=70, symbols=("A", "B", "C"), seed=7, vol=0.02):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    frames = []
    for symbol in symbols:
        c = 100 * np.exp(np.cumsum(rng.normal(0, vol, n)))
        o = c * np.exp(rng.normal(0, vol / 2, n))
        h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, vol / 2, n)))
        l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, vol / 2, n)))
        frames.append(pd.DataFrame(dict(O=o, H=h, L=l, C=c, V=1e6),
                                   index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])))
    return pd.concat(frames).sort_index()


def _strategy(setup="BarNum % 5 == 1", exit_rule="BarsHeld >= 9", **kw):
    kw.setdefault("qty_type", "shares")
    kw.setdefault("quantity", 100.0)
    kw.setdefault("slippage", SLIPPAGE)
    return AdvancedStrategy(name="x", side="long", entry_setup=setup, exit_rule=exit_rule, **kw)


def _parity(build, frame, pre_fee, options=RT):
    """Rust == Python loop, bar-exact; returns the loop's trades."""
    options = {**options, "rt_fillprice_pre_fee": pre_fee}
    loop = run_module.run_backtest(build(), frame, CAPITAL, {**options, "core": "python", "bar_core": "off"})
    rust = run_module.run_backtest(build(), frame, CAPITAL, {**options, "core": "rust_only"})
    assert all(row["core_path"] == "rust" for row in _rows(rust)), _rows(rust)[-1].get("core_fallback")
    report = compare_results(loop, rust, kind="case", exact=True)
    assert report.passed, f"rust != Python loop (rt_fillprice_pre_fee={pre_fee}):\n{report.text()}"
    assert [row.get("build_warning_details", []) for row in _rows(rust)] == [
        row.get("build_warning_details", []) for row in _rows(loop)]
    trades = _rows(loop)[-1]["trades"]
    assert trades, "the fixture made no trades"
    # the fixture keeps the prices apart: execution fill != raw fill on every entry
    assert all(t["entry_price"] != t["raw_entry_price"] for t in trades)
    return trades


@PRE_FEE
def test_held_exit_levels(pre_fee):
    # a gapped limit entry: order price (the limit) != raw fill (the open) != execution fill
    trades = _parity(lambda: [_strategy(entry_limit="C * 1.01", exit_stop="FillPrice * 0.975",
                                        exit_limit="FillPrice * 1.025")], _frame(seed=11), pre_fee)
    assert {"stop", "limit"} & {t["exit_kind"] for t in trades}


@PRE_FEE
def test_entry_bar_attached_stop(pre_fee):
    trades = _parity(lambda: [_strategy(entry_limit="C * 1.01", exit_stop="FillPrice * 0.99",
                                        exit_stop_time="intraday")], _frame(seed=5), pre_fee)
    assert any(t["exit_kind"] == "stop" and t["exit_date"] == t["entry_date"] for t in trades)


def test_watermark_seed_pre_fee():
    trades = _parity(lambda: [_strategy(exit_stop="HighSinceEntry * 0.97")], _frame(), True)
    assert "stop" in {t["exit_kind"] for t in trades}


def test_watermark_seed_execution_basis_is_refused():
    # [PY] the watermarks start at the execution fill; the core keeps the raw fill: refused (spec.py), not silent
    from photontest.engine.rust.dispatch import RustFallbackRefused
    with pytest.raises(RustFallbackRefused, match="rt_fillprice_pre_fee"):
        run_module.run_backtest([_strategy(exit_stop="HighSinceEntry * 0.97")], _frame(), CAPITAL,
                                {**RT, "rt_fillprice_pre_fee": False, "core": "rust_only"})


@PRE_FEE
def test_pyramid_add_averaging(pre_fee):
    trades = _parity(lambda: [_strategy(setup="BarNum % 3 == 1", exit_rule="BarsHeld >= 12",
                                        exit_stop="FillPrice * 0.96", allow_pyramid=True, max_pyramid=2)],
                     _frame(seed=13), pre_fee)
    assert any(t["shares"] > 100.0 for t in trades)


@PRE_FEE
def test_trade_prices_and_pnl(pre_fee):
    trades = _parity(lambda: [_strategy()], _frame(seed=17), pre_fee)
    assert all(t["exit_price"] != t["raw_exit_price"] for t in trades)


def test_spill_remainder_reservation_is_refused():
    # [PY] _reserved_order_values: a spilled market remainder reserves money-cap room at state.fill_price (the raw
    # fill under True, the execution fill under False). The core reserves it at the order's anchor (neither basis), so
    # spill with a market entry beside money caps is refused by name; lifting it needs the same basis under both.
    from photontest.engine.rust.dispatch import RustFallbackRefused
    frame = _frame(n=30, symbols=("A", "B"), seed=19)
    frame.loc[(slice(None), "A"), "V"] = 500.0  # 10 % participation: 50 shares a bar, the rest spills
    options = {**RT, "max_volume_participation": 0.1, "volume_overflow": "spill", "max_invested": 15_000.0,
               "rt_fillprice_pre_fee": False, "core": "rust_only"}
    with pytest.raises(RustFallbackRefused, match="capped-size reservations"):
        run_module.run_backtest([_strategy(symbols=["A"], setup="BarNum == 2", exit_rule="BarsHeld >= 12")],
                                frame, CAPITAL, options)
