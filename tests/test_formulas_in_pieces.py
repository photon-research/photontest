"""Formulas the Rust core computes from others (``photontest/engine/rust/pieces.py``): the values of the Python engine, on the same
bars; on days without a bar the symbol's own bars; and never anything from a later bar."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("photon_rust_core")

from photontest import AdvancedStrategy, run_backtest  # noqa: E402
from photontest.engine.rust.dispatch import RustFallbackRefused  # noqa: E402
from photontest.engine.rust.evalcheck import expression_values  # noqa: E402

FORMULAS = ["BBWidth(20, 2)", "BBPct(20, 2)", "BBTrend(20, 50, 2)", "Variance(C, 20)", "SumSQ(C, 20)", "Stoc(14, 3)", "TR", "TrueRange",
            "TrueRange()", "WMA(10)", "WMA(C, 10)", "WMA(C, 1)", "HMA(9)", "HMA(C, 16)", "DEMA(C, 10)", "TEMA(C, 10)", "WillR(14)",
            "VWMA(10)", "CMF(20)", "CMO(14)", "PPO(12, 26)", "UO(7, 14, 28)", "MFI(14)", "KCMid(20, 2)", "BBTopF(C - O, 20, 2)", "BBBotF(C - O, 20, 2)",
            "BBPctF(C - O, 20, 2)", "BBWidthF(H, 20, 2)", "MinN(2, C, O, H)", "MaxN(2, C, O, H)", "Beta(C, O, 20)", "StdErr(C, O, 20)"]
WINDOWS = pytest.mark.parametrize("early", [True, False], ids=["from the first bar", "full windows"])


def _panel(rows=130, holes=False):
    """Prices in cents: ordinary symbols, one far above and one below a dollar, one that lists late, one with 7 bars, one that never
    moves, one without volume for a while, one that moves every tenth day."""
    days, rng, out = pd.bdate_range("2024-01-02", periods=rows), np.random.default_rng(3), []

    def add(symbol, price=50.0, start=0, flat=False, cut=()):
        n = rows - start
        close = np.full(n, price) if flat else np.round(price * np.exp(np.cumsum(rng.normal(0, 0.02, n))), 2)
        open_ = close if flat else np.round(close * (1 + rng.normal(0, 0.006, n)), 2)
        high = np.round(np.maximum(open_, close) * (1 if flat else 1 + rng.uniform(0, 0.01, n)), 2)
        low = np.round(np.minimum(open_, close) * (1 if flat else 1 - rng.uniform(0, 0.01, n)), 2)
        volume = rng.integers(1, 99, n) * 1000.0
        if symbol == "NOVOLUME":
            volume[20:60] = 0
        out.append(pd.DataFrame({"date": days[start:], "symbol": symbol, "O": open_, "H": high, "L": low, "C": close, "V": volume})
                   .drop(index=list(cut)))

    add("AAA"), add("BBB", 9.0), add("CENTS", 0.4), add("HIGH", 4000.0), add("LATE", start=57), add("SHORT", start=rows - 7)
    add("FLAT", flat=True), add("NOVOLUME")
    steps = pd.DataFrame({"date": days, "symbol": "STEPS", "O": 20.0, "C": 20 + 0.5 * (np.arange(rows) // 10), "V": 1000.0})
    out.append(steps.assign(H=steps[["O", "C"]].max(axis=1), L=steps[["O", "C"]].min(axis=1)))
    if holes:
        add("HOLES", cut=(30, 31, 32, 70, 90, 111))
    return pd.concat(out).set_index(["date", "symbol"]).sort_index()


def _same(found, expected, relative=1e-6):
    assert np.array_equal(np.isnan(found), np.isnan(expected)), "values stand on other bars"
    there = ~np.isnan(expected)
    assert np.allclose(found[there], expected[there], rtol=relative, atol=relative)


@WINDOWS
def test_the_values_of_the_python_engine_on_the_same_bars(early):
    symbols, values = expression_values(FORMULAS, _panel(), options={"use_available_bars": early})
    for text, (python, rust) in values.items():
        for row, symbol in enumerate(symbols):
            if text == "MFI(14)" and symbol in {"LATE", "SHORT"}:
                continue  # see the next test
            _same(rust[row], python[row], 1e-5 if text.startswith("BBPct") else 1e-6)  # Python's own BBPct has single precision


def test_mfi_waits_for_a_symbols_own_bars():
    # The Python engine counts the empty rows before a symbol lists: a value on its second bar, from one flow alone.
    symbols, values = expression_values(["MFI(14)"], _panel())
    python, rust = values["MFI(14)"]
    late, short = symbols.index("LATE"), symbols.index("SHORT")
    assert np.flatnonzero(~np.isnan(python[late]))[0] == 57 + 1 and np.flatnonzero(~np.isnan(rust[late]))[0] == 57 + 13
    assert np.isnan(rust[short]).all()
    _same(rust[late][57 + 13:], python[late][57 + 13:])


@WINDOWS
def test_on_days_without_a_bar_a_symbol_counts_its_own_bars(early):
    # In a panel whose other symbols trade on those days, a symbol has the values that it has alone.
    panel, options = _panel(holes=True), {"use_available_bars": early}
    alone = panel[panel.index.get_level_values("symbol") == "HOLES"].copy()
    alone.index = alone.index.remove_unused_levels()
    own = panel.index.levels[0].isin(alone.index.levels[0])
    symbols, together = expression_values(FORMULAS, panel, options=options)
    _, single = expression_values(FORMULAS, alone, options=options)
    for text in FORMULAS:
        _same(together[text][1][symbols.index("HOLES")][own], single[text][1][0])


def test_a_later_bar_changes_no_value():
    panel = _panel(holes=True)
    days = panel.index.levels[0]
    listed, whole = expression_values(FORMULAS, panel)
    for last in (40, 75, 100):
        cut = panel[panel.index.get_level_values("date") <= days[last]].copy()
        cut.index = cut.index.remove_unused_levels()
        symbols, values = expression_values(FORMULAS, cut)
        rows = [listed.index(symbol) for symbol in symbols]
        for text, (_, found) in values.items():
            _same(found, whole[text][1][rows][:, :last + 1], 1e-9)


def _trades(frame, setup, leave="bars_held >= 3", **more):
    options = {"liquidate_on_end": True, "time_index_guard": "off", **more.pop("options", {})}
    strategy = AdvancedStrategy(name="S", side="long", entry_setup=setup, exit_rule=leave, entry_time="next_open", exit_time="next_open",
                                qty_type="shares", quantity=1, max_positions=20, **more)
    found = [run_backtest(strategy, frame, 1e6, {**options, **core})["trades"]
             for core in ({"core": "rust_only"}, {"core": "python", "bar_core": "off"})]
    return [[(trade["symbol"], trade["entry_date"], trade["exit_date"]) for trade in trades] for trades in found]


@pytest.mark.parametrize("setup, leave", [
    ("C > BBMid(20)", "C < BBMid(20)"), ("Stoc(14, 3) > 50", "Stoc(14, 3) < 50"), ("TrueRange > TrueRange[1]", "bars_held >= 3"),
    ("WMA(C, 10) > C", "WMA(C, 10) < C"), ("C > C[1]", "(bars_held >= 2) & (HMA(9) < C)"), ("rt_slope(C, 10) > 0", "rt_slope(C, 10) < 0"),
])
def test_both_engines_trade_the_same(setup, leave):
    rust, python = _trades(_panel(), setup, leave)
    assert sorted(rust) == sorted(python) and rust


def test_a_weighted_average_of_a_price_that_stands_still_is_that_price():
    rust, _ = _trades(_panel(), "WMA(C, 10) > C")
    assert "FLAT" not in {symbol for symbol, *_ in rust}


def test_what_a_slower_strategy_cannot_have_yet_is_named():
    hours = _panel(rows=120)
    stamps = [pd.Timestamp("2024-01-02 10:00") + pd.Timedelta(days=k // 6, hours=k % 6) for k in range(120)]
    hours.index = hours.index.set_levels(pd.DatetimeIndex(stamps), level=0)
    hours.attrs.update(timeframe="1h", bar_label="end")
    options = {"timeframe": "1h"}
    rust, python = _trades(hours, "Stoc(5, 3) > 50", decision_timeframe="1d", options=options)
    assert sorted(rust) == sorted(python) and rust
    with pytest.raises(RustFallbackRefused, match="WMA is not in the fast engine yet"):
        _trades(hours, "WMA(C, 5) > C", decision_timeframe="1d", options=options)
