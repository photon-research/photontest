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
    symbols, values = expression_values(["MFI(14)"], _panel())
    python, rust = values["MFI(14)"]
    late, short = symbols.index("LATE"), symbols.index("SHORT")
    assert np.flatnonzero(~np.isnan(python[late]))[0] == np.flatnonzero(~np.isnan(rust[late]))[0] == 57 + 13
    assert np.isnan(rust[short]).all() and np.isnan(python[short]).all()
    _same(rust[late], python[late])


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
    with pytest.raises(RustFallbackRefused, match="KAMA is not in the fast engine yet"):
        _trades(hours, "KAMA(C, 5) > C", decision_timeframe="1d", options=options)


# ---- columns that Python computes once (photontest/engine/rust/column_inputs.py) ----

COLUMNS = ["SuperTrend(10, 3)", "KCTop(10, 1)", "KCBot(10, 1)", "SAR(0.02, 0.2)", "CRSI(3, 2, 20)", "StochRSI(7, 7, 3)", "TSI(12, 6)", "TRIX(5, 3)",
           "rt_hvol(C, 10, 252)", "ZLEMA(10)", "ESD(C, 10)", "ChaikinVol(10)", "ChaikinOsc(3, 10)", "ADL", "PVT", "OBV(10)", "EOM(10)", "VO(3, 10)",
           "KER(C, 10)", "ATHC", "rt_product(C / C[1], 5)", "rt_rank(C, 10)", "VolRank(10)", "RankN(2, C, 10)", "rt_stderr(C, 10)", "Kurtosis(C, 10)",
           "Skewness(C, 10)", "Spearman(C, V, 10)", "StdErr(C, V, 10)", "rt_sigspike(C, 10)", "RTWeek", "#DenseRank(ROC(C, 10))", "#ZScore(ROC(C, 10))", "#Median(C)",
           "#std(ROC(C, 5))", "rt_slope(Log(C), 10)", "rt_linreg(Log(C), 10)", "RSquared(Log(C), 10)", "Correl(Log(C), V, 10)",
           "Correl(C, Extern($AAA, C), 10)", "Extern($AAA, SuperTrend(10, 3))"]


@pytest.mark.parametrize("text", COLUMNS)
def test_an_indicator_that_python_computes_once_trades_the_same_on_both_engines(text):
    """In the entry, the stop and an exit beside bars_held, with a late stock and one that misses days."""
    leave = "bars_held >= 6" if text.startswith("RSquared") else f"(C < {text} and bars_held >= 2) or bars_held >= 6"  # Python has no such exit
    rust, python = _trades(_panel(holes=True), f"{text} > 0 and C > C[1]", leave, exit_stop=f"C * IF({text} > C, 0.97, 0.98)")
    assert sorted(rust) == sorted(python) and rust


@pytest.mark.parametrize("text", ["#Rank(ROC(C, 5)) <= 3", "C > #Avg(MA(C, 5))", "RSI(C, 3) < 40 and C > MA(C, 20)", "C > Highest(H, 5)[1]", "Slope(C, 10) > 0"])
def test_what_the_core_runs_itself_needs_no_column(monkeypatch, text):
    from photontest.engine.rust import column_inputs

    monkeypatch.setattr(column_inputs, "_evaluate", None)
    strategy = AdvancedStrategy(name="S", side="long", entry_setup=text, exit_rule="bars_held >= 3", qty_type="shares", quantity=1, max_positions=3)
    assert "tests_only" not in run_backtest(strategy, _panel(rows=60), 1e6, {"core": "rust_only"})


def test_a_rank_inside_each_sector_trades_the_same_on_both_engines():
    panel = _panel(holes=True)
    symbols = panel.index.get_level_values(1)
    panel["sector"] = symbols.map({name: k % 3 for k, name in enumerate(sorted(set(symbols)))}).astype(float)
    rust, python = _trades(panel, "#BySect(#Rank(ROC(C, 10))) <= 1")
    everyone, _ = _trades(panel, "#Rank(ROC(C, 10)) <= 1")
    assert sorted(rust) == sorted(python) and len(rust) > len(everyone)


def test_an_indicator_waits_for_its_bars_where_the_setting_says_so():
    """UseAvailableBars: False. RMA(C, 20) has no value on a stock's first 19 bars, in a rule as in the Library."""
    panel = _panel(rows=60)
    for setup, library in (("RMA(C, 20) > 0", {}), ("Smooth > 0", {"Smooth": "RMA(C, 20)"})):
        strategy = AdvancedStrategy(name="S", side="long", entry_setup=setup, exit_rule="bars_held >= 3", qty_type="shares", quantity=1, max_positions=20)
        trades = run_backtest(strategy, panel, 1e6, {"core": "rust_only", "use_available_bars": False, "library": library})["trades"]
        assert min(trade["entry_date"] for trade in trades) == 20  # bar 19 is the 20th: it decides, the next one buys


def test_a_stock_that_left_the_universe_still_sells_on_its_indicator():
    """As with an indicator of the core: MA(C, 20) goes on too."""
    panel = _panel()
    days = panel.index.get_level_values("date")
    panel["is_in_universe"] = (days <= days.unique()[60]).astype(float)
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="C > MA(C, 20)", exit_rule="C < SuperTrend(5, 1)", qty_type="shares", quantity=1,
                                max_positions=20)
    exits = [trade["exit_date"] for trade in _book(strategy, panel, "rust_only")["trades"]]
    assert any(61 < bar < 100 for bar in exits)


def _book(strategies, frame, core, **options):
    return run_backtest(strategies, frame, 1e6, {"core": core, "bar_core": "off", "liquidate_on_end": True, "time_index_guard": "off", **options})


def _rule(name, setup, **more):
    return AdvancedStrategy(name=name, side="long", entry_setup=setup, exit_rule="bars_held >= 2", qty_type="shares", quantity=1, max_positions=20, **more)


@pytest.mark.parametrize("strategies, data", [
    ([_rule("D", "C > Trend"), _rule("W", "C > Trend", bar_size="weekly")], None),  # one item, two clocks
    ([_rule("W", "C > SuperTrend(5, 2)", bar_size="weekly")], None),
    ([_rule("D", "C > Trend and Extern(~Weekly, C > Trend)")], None),
    ([_rule("D", "C > Trend and Week > 0")], {"Week": {"expression": "C > Trend", "bar_size": "1w"}}),
], ids=["daily and weekly strategy", "weekly strategy", "Extern", "Data item"])
def test_a_column_of_days_never_stands_for_weeks(strategies, data):
    options = {"library": {"Trend": "SuperTrend(5, 2)"}, **({"data_definitions": data} if data else {})}
    with pytest.raises(RustFallbackRefused):
        _book(strategies, _panel(), "rust_only", **options)


@pytest.mark.parametrize("cost", ["SuperTrend(5, 2) * 0", "Trend * 0", "Spearman(C, V, 5) * 0"])
def test_a_column_does_not_hide_that_a_cost_reads_the_unfinished_bar(cost):
    strategy = _rule("S", "C > Trend", slippage=cost)
    with pytest.raises(RustFallbackRefused, match="a Slippage formula reading the fill bar's H/L/C/V"):
        _book(strategy, _panel(), "rust_only", library={"Trend": "SuperTrend(5, 2)"})


def test_a_column_that_reads_the_account_or_fails_stays_on_python():
    for setup in ("Rank(S.Equity, 10) > 0", "SuperTrend(C, 3) > 0"):
        with pytest.raises(RustFallbackRefused):
            _book(_rule("S", setup), _panel(), "rust_only")
