"""Float-width proofs of the Rust lowering (lower.py _width_op / _width_gap).

The Python engine evaluates a static field with NumPy on the float32 price cache, so a result's width follows its
operands' dtypes; the lowering proves each operand's width and inserts round32 where the result is float32. An
operand it cannot prove refuses the run by name (the whole run falls back to Python).

1. The refusal names the operation's operand kinds and its formula, so a census can tell which operand is unproven.
2. Guards: a Data item read and a Daily() column (a prepared input) carry the width the preparation stores, so a
   setup on float32-sensitive values (odd products above 2**24) runs on Rust, bar for bar equal to the Python loop.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.lower import lower

pytest.importorskip("photon_rust_core")


@pytest.mark.parametrize("setup,library,key", [
    ("Avg(C, 5) - C > 0", {}, "dtype:bin- of unproven width in entry_setup (?/f32: (avg(C, 5) - C))"),
    ("C - Floor(C) > 0", {}, "dtype:bin- of unproven width in entry_setup (f32/?: (C - floor(C)))"),
    ("((C > O) + C) * 1000003 % 2 > 1", {},
     "dtype:bin+ of a comparison and float32 of unproven width in entry_setup (b/f32: ((C > O) + C))"),
    ("pow(C, O / C) > 30", {}, "dtype:fn:pow of unproven width in entry_setup (f32/f32: pow(C, (O / C)))"),
    ("Lim > 0", {"Lim": "Floor(C) - C"},
     "dtype:bin- of unproven width in a Library or Extern formula (?/f32: (floor(C) - C))"),
], ids=["function_left", "function_right", "comparison", "pow", "library"])
def test_a_width_refusal_names_the_operands(setup, library, key):
    strategy = AdvancedStrategy(name="T", side="long", entry_setup=setup, exit_rule="BarsHeld >= 2")
    refusals = dict(lower([strategy], library, None, None, "1d").refusals)
    assert refusals == {key: 1}


def _daily_frame(rows=60, seed=3):
    """Whole-number prices from 4097 up: a product of two odd prices is odd and above 2**24, so float32 rounds it
    to an even number (C * O % 4 then differs between the widths)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=rows, freq="D")
    parts = []
    for symbol in ("AAA", "BBB"):
        close = rng.integers(4097, 4600, rows).astype(float)
        open_ = rng.integers(4097, 4600, rows).astype(float)
        parts.append(pd.DataFrame({"date": dates, "symbol": symbol, "O": open_, "H": np.maximum(open_, close) + 1,
                                   "L": np.minimum(open_, close) - 1, "C": close, "V": 1000.0}))
    frame = pd.concat(parts).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1d", bar_label="start")
    return frame


def _widths_differ(left, right):
    wide = left.astype(np.float64) * right.astype(np.float64) % 4 > .5
    narrow = (left.astype(np.float32) * right.astype(np.float32)).astype(np.float64) % 4 > .5
    return bool((wide != narrow).any())


def _exact_on_rust(strategy, frame, options):
    options = {"time_index_guard": "off", "data_validation_mode": "off", "liquidate_on_end": True, **options}
    source = (lambda: frame.copy(deep=True)) if isinstance(frame, pd.DataFrame) else (lambda: frame)  # or a cache
    reference = run_backtest(strategy, source(), 1e9, {**options, "core": "python", "bar_core": "off"})
    candidate = run_backtest(strategy, source(), 1e9, {**options, "core": "rust"})
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    assert reference["trades"], "the case must trade"
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()


def _strategy(setup):
    return AdvancedStrategy(name="W", side="long", entry_setup=setup, entry_time="this_close", exit_rule="BarsHeld >= 1",
                            exit_time="this_close", qty_type="shares", quantity=1, max_positions=2)


def test_a_named_width_refusal_runs_the_python_engine():
    frame = _daily_frame()
    strategy = _strategy("Avg(C, 5) - C > 0")
    options = {"time_index_guard": "off", "data_validation_mode": "off", "timeframe": "1d", "bar_core": "off"}
    reference = run_backtest(strategy, frame.copy(deep=True), 1e9, {**options, "core": "python"})
    with warnings.catch_warnings():  # the fallback warns once per reason per process
        warnings.simplefilter("ignore")
        candidate = run_backtest(strategy, frame.copy(deep=True), 1e9, {**options, "core": "rust"})
    assert candidate["core_path"] == "python"
    assert "dtype:bin- of unproven width in entry_setup (?/f32: (avg(C, 5) - C))" in candidate["core_fallback"]["reason"]
    assert compare_results(reference, candidate, kind="case", exact=True).passed


@pytest.mark.parametrize("setup", ["Prod % 4 > 0.5", "(Prod - C * O + 1) % 4 > 0.5"], ids=["data", "data_minus_price"])
def test_a_data_item_read_has_the_stored_width(setup):
    frame = _daily_frame()
    assert _widths_differ(frame["C"].to_numpy(), frame["O"].to_numpy())
    _exact_on_rust(_strategy(setup), frame, {"timeframe": "1d",
                                             "data_definitions": {"Prod": {"expression": "C * O", "bar_size": "1d"}}})


def _hourly_frame(days=12, seed=4):
    """24 UTC hours a day; the close is constant within a day, so Daily(C, 1) is the previous day's whole number."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-03-04", periods=days * 24, freq="h", tz="UTC")
    parts = []
    for symbol in ("AAA", "BBB"):
        close = np.repeat(rng.integers(4097, 4600, days), 24).astype(float)
        parts.append(pd.DataFrame({"date": dates, "symbol": symbol, "O": close, "H": close + 1, "L": close - 1,
                                   "C": close, "V": 1000.0}))
    frame = pd.concat(parts).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="start")
    return frame


def test_a_daily_column_has_the_prepared_width():
    frame = _hourly_frame()
    closes = frame["C"].unstack().to_numpy()[::24]
    assert _widths_differ(closes[1:], closes[:-1])
    _exact_on_rust(_strategy("(C * Daily(C, 1)) % 4 > 0.5"), frame, {"timeframe": "1h"})


# 3. The available-bar aliases: a RealTest import rewrites a window with a min(BarNum, n) count to a column name
#    (normalize.py: Lowest(C, MIN(BarNum, 180)) -> lowest_C_180_avail). run.py builds it with compute_indicators
#    (available_bar_matrices), float32 storage like a prepared indicator, so its arithmetic with a float32 price is
#    float32 on the vector path and on the per-bar loop. Red on the base: dtype:bin- of unproven width (the "?" kind).

def _available(frame, name, period):
    """The alias over each symbol's available bars, float32 as run.py stores it (a frame without gaps)."""
    columns = {"lowest_c": ("C", "min"), "highest_h": ("H", "max"), "ma": ("C", "mean"), "ma_dollar": ("CV", "mean")}
    column, how = columns[name]
    values = frame["C"] * frame["V"] if column == "CV" else frame[column]
    if column == "CV":
        values = values.astype(np.float32).astype(np.float64)
    rolled = values.groupby(level="symbol").transform(lambda s: getattr(s.rolling(period, min_periods=1), how)())
    return rolled.to_numpy().astype(np.float32)


@pytest.mark.parametrize("name,alias", [("lowest_c", "lowest_C_3_avail"), ("highest_h", "highest_H_3_avail"),
                                        ("ma", "ma_3_avail"), ("ma_dollar", "ma_dollar_3_avail")])
@pytest.mark.parametrize("mode", ["static", "per_bar"])
def test_an_available_bar_alias_has_the_prepared_width(name, alias, mode):
    frame = _daily_frame()
    if name == "ma_dollar":
        frame["V"] = 1.0  # keeps C * V * C near 2**24, where float32 still has room below 4
    setup = f"(C * {alias}) % 4 > 0.5" + (" + 0 * MA(C - O, 5)" if mode == "per_bar" else "")
    assert _widths_differ(frame["C"].to_numpy(), _available(frame, name, 3))
    strategy = _strategy(setup)
    assert not lower([strategy], {}, None, None, "1d").refusals
    _exact_on_rust(strategy, frame, {"timeframe": "1d"})


def test_a_realtest_available_bar_entry_runs_on_rust():
    from photontest.rts_import import normalize_imported_rts_expression

    # The census shape: a symbol 20% above its lowest close over the available bars (at most 180) enters.
    rng = np.random.default_rng(9)
    rows = 80
    dates = pd.date_range("2023-01-02", periods=rows, freq="D")
    parts = []
    for symbol, slope in (("AAA", 25), ("BBB", 10)):
        close = (4099 + slope * np.arange(rows) + rng.integers(0, 40, rows)).astype(float)
        close[0] = 4099  # the odd lowest close of every bar
        open_ = close + rng.integers(-5, 5, rows)
        parts.append(pd.DataFrame({"date": dates, "symbol": symbol, "O": open_, "H": np.maximum(open_, close) + 1,
                                   "L": np.minimum(open_, close) - 1, "C": close, "V": 1000.0}))
    frame = pd.concat(parts).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1d", bar_label="start")
    # the census line's "and ...": a product whose float32 and float64 values differ on this book
    setup = normalize_imported_rts_expression(
        "100 * ((C - Lowest(C, MIN(BarNum, 180)))) / C > 20 and (C * Lowest(C, MIN(BarNum, 180))) % 4 < 1",
        resolve_functions=True)
    assert setup.count("lowest_C_180_avail") == 2
    lowest = frame["C"].groupby(level="symbol").cummin().to_numpy()
    assert _widths_differ(frame["C"].to_numpy(), lowest)
    _exact_on_rust(_strategy(setup), frame, {"timeframe": "1d", "use_available_bars": True})


@pytest.mark.parametrize("setup", ["(ma_3_avail * lowest_C_3_avail) % 4 > 0.5", "(MA(C, 3) * Lowest(C, 3)) % 4 > 0.5",
                                   "(MA(C, 3) * Lowest(C, 3)) % 4 > 0.5 + 0 * MA(C - O, 5)"],
                         ids=["alias", "prepared", "prepared_per_bar"])
def test_a_prepared_indicator_is_float32_on_a_float64_cache(setup):
    # compute_indicators stores float32 whatever the cache's dtype: two prepared operands multiply in float32 even when
    # the prices are a float64 cache's (float32-exact values, which the core accepts)
    from photontest.shared_cache import SharedDataCache

    frame = _daily_frame()
    cache = SharedDataCache.from_df(frame, dtype="float64")
    assert np.asarray(cache.C).dtype == np.float64
    closes = frame["C"]
    ma = closes.groupby(level="symbol").transform(lambda s: s.rolling(3).mean()).to_numpy().astype(np.float32)
    lowest = closes.groupby(level="symbol").transform(lambda s: s.rolling(3).min()).to_numpy().astype(np.float32)
    assert _widths_differ(ma, lowest)
    _exact_on_rust(_strategy(setup), cache, {"timeframe": "1d"})
