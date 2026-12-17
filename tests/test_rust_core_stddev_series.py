"""Rows 9 + 14 (plan P2-b2): windows over Data and Library series on the Rust core.

Row 9: StdDev of a formula, a Data item or a Library item inside a Data item (on its producer), a Library item or a
strategy field read through the producer plan; MA / rt_ma with a Min(BarNum, n) count of such a series on a producer.
RealTest: StdDev(expr, count) takes any data series formula (realtest_guide.txt 20245-20251, population STDEV.P) and
"Every term in every function ... can be its own formula" (9190-9193). [PY] post-processes these windows
(indicator_registry.apply_post_process): indicators_v2._roll_std_2d (running sums, population) over the symbol's own
bars (own_bars.on_own_rows), float64; available bars on a producer (expr_eval: use_available_bars True), the Library
setting in a Library item; a Min(BarNum, n) count forces available bars (MA over own bars, rt_ma over physical bars).
A gappy symbol with fewer own bars than the window has no StdDev value (_roll_std_2d's short source, R2.11) on both
cores. Guide note: with UseAvailableBars True the guide computes over the bars available (21790-21792); [PY] gives no
value there, and Rust follows [PY].

Row 14: a Library window whose series reads a Data item with literal controls is lowered (R11.1: arguments are
classified by the call's post-process signature, series vs control); a Data item in a control (PercentRank's count,
PercentRankN's percentile or length) keeps the refusal, and [PY] decides.

Every backtest case runs the Python loop and Rust (rust_only) and compares them exactly (compare_results); each case
trades.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.evalcheck import check_expressions
from photontest.engine.rust.lower import lower

pytest.importorskip("photon_rust_core")

AVAILABILITY = [{"use_available_bars": False, "rt_library_use_available_bars": False},
                {"use_available_bars": False, "rt_library_use_available_bars": True},
                {"use_available_bars": True, "rt_library_use_available_bars": False},
                {"use_available_bars": True, "rt_library_use_available_bars": True}]
RT = {"allocator_mode": "realtest", "liquidate_on_end": True, "rt_execution_warmup": False}
STDDEV = "series:StdDev outside a prepared base-clock indicator or a strategy field's price arithmetic"
AVAILABLE_COUNT = "with an available-bar count on a producer"
LIBRARY_COUNT = "window:a Library count reads a Data item"


def panel(timeframe="1d", rows=120):
    """AAA has holes, LATE lists late (with a hole), GONE leaves for 12 rows and returns, BBB is complete, NEW lists
    8 rows before the end with a hole (7 own bars: fewer than a 10-bar window)."""
    freq = "h" if timeframe == "1h" else "D"
    dates = pd.date_range("2024-01-01", periods=rows, freq=freq)
    frames = []
    for i, (symbol, start, missing) in enumerate([("AAA", 0, [15, 16, 39, 70]), ("BBB", 0, []), ("LATE", 9, [41]),
                                                   ("GONE", 0, list(range(30, 42))), ("NEW", rows - 8, [3])]):
        k = np.arange(rows - start)
        c = 30 + (.05 + .03 * i) * k + 2.3 * np.sin(k * .41 + i) + .8 * np.sin(k * 1.7 + 2 * i)
        f = pd.DataFrame({"date": dates[start:], "symbol": symbol, "O": c + .13, "H": c + 1.1 + .2 * np.cos(k),
                          "L": c - .9, "C": c, "V": 1000. + 40 * np.cos(k * .3 + i) + k})
        frames.append(f.drop(index=[m for m in missing if m < len(f)]))
    frame = pd.concat(frames).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe=timeframe, bar_label="start")
    return frame


def bars_only(name):
    """A Data item on the rows with a producer bar (outside the producer plan it is read raw)."""
    return f"If(IsNaN(C), NaN, {name})"


def parity(strategies, frame, options):
    """The Python loop and Rust (rust_only) give the same result exactly; every strategy trades."""
    out = {}
    for core, extra in (("python", {"bar_core": "off"}), ("rust_only", {})):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run_backtest(strategies, frame.copy(), 100_000.0, {**options, **extra, "core": core})
        out[core] = result if isinstance(result, list) else [result]
    assert all(row.get("core_path") == "rust" for row in out["rust_only"])
    report = compare_results(out["python"], out["rust_only"], kind="case", exact=True)
    assert report.passed, report.text()
    return out["python"]


def trades_by_strategy(rows):
    counts: dict[str, int] = {}
    for row in rows:
        for trade in row["trades"]:
            name = str(trade.get("strategy") or trade.get("strategy_name") or row.get("strategy_name"))
            counts[name] = counts.get(name, 0) + 1
    return counts


# ---- row 9: values (evalcheck: the Python engine's prepared matrices against the core, exactly) ----------------

@pytest.mark.parametrize("timeframe", ["1d", "1h"])
@pytest.mark.parametrize("availability", AVAILABILITY)
def test_stddev_of_data_and_library_series_equals_python_by_value(timeframe, availability):
    definitions = {"R": {"expression": "C / C[1] - 1", "bar_size": timeframe},
                   "SD": {"expression": "StdDev(R, 5)", "bar_size": timeframe},
                   "SDI": {"expression": "StdDev(C / C[1] - 1, 5)", "bar_size": timeframe},
                   "SD10": {"expression": "StdDev(R, 10)", "bar_size": timeframe},  # NEW: a short source
                   "SDV": {"expression": "StdDev(V * C - V, 6)", "bar_size": timeframe}}
    library = {"LX": "C / V", "LR": "C / C[1] - 1"}
    texts = [bars_only("SD"), bars_only("SDI"), bars_only("SD10"), bars_only("SDV"),
             "StdDev(R, 5)", "StdDev(R, 10)", "StdDev(C / V, 5)", "StdDev(LX, 10)", "StdDev(LR, 4)",
             "StdDev(C - O, 5)"]
    options = {"data_validation_mode": "off", "time_index_guard": "off", **availability,
               "data_definitions": definitions, "library": library}
    reports = check_expressions(texts, panel(timeframe, rows=80), base_timeframe=timeframe, options=options,
                                exact=True)
    assert all(report.passed for report in reports.values()), {k: v for k, v in reports.items() if not v.passed}


def test_stddev_series_forms_lower_and_symbol_extern_keeps_its_refusal():
    definitions = {"R": {"expression": "C / C[1] - 1", "bar_size": "1d"},
                   "SD": {"expression": "StdDev(R, 10)", "bar_size": "1d"},
                   "Base": {"expression": "rt_ma(SD, Min(BarNum, 30))", "bar_size": "1d"},
                   "BaseMA": {"expression": "MA(SD, Min(BarNum, 30))", "bar_size": "1d"}}
    strategy = AdvancedStrategy(name="L", side="long", entry_setup="SD > 0 and Base > 0 and BaseMA > 0",
                                exit_rule="BarsHeld >= 1", setup_score="StdDev(R, 10)")
    program = lower([strategy], {"LSD": "StdDev(C / C[1] - 1, 10)"}, data_definitions=definitions)
    assert not program.refusals, dict(program.refusals)
    windows = [node for node in program.nodes if node.op in {"fn:rt_ma", "fn:ma"} and node.attr[2]]
    assert {node.op for node in windows} == {"fn:rt_ma", "fn:ma"}  # the own-bar (available_count) windows
    # a symbol Extern's formula is not ported
    extern = AdvancedStrategy(name="E", side="long", entry_setup="Extern($BBB, StdDev(C / C[1] - 1, 5)) > 0.01",
                              exit_rule="BarsHeld >= 1")
    assert STDDEV in lower([extern], {}).refusals
    # Highest of a formula with a Min(BarNum, n) count on a producer stays refused ([PY]'s own rule, not tested)
    top = {"R": {"expression": "C / C[1] - 1", "bar_size": "1d"},
           "Top": {"expression": "Highest(R, Min(BarNum, 5))", "bar_size": "1d"}}
    assert any(AVAILABLE_COUNT in key for key in lower([AdvancedStrategy(name="T", side="long", entry_setup="Top > 0",
                                                                         exit_rule="BarsHeld >= 1")], {},
                                                       data_definitions=top).refusals)


# ---- row 9: backtests through the producer plan -------------------------------------------------------------------

def trend_definitions(bar_size, average, short=10, base=30):
    """A trend z-score long/short shape: a Data return, its StdDev and an available-count
    average of that StdDev on the producer."""
    return {
        "ret1": {"expression": "If(BarNum > 1 and C[1] > 0, C / C[1] - 1, 0)", "bar_size": bar_size},
        "sd": {"expression": f"StdDev(ret1, {short})", "bar_size": bar_size},
        "sd_base": {"expression": f"{average}(sd, Min(BarNum, {base}))", "bar_size": bar_size},
        "z": {"expression": f"If(MA(C, {short}) > 0 and sd > 0, (C - MA(C, {short})) / (MA(C, {short}) * sd), 0)",
              "bar_size": bar_size},
        "consistency": {"expression": "If(sd > 0 and sd_base > 0, sd_base / sd, 1)", "bar_size": bar_size},
    }


def trend_strategies():
    common = dict(qty_type="percent", quantity=0.2, max_positions=2)
    return [AdvancedStrategy(name="TrendLong", side="long", entry_setup="z > 0.3 and consistency > 0.4",
                             exit_rule="z <= 0 or BarsHeld >= 4", setup_score="z", **common),
            AdvancedStrategy(name="TrendShort", side="short", entry_setup="z < -0.3 and consistency > 0.4",
                             exit_rule="z >= 0 or BarsHeld >= 4", setup_score="-z", **common)]


@pytest.mark.parametrize("average", ["rt_ma", "MA"])
@pytest.mark.parametrize("availability", [AVAILABILITY[0], AVAILABILITY[3]])
def test_trendz_shape_daily(average, availability):
    rows = parity(trend_strategies(), panel("1d"), {**RT, **availability,
                                                    "data_definitions": trend_definitions("1d", average)})
    counts = trades_by_strategy(rows)
    assert counts.get("TrendLong") and counts.get("TrendShort"), counts


@pytest.mark.parametrize("average", ["rt_ma", "MA"])
def test_trendz_shape_hourly_same_clock(average):
    rows = parity(trend_strategies(), panel("1h"), {**RT, "timeframe": "1h",
                                                    "data_definitions": trend_definitions("1h", average)})
    counts = trades_by_strategy(rows)
    assert counts.get("TrendLong") and counts.get("TrendShort"), counts


def test_daily_stddev_items_on_an_hourly_test():
    # a Daily producer on an hourly test (its own Daily bars; a symbol with a missing day keeps a hole there)
    frame = panel("1h", rows=24 * 16)
    rows = parity(trend_strategies(), frame, {**RT, "timeframe": "1h",
                                              "data_definitions": trend_definitions("1d", "rt_ma", short=3, base=5)})
    assert sum(trades_by_strategy(rows).values()), rows


def test_strategy_field_and_library_stddev_of_data_items():
    # R2.11: StdDev(item, 10) at a strategy-field root and in a Library item, both reading a Data item
    definitions = {"ret1": {"expression": "C / C[1] - 1", "bar_size": "1d"}}
    library = {"LSD": "StdDev(ret1, 8)", "LSDI": "StdDev(C / C[1] - 1, 6)"}
    long = AdvancedStrategy(name="FieldSD", side="long", entry_setup="StdDev(ret1, 10) > 0.02 and C > C[1]",
                            exit_rule="BarsHeld >= 3 or StdDev(ret1, 10) < 0.015", setup_score="StdDev(ret1, 10)",
                            qty_type="percent", quantity=0.2, max_positions=2)
    short = AdvancedStrategy(name="LibrarySD", side="short", entry_setup="LSD > 0.02 and LSDI > 0.015 and C < C[1]",
                             exit_rule="BarsHeld >= 2", setup_score="LSD", qty_type="percent", quantity=0.2,
                             max_positions=2)
    rows = parity([long, short], panel("1d"), {**RT, "data_definitions": definitions, "library": library})
    counts = trades_by_strategy(rows)
    assert counts.get("FieldSD") and counts.get("LibrarySD"), counts


@pytest.mark.parametrize("data", [False, True])
def test_library_stddev_of_a_library_formula(data):
    # without Data items the Library item is the base path's post-process (the Library availability, a float32
    # C / V source); with one the strategy fields are rewritten onto the producer
    options = {**RT, "rt_library_use_available_bars": False,
               "library": {"Ratio": "C / V", "Vol": "StdDev(Ratio, 6)", "Ret": "StdDev(C / C[1] - 1, 7)"}}
    if data:
        options["data_definitions"] = {"Unused": {"expression": "1", "bar_size": "1d"}}
    strategy = AdvancedStrategy(name="LibVol", side="long", entry_setup="Vol > 0.0005 and Ret > 0.02",
                                exit_rule="BarsHeld >= 2", setup_score="Ret", qty_type="percent", quantity=0.2,
                                max_positions=2)
    rows = parity([strategy], panel("1d"), options)
    assert trades_by_strategy(rows).get("LibVol"), rows


# ---- row 14: a Library window over a Data item ----------------------------------------------------------------------

def fixture_panel(days=9):
    """masked_rank_fixture_v3's shape on a small hourly panel: AAA misses three hours, LATE lists on day 2, CCC
    misses most of day 4."""
    rows = 24 * days
    dates = pd.date_range("2024-01-01", periods=rows, freq="h")
    frames = []
    for i, (symbol, start, missing) in enumerate([("AAA", 0, [50, 51, 140]), ("BBB", 0, []), ("LATE", 30, [100]),
                                                   ("CCC", 0, list(range(80, 100)))]):
        k = np.arange(rows - start)
        c = 30 + .01 * k * (1 + i) + 2.3 * np.sin(k * .37 + i) + .7 * np.sin(k * 1.9 + 2 * i)
        f = pd.DataFrame({"date": dates[start:], "symbol": symbol, "O": c + .13, "H": c + 1.1, "L": c - .9, "C": c,
                          "V": 1000. + 50 * np.cos(k * .2 + i) + 10 * i})
        frames.append(f.drop(index=[m for m in missing if m < len(f)]))
    frame = pd.concat(frames).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="start")
    return frame


W = 24
FIXTURE_DATA = {"DDV": {"expression": "MA(V * C, 3)", "bar_size": "1d"},
                "Rank": {"expression": "#Rank(DDV)", "bar_size": "1d"},
                "Top": {"expression": "Rank <= 3 and BarNum >= 3 and V > 0", "bar_size": "1d"},
                "DownMove": {"expression": "(C[1] - C) / C[1]", "bar_size": "1h"},
                "UpMove": {"expression": "(C - C[1]) / C[1]", "bar_size": "1h"},
                "Eligible": {"expression": f"Extern(~Daily, Top) and BarNum >= {W}", "bar_size": "1h"},
                "FullDown": {"expression": f"PercentRank(DownMove, {W})", "bar_size": "1h"},
                "FullUp": {"expression": f"PercentRank(UpMove, {W})", "bar_size": "1h"},
                "Window": {"expression": "20", "bar_size": "1h"}}
FIXTURE_LIBRARY = {"LibraryDown": f"PercentRank(DownMove, {W})", "LibraryUp": f"PercentRank(UpMove, {W})",
                   "Unused": f"PercentRank(DownMove, {W + 3})", "MedianDown": f"rt_percentrankn(50, DownMove, {W})"}


def test_library_percentrank_of_a_data_item_matches_python():
    # A masked-rank research fixture: LibraryMismatch compares
    # the Data and Library forms of the same window and takes no trade on either core
    common = dict(side="long", qty_type="percent", quantity=0.01, exit_rule="1", entry_time="next_open",
                  exit_time="next_open")
    strategies = [
        AdvancedStrategy(name="LibraryMismatch", entry_setup="Eligible and (IsNaN(FullDown) or IsNaN(FullUp) or "
                         "IsNaN(LibraryDown) or IsNaN(LibraryUp) or FullDown != LibraryDown or FullUp != LibraryUp)",
                         **common),
        AdvancedStrategy(name="LibraryDownEntry", entry_setup="Eligible and LibraryDown >= 95", **common),
        AdvancedStrategy(name="LibraryUpEntry", entry_setup="Eligible and LibraryUp >= 95", **common),
        AdvancedStrategy(name="MedianEntry", entry_setup="Eligible and DownMove > MedianDown",
                         **common),
    ]
    rows = parity(strategies, fixture_panel(), {**RT, "timeframe": "1h", "use_available_bars": True,
                                                "data_definitions": FIXTURE_DATA, "library": FIXTURE_LIBRARY})
    counts = trades_by_strategy(rows)
    assert not counts.get("LibraryMismatch"), counts
    assert all(counts.get(name) for name in ("LibraryDownEntry", "LibraryUpEntry", "MedianEntry")), counts


@pytest.mark.parametrize("text,refused", [
    (f"PercentRank(DownMove, {W})", False),
    (f"rt_percentrankn(50, DownMove, {W})", False),
    ("PercentRank(DownMove, Window)", True),  # a Data item as the count
    (f"rt_percentrankn(Window, DownMove, {W})", True),  # as the percentile
    ("rt_percentrankn(50, DownMove, Window)", True),  # as the length
    ("Variance(DownMove, 4)", True),  # a window the core does not port (Codex P2-b2)
])
def test_library_window_arguments_are_classified_by_signature(text, refused):
    # R11.1: a Data item in the series slot is a post-processed source; in a control [PY] decides
    strategy = AdvancedStrategy(name="L", side="long", entry_setup="Eligible and C > O", exit_rule="1")
    program = lower([strategy], {"Item": text}, data_definitions=FIXTURE_DATA, base_timeframe="1h")
    assert any(LIBRARY_COUNT in key for key in program.refusals) == refused, dict(program.refusals)
