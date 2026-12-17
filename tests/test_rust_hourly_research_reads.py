"""543 W1 (P2-b1 + P4-b1): the hourly research reads on the Rust core, Rust == Python bar-exact.

Row 2: RealTest's `~4-Hour` / `~30-Minute` bar size names (also without a strategy on that clock). Row 1: BarDateTime,
the yyyymmddhhmm of the producer period's end. Row 3: `Extern($SYM, f)` on a row where SYM has no bar is nan on both
cores (RealTest guide 13158, 9531), and f's lags count SYM's own bars (probe 03 confirms later). Row 61: a producer
lag or window over values [PY] has before a symbol lists runs on each late lister's grid view (one dense-producer
mechanism, `fn:dense`)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest.engine.rust.compare import compare_results
from photontest.realtest_normalize import normalize_realtest_syntax
from photontest.rts_variants import run_script

pytest.importorskip("photon_rust_core")

STAMP = 202401000000  # BarDateTime reads are written as shares: value - STAMP
# [PY] evaluates BarDateTime in a Data item only on its clock-context producer path, which a Data item on another
# clock (a research file's Daily block) brings in
DAILY = "\nData:\n    BarSize: Daily\n    DailyMA: MA(C, 2)\n"


def _bars(start, periods, symbol, first_close=100., freq="1h", drop=()):
    stamps = pd.date_range(start, periods=periods, freq=freq)
    return [(t.strftime("%Y-%m-%d"), t.strftime("%H:%M"), symbol, first_close + i, first_close + i + 1,
             first_close + i - 1, first_close + i, 1000) for i, t in enumerate(stamps) if i not in drop]


def _script(tmp_path, rows, *, data="", strategy, bar="Hourly", bar_times="Start", sessions="", data_bar=None):
    pd.DataFrame(rows, columns="Date Time Symbol Open High Low Close Volume".split()).to_csv(
        tmp_path / "data.csv", index=False)
    block = f"Data:\n    BarSize: {data_bar}\n" if data_bar else "Data:\n"
    path = tmp_path / "script.rts"
    path.write_text(f"""Import:
    DataSource: CSV
    CSVFile: {tmp_path / 'data.csv'}
    CSVFields: Date, Time, Symbol, Open, High, Low, Close, Volume
    BarSize: {bar}
    BarTimes: {bar_times}
    ImportMode: Full

Settings:
    BarSize: {bar}
    AccountSize: 100000000
{sessions}
{block if data else ""}{data}
Strategy: Probe
    Side: Long
    QtyType: Shares
    EntryTime: ThisClose
    ExitRule: 1
    ExitTime: NextOpen
{strategy}
""")
    return path


def _run(path, core):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        options = {"core": core, **({"bar_core": "off"} if core == "python" else {})}  # the Python loop itself
        return run_script(str(path), source_text=path.read_text(), engine_options=options).results


def _trades(rows):
    return [(t["symbol"], int(t["entry_date"]), t["shares"]) for row in rows if not row.get("is_tracker")
            for t in row["trades"]]


def _parity(path):
    """Python's rows, after asserting the Rust core ran the script (no fallback) with the same results."""
    reference, candidate = _run(path, "python"), _run(path, "rust_only")
    assert all(row["core_path"] == "rust" for row in candidate), candidate[0].get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    assert _trades(reference) == _trades(candidate)
    assert _trades(reference), "the probe must trade"
    return reference


def _fallback(path):
    rows = _run(path, "rust")
    assert rows[0]["core_path"] == "python"
    return rows[0]["core_fallback"]["reason"]


# ---------------------------------------------------------------- row 2: ~4-Hour

@pytest.mark.parametrize("text, expected", [
    ("Extern(~4-Hour, C)", "Extern(~H4, C)"),
    ("Extern( ~ 30-Minute ,C)", "Extern( ~ M30 ,C)"),
    ("Extern(~1-hours, C) + Extern(~Hourly, C)", "Extern(~H1, C) + Extern(~Hourly, C)"),
    ("x - 4-Hour", "x - 4-Hour"),  # only a bar size after ~
    ("~4 - Hour", "~4 - Hour"),  # only Extern's first argument
])
def test_realtest_bar_size_names_after_a_tilde(text, expected):
    assert normalize_realtest_syntax(text) == expected


def test_a_bar_size_without_a_clock_is_a_clear_error(tmp_path):
    path = _script(tmp_path, _bars("2024-01-01", 30, "AAA"), strategy="    EntrySetup: Extern(~2-Hour, C) > 0\n"
                   "    Quantity: 1\n")
    with pytest.raises(ValueError, match="must be one of"):
        _run(path, "python")


@pytest.mark.parametrize("sessions", ["", "Sessions:\n    utc: 0:00-24:00\n"], ids=["no-session", "utc-session"])
def test_an_hourly_book_reads_a_four_hour_producer(tmp_path, sessions):
    rows = _bars("2024-01-01", 48, "AAA") + _bars("2024-01-01", 48, "BBB", 500.)
    path = _script(tmp_path, rows, sessions=sessions, data_bar="4-Hour", data="    FourC: C\n    FourMA: MA(C, 2)\n",
                   strategy="    EntrySetup: Symbol = $AAA\n"
                            "    Quantity: NoNaN(Extern(~4-Hour, FourC), 1) + 0 * NoNaN(Extern(~4-Hour, FourMA), 0)\n")
    trades = _parity(path)
    by_hour = {row: shares for symbol, row, shares in _trades(trades) if symbol == "AAA"}
    # the 00:00-04:00 bar (closes 100..103) is read from the close of the hourly bar 03:00-04:00 through 06:00-07:00
    assert by_hour[3] == by_hour[4] == by_hour[6] == 103.
    assert by_hour[7] == 107.


# ---------------------------------------------------------------- row 1: BarDateTime

@pytest.mark.parametrize("bar_times", ["Start", "End"])
@pytest.mark.parametrize("sessions", ["", "Sessions:\n    utc: 0:00-24:00\n"], ids=["no-session", "utc-session"])
def test_bar_date_time_is_the_bar_end(tmp_path, bar_times, sessions):
    path = _script(tmp_path, _bars("2024-01-01 20:00", 12, "AAA"), sessions=sessions, bar_times=bar_times,
                   data="    Stamp: BarDateTime\n" + DAILY,
                   strategy=f"    EntrySetup: 1\n    Quantity: Stamp - {STAMP} + 0 * BarDateTime\n")
    trades = _trades(_parity(path))
    first = {"Start": 12100, "End": 12000}[bar_times]  # 2024-01-01 21:00 ends the first Start-labelled bar
    assert trades[0][2] == first
    if bar_times == "Start":
        assert trades[3][2] == 20000.  # the bar 23:00-24:00 is stamped 2024-01-02 00:00


@pytest.mark.parametrize("sessions", ["", "Sessions:\n    utc: 0:00-24:00\n"], ids=["no-session", "utc-session"])
@pytest.mark.parametrize("extern, published", [("Extern(~4-Hour, BarDateTime)", {2: 1., 3: 20000., 8: 20400.}),
                                               ("Extern(~Daily, BarDateTime)", {2: 1., 3: 20000., 27: 30000.})])
def test_bar_date_time_of_a_coarser_clock(tmp_path, extern, published, sessions):
    # a period is stamped with its end (the Daily bar of January 1 with 2024-01-02 00:00) and read from the close of
    # the hourly bar that ends with it (23:00-24:00, row 3)
    path = _script(tmp_path, _bars("2024-01-01 20:00", 40, "AAA"), sessions=sessions,
                   strategy=f"    EntrySetup: 1\n    Quantity: NoNaN({extern} - {STAMP}, 1)\n")
    shares = {row: value for _, row, value in _trades(_parity(path))}
    assert {row: shares[row] for row in published} == published


def test_bar_date_time_on_a_named_session_strategy(tmp_path):
    path = _script(tmp_path, _bars("2024-01-01", 60, "AAA"), sessions="Sessions:\n    day: 8:00-20:00\n",
                   strategy=f"    Session: day\n    EntrySetup: 1\n    Quantity: BarDateTime - {STAMP}\n")
    _parity(path)


@pytest.mark.parametrize("sessions", ["", "Sessions:\n    day: 9:00-15:00\n"], ids=["no-session", "day-session"])
def test_bar_date_time_of_a_short_day(tmp_path, sessions):
    # six hourly bars a day (09:00-15:00): the Daily period's BarDateTime as [PY] stamps it
    rows = [row for day in ("2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05")
            for row in _bars(f"{day} 09:00", 6, "AAA")]
    path = _script(tmp_path, rows, sessions=sessions,
                   strategy=f"    EntrySetup: 1\n    Quantity: NoNaN(Extern(~Daily, BarDateTime) - {STAMP}, 1)\n")
    _parity(path)


@pytest.mark.parametrize("extra", ["", " + 0 * NoNaN(Extern(~Daily, C), 0)"], ids=["alone", "with-a-daily-read"])
def test_bar_date_time_in_a_library_item_without_a_data_clock_stays_on_python(tmp_path, extra):
    # [PY] evaluates the item on its base context, which has no BarDateTime: it raises, and the core hands it over
    path = _script(tmp_path, _bars("2024-01-01 20:00", 12, "AAA"), data="    Stamp: BarDateTime\n",
                   strategy=f"    EntrySetup: 1\n    Quantity: Stamp - {STAMP}{extra}\n")
    with pytest.raises(Exception, match="BarDateTime in a Library or Data item without a Data clock"):
        _run(path, "rust_only")


def test_bar_date_time_of_a_day_closed_by_a_bar_count_falls_back(tmp_path):
    # with bars_per_session [PY]'s Daily period ends with its last bar, which the core's Daily calendar does not know
    rows = [row for day in ("2024-01-02", "2024-01-03", "2024-01-04") for row in _bars(f"{day} 09:00", 6, "AAA")]
    path = _script(tmp_path, rows,
                   strategy=f"    EntrySetup: 1\n    Quantity: NoNaN(Extern(~Daily, BarDateTime) - {STAMP}, 1)\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = run_script(str(path), source_text=path.read_text(),
                          engine_options={"core": "rust", "bars_per_session": 6}).results
    assert rows[0]["core_path"] == "python"
    assert "BarDateTime of a Daily period" in rows[0]["core_fallback"]["reason"]


def test_bar_date_time_of_a_week_on_daily_bars(tmp_path):
    path = _script(tmp_path, _bars("2024-01-01", 30, "AAA", freq="1D"), bar="Daily",
                   strategy=f"    EntrySetup: 1\n    Quantity: NoNaN(Extern(~Weekly, BarDateTime) - {STAMP}, 1)\n")
    _parity(path)


def test_bar_date_time_on_daily_bars(tmp_path):
    path = _script(tmp_path, _bars("2024-01-01", 20, "AAA", freq="1D"), bar="Daily",
                   strategy=f"    EntrySetup: 1\n    Quantity: BarDateTime - {STAMP}\n")
    trades = _trades(_parity(path))
    assert trades[0][2] == 10000.  # 2024-01-01 00:00


def test_a_bar_date_time_data_column_falls_back():
    # [PY] computes BarDateTime over a data column of that name (on hourly bars); the core read the column instead
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest

    stamps = pd.date_range("2024-01-02 20:00", periods=12, freq="1h")
    closes = 100. + np.arange(len(stamps))
    frame = pd.DataFrame(dict(O=closes, H=closes + 1., L=closes - 1., C=closes, V=1000., BarDateTime=np.arange(12.)),
                         index=pd.MultiIndex.from_product([stamps, ["A"]], names=["date", "symbol"]))
    frame.attrs.update(timeframe="1h", bar_label="start")
    options = dict(timeframe="1h", bar_label="start", allocator_mode="realtest", selector_mode="realtest",
                   liquidate_on_end=True, time_index_guard="off", bar_core="off")
    def strategy():
        return AdvancedStrategy(name="T", side="long", entry_setup="BarDateTime = 202401030000 or BarDateTime = 5",
                                exit_rule="BarsHeld >= 1", qty_type="shares", quantity=1.)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference = run_backtest([strategy()], frame, 10_000., {**options, "core": "python"})
        candidate = run_backtest([strategy()], frame, 10_000., {**options, "core": "rust"})
    assert len(reference["trades"]) == 1
    assert candidate["core_path"] != "rust"
    assert "a data column named BarDateTime" in candidate["core_fallback"]["reason"]


# ---------------------------------------------------------------- row 3: symbol Extern on rows without the bar

_REF_READS = ("    RefStamp: Extern($REF, BarDateTime)\n    Sync: RefStamp = BarDateTime\n"
              "    Ref24: Extern($REF, Sum(V > 0, 3))\n")


def test_a_reference_symbol_with_every_bar(tmp_path):
    rows = _bars("2024-01-01", 48, "AAA") + _bars("2024-01-01", 48, "REF", 500.)
    path = _script(tmp_path, rows, data=_REF_READS + DAILY,
                   strategy=f"    EntrySetup: Sync and Symbol = $AAA\n    Quantity: RefStamp - {STAMP} + Ref24\n")
    _parity(path)


# RealTest guide (docs/realtest_guide.txt): a reference to a symbol on a date where it has no bar returns nan
# ("there is no Monday bar for US indices, so references to them return nan", 13158; "a relative contract reference
# will return nan if the relevant contract does not include a bar for the current date", 9531-9532). A Data item is
# a column of each symbol's own worksheet, calculated for every bar of that symbol (7398-7412), so a lag or window
# in the Extern formula counts the symbol's own bars; a missing bar is absent, not a row (12629, 17281-17287).
_GAP_STRATEGIES = {
    "Probe": "NoNaN(RefStamp - {stamp}, 7)",
    "SyncQ": "2 + NoNaN(Sync, 0)",
    "LagQ": "NoNaN(RefLag, 7)",
    "SumQ": "NoNaN(Ref24, 7)",
    "OneQ": "NoNaN(RefOne, 7)",
    "PreQ": "NoNaN(RefPre, 7)",  # row 61: [PY]'s producer value before REF lists (2), on REF's first own bars
    "FormulaQ": "NoNaN(Extern($REF, BarDateTime) - {stamp}, 7)",  # a strategy formula, not a Data item
}


def _gap_expected(ref_rows):
    """Answer A of probe 03 (README): nan where REF has no bar; lags and windows over REF's own bars."""
    present = [pd.Timestamp(f"{date} {time}") for date, time, *_ in ref_rows]
    closes = {t: row[6] for t, row in zip(present, ref_rows)}
    origin = pd.Timestamp("2024-01-01")
    expected = {name: {} for name in _GAP_STRATEGIES}
    for k in range(47):  # the last row's entry has no next open
        t = origin + pd.Timedelta(hours=k)
        place = present.index(t) if t in closes else -1
        stamp = int((t + pd.Timedelta(hours=1)).strftime("%Y%m%d%H%M")) - STAMP
        expected["Probe"][k] = expected["FormulaQ"][k] = float(stamp) if place >= 0 else 7.
        expected["SyncQ"][k] = 3. if place >= 0 else 2.
        expected["LagQ"][k] = closes[present[place - 3]] if place >= 3 else 7.
        # on REF's first two own bars both cores give 0 (no trade), not nan: a short window is outside row 3
        expected["SumQ"][k] = 3. if place >= 2 else None if place >= 0 else 7.
        expected["OneQ"][k] = 1. if place >= 0 else 7.
        expected["PreQ"][k] = (closes[present[place - 3]] if place >= 3 else
                               2. if place >= 0 and 0 <= k - 3 and origin + pd.Timedelta(hours=k - 3) < present[0]
                               else 7.)
    return expected


@pytest.mark.parametrize("missing", [{"drop": (20, 21)}, {"periods": 40}, {"start": "2024-01-01 05:00"}],
                         ids=["gap", "ends-early", "lists-late"])
def test_a_reference_symbol_without_a_bar(tmp_path, missing):
    """Probe 03 (~/jobs/handoffs/rust_stats_parity_NATIVE_PROBES/03_btc_gap_extern.rts): `Extern($REF, f)` on an hour
    where REF has no bar (a hole inside its data, after its data ends, before it lists) is nan on both cores, also
    BarDateTime, a constant and a window; RefStamp = BarDateTime is therefore false there (guide 13158, 9531-9532).
    The native probe confirms later (README section 03, answer A)."""
    ref = _bars(missing.get("start", "2024-01-01"), missing.get("periods", 48), "REF", 500.,
                drop=missing.get("drop", ()))
    blocks = "".join(f"\nStrategy: {name}\n    Side: Long\n    QtyType: Shares\n    EntryTime: ThisClose\n"
                     f"    ExitRule: 1\n    ExitTime: NextOpen\n    EntrySetup: Symbol = $AAA\n"
                     f"    Quantity: {quantity.format(stamp=STAMP)}\n"
                     for name, quantity in _GAP_STRATEGIES.items() if name != "Probe")
    data = _REF_READS + ("    RefLag: Extern($REF, C[3])\n    RefOne: Extern($REF, 1)\n"
                          "    RefPre: Extern($REF, NoNaN(C, 2)[3])\n") + DAILY
    path = _script(tmp_path, _bars("2024-01-01", 48, "AAA") + ref, data=data,
                   strategy="    EntrySetup: Symbol = $AAA\n"
                            f"    Quantity: {_GAP_STRATEGIES['Probe'].format(stamp=STAMP)}\n" + blocks)
    reference = _parity(path)
    got = {row["strategy_name"]: {int(t["entry_date"]): t["shares"] for t in row["trades"]}
           for row in reference if not row.get("is_tracker")}
    expected = _gap_expected(ref)
    for name in _GAP_STRATEGIES:
        assert {k: got[name].get(k) for k in expected[name]} == expected[name], name


# ---------------------------------------------------------------- row 61: producer reads before a symbol lists

# [PY] reads an offset over the grid rows before a symbol lists (NoNaN(C, 2)[3] is 2 on LATE's first three bars);
# its RealTest-mode MA and Sum count the symbol's own bars, so those items only show the refusal is gone
@pytest.mark.parametrize("item, first", [("NoNaN(C, 2)[3]", [2., 2., 2.]), ("MA(NoNaN(C, 0), 5)", None),
                                         ("Sum(1, 4)", None), ("MA(NoNaN(C, 0), 3) + Extern($AAA, C)", None),
                                         ("NoNaN(C, 2)[3] + 1000 * Extern($AAA, C)[1]", None)])
@pytest.mark.parametrize("bar", ["Daily", "Hourly"])
def test_a_producer_window_over_values_before_a_symbol_lists(tmp_path, item, first, bar):
    freq = "1D" if bar == "Daily" else "1h"
    rows = _bars("2024-01-01", 30, "AAA", freq=freq) + _bars("2024-01-01", 30, "LATE", 500., freq=freq,
                                                             drop=range(8))
    # a Data block with its BarSize is a producer request ([PY] holds every grid row there)
    path = _script(tmp_path, rows, bar=bar, data_bar=bar, data=f"    Pre: {item}\n",
                   strategy="    EntrySetup: 1\n    Quantity: NoNaN(Pre, 1)\n")
    trades = _parity(path)
    late = [shares for symbol, row, shares in _trades(trades) if symbol == "LATE"]
    assert late, "the late lister must trade"
    if first is not None:
        assert late[:3] == first
    # a second run reuses the core's cached columns (an Extern column must stay whole-grid for the view)
    assert _trades(_run(path, "rust_only")) == _trades(trades)


def test_a_rank_over_a_value_before_a_symbol_lists_stays_on_python(tmp_path):
    # [PY] ranks the late lister's value before it lists too; the core's cross-sectional read has its own rows only
    rows = _bars("2024-01-01", 30, "AAA", freq="1D") + _bars("2024-01-01", 30, "LATE", 500., freq="1D", drop=range(8))
    path = _script(tmp_path, rows, bar="Daily", data_bar="Daily",
                   data="    Lagged: NoNaN(C, 2)[1]\n    Rnk: #Rank Lagged\n",
                   strategy="    EntrySetup: 1\n    Quantity: NoNaN(Rnk, 1)\n")
    assert "before a symbol lists" in _fallback(path)
