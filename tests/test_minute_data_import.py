"""Files with bars inside the day in an Import section: what is read from them, and what a run and ``-check`` say about it."""
from __future__ import annotations

import pandas as pd
import pytest

from photontest import csv_cache, realtest_execution
from photontest.cli import main as photontest
from photontest.rts_check import RtsRefusal
from tests.test_rust_data_finer_than_the_test import DAYS

ENGINES = pytest.mark.parametrize("engine", [{"core": "rust_only"}, {"core": "python", "bar_core": "off"}], ids=["rust", "python"])
HEAD = ["Symbol", "Date", "Time", "Open", "High", "Low", "Close", "Volume"]


def run_rts(script, **more):
    """A run that counts no try (its first one says so in the notes)."""
    return realtest_execution.run_rts(script, trial_log=False, **more)


def _file(folder, bars=DAYS, day="%m/%d/%Y", in_date="", drop=()):
    """``bars`` as a file; ``in_date``: the times stand in the Date column, in this form."""
    rows = bars.reset_index()
    rows.columns = ["When", "Symbol", "Open", "High", "Low", "Close", "Volume"]
    rows["Date"], rows["Time"] = rows.When.dt.strftime(day + in_date), rows.When.dt.strftime("%H:%M")
    rows = rows[[name for name in HEAD if not (in_date and name == "Time")]]
    rows.to_csv(folder / "bars.csv", index=False)
    return rows


def _script(folder, *, imports="", settings="Hourly", own="", setup="C > 0", leave="0"):
    text = f"""Import:
  DataSource: CSV
  CSVFile: bars.csv
{imports}Settings:
  BarSize: {settings}
  AccountSize: 100000
  EndOfTestExits: True
Strategy: S
  Side: Long
{own}  EntrySetup: {setup}
  EntryTime: NextOpen
  ExitRule: {leave}
  ExitTime: NextOpen
  QtyType: Shares
  Quantity: 1
"""
    (folder / "s.rts").write_text(text)
    return folder / "s.rts"


def _trades(result):
    return [(round(trade["entry_price"], 2), round(trade["exit_price"], 2)) for trade in result.results[0]["trades"]]


MINUTE = "  BarSize: 1m\n"


# --- times in the Date column, and rows an import leaves out ------------------------------------------------------------


@pytest.mark.parametrize("day, clock", [("%m/%d/%Y", " %H:%M"), ("%Y-%m-%d", " %H:%M:%S"), ("%Y-%m-%d", "T%H:%M")])
def test_times_in_the_date_column_are_read(tmp_path, day, clock):
    _file(tmp_path, day=day, in_date=clock)
    split = run_rts(_script(tmp_path, imports=MINUTE, own="  BarSize: Hourly\n", setup="C = 101", leave="C = 104"))
    assert split.data_used["rows"] == 540 and _trades(split) == [(102.0, 105.0)] and split.notes == ()


def test_times_in_the_date_column_of_a_daily_script_are_refused_and_named(tmp_path):
    _file(tmp_path, day="%Y-%m-%d", in_date=" %H:%M:%S")
    with pytest.raises(RtsRefusal) as refused:
        run_rts(_script(tmp_path, imports="  BarSize: Daily\n", settings="Daily"))
    assert refused.value.diagnostics[0].message.endswith("The Date column holds times of day (2025-01-06 09:01:00), and BarSize is Daily. "
                                                         "Set BarSize to the size of the bars.")


def test_a_daily_file_stamped_at_the_close_stays_daily(tmp_path):
    closes = DAYS[DAYS.index.get_level_values(0).strftime("%H:%M") == "12:00"]
    _file(tmp_path, closes, day="%Y-%m-%d", in_date=" %H:%M:%S")
    result = run_rts(_script(tmp_path, settings="Daily"))
    assert result.data_used["rows"] == 3 and result.data_used["first_bar"] == "2025-01-06 00:00:00" and result.notes == ()


@pytest.mark.parametrize("change, said", [
    (lambda rows: rows.Date.where(rows.index != 5, "2025-01-06"), "Some rows of the Date column hold a time of day and some do not."),
    (lambda rows: rows.Date + "Z", "The Date column holds times with a time zone."),
])
def test_dates_that_cannot_be_read_one_way_are_refused(tmp_path, change, said):
    rows = _file(tmp_path, day="%Y-%m-%d", in_date=" %H:%M:%S")
    rows.assign(Date=change(rows)).to_csv(tmp_path / "bars.csv", index=False)
    with pytest.raises(RtsRefusal, match=said):
        run_rts(_script(tmp_path, imports=MINUTE))


DAILY = pd.DataFrame([("AAA", "01/06/2025", 100, 100, 100, 100, 1), ("AAA", "01/07/2025", 101, 101, 101, 101, 1),
                      ("AAA", "01/08/2025", 102, 102, 102, 102, 1)], columns=[name for name in HEAD if name != "Time"])


@pytest.mark.parametrize("more, imports, notes", [
    (DAILY.iloc[:1], "", ["Read 3 of 4 rows: 1 repeats a date and symbol."]),
    (DAILY.iloc[:1].assign(High=101.5, Close=101.5), "", ["Read 3 of 4 rows: 1 repeats a date and symbol. AAA on 01/06/2025 stands twice, "
                                                          "close 100 and 101.5; the first is used."]),
    (DAILY.iloc[:1].assign(Volume=7), "", ["Read 3 of 4 rows: 1 repeats a date and symbol. AAA on 01/06/2025 stands twice, volume 1 and 7; "
                                           "the first is used."]),
    (DAILY.iloc[:1].assign(Date="01/09/2025", Close=None), "", ["Read 3 of 4 rows: 1 has no close."]),
    (DAILY.iloc[:0], "  IncludeList: AAA, ZZZ\n", ["IncludeList names ZZZ, which the file does not have."]),
    (DAILY.iloc[:1].assign(Symbol="BBB"), "  IncludeList: AAA\n  EndDate: 01/08/2025\n", []),  # asked for: not named
])
def test_rows_an_import_leaves_out_are_said_by_the_run_and_by_check(tmp_path, monkeypatch, capsys, more, imports, notes):
    monkeypatch.setattr(csv_cache, "MIN_BYTES", 0)  # the second load comes from the cache and says the same
    pd.concat([DAILY, more]).to_csv(tmp_path / "bars.csv", index=False)
    script = _script(tmp_path, imports=imports, settings="Daily")
    for _ in range(2):
        result = run_rts(script)
        assert result.data_used["rows"] == 3 and list(result.notes) == notes
    assert photontest(["-check", str(script)]) == 0
    assert capsys.readouterr().out.splitlines() == [*notes, "check: ok. Prices and history are checked by the test."]


def test_a_later_source_that_replaces_bars_of_an_earlier_one_is_no_loss(tmp_path):
    (tmp_path / "more").mkdir()
    DAILY.drop(columns="Symbol").assign(Close=100.5, High=103, Low=99).to_csv(tmp_path / "more" / "AAA.csv", index=False)
    DAILY.to_csv(tmp_path / "bars.csv", index=False)
    assert run_rts(_script(tmp_path, imports="  DataPath: more\n", settings="Daily")).notes == ()


# --- a strategy without its own BarSize decides on the test's bars -------------------------------------------------------


@ENGINES
@pytest.mark.parametrize("own", ["", "  BarSize: Hourly\n"], ids=["no own size", "own size"])
def test_a_strategy_decides_on_the_test_bars_when_the_import_is_finer(tmp_path, engine, own):
    # The second hour's close, 101, buys at the next minute, 102. The next morning's first hour, 104, sells at 105.
    # On every minute it would buy at 101 and sell at 104.
    _file(tmp_path)
    result = run_rts(_script(tmp_path, imports=MINUTE, own=own, setup="C > 100.5", leave="C > 103.5"), engine_options=engine)
    assert _trades(result)[0] == (102.0, 105.0)


@pytest.mark.parametrize("own", ["", "  BarSize: Daily\n"], ids=["no own size", "own size"])
def test_a_daily_test_on_minute_bars_decides_once_a_day(tmp_path, own):
    # The days close at 103, 106, 109: bought at the second day's first price, sold at the third's and bought there again.
    _file(tmp_path)
    result = run_rts(_script(tmp_path, imports=MINUTE, settings="Daily", own=own, setup="C > 100.5", leave="C > 103.5"),
                     engine_options={"bar_core": "off"})
    assert _trades(result) == [(104.0, 107.0), (107.0, 109.0)]


@ENGINES
def test_earlier_bars_averages_and_data_items_count_the_test_bars(tmp_path, engine):
    # C[1], MA(C, 2) and the Data item at the second hour: 100, 100.5 and 201. Counted in minutes they would be 101, 101 and 202.
    _file(tmp_path)
    script = _script(tmp_path, imports=MINUTE, setup="C[1] = 100 and MA(C, 2) = 100.5 and Two = 201", leave="C > 103.5")
    script.write_text(script.read_text().replace("Strategy: S", "Data:\n  Two: Sum(C, 2)\nStrategy: S"))
    assert _trades(run_rts(script, engine_options=engine))[0] == (102.0, 105.0)


# --- an Import without BarSize: the size is read from the times --------------------------------------------------------


@ENGINES
@pytest.mark.parametrize("in_date", ["", " %H:%M"], ids=["Time column", "times in Date"])
def test_the_bar_size_is_read_from_the_times_and_said(tmp_path, capsys, engine, in_date):
    _file(tmp_path, in_date=in_date)
    script = _script(tmp_path, setup="C > 100.5", leave="C > 103.5")
    result = run_rts(script, engine_options=engine)
    assert _trades(result)[0] == (102.0, 105.0)
    assert result.notes == ("Read as 1-minute bars; the strategy decides once an hour.",)
    assert photontest(["-check", str(script)]) == 0
    assert capsys.readouterr().out.splitlines() == ["Read as 1-minute bars; the strategy decides once an hour.", "check: ok. Prices and history are checked by the test."]


def test_a_daily_test_on_a_minute_file_says_what_it_does(tmp_path):
    _file(tmp_path)
    result = run_rts(_script(tmp_path, settings="Daily", setup="C > 100.5", leave="C > 103.5"), engine_options={"bar_core": "off"})
    assert _trades(result) == [(104.0, 107.0), (107.0, 109.0)]
    assert result.notes[0] == "Read as 1-minute bars; the strategy decides once a day."


@pytest.mark.parametrize("own, settings, said", [
    ("  BarSize: Hourly\n", "Hourly", "Read as 1-minute bars."),  # the strategy says itself when it decides
    ("", "1m", "Read as 1-minute bars."),
])
def test_only_what_was_read_is_said_when_nothing_else_follows_from_it(tmp_path, own, settings, said):
    _file(tmp_path)
    assert run_rts(_script(tmp_path, settings=settings, own=own)).notes == (said,)


def test_a_daily_file_says_nothing(tmp_path):
    DAILY.to_csv(tmp_path / "bars.csv", index=False)
    assert run_rts(_script(tmp_path, settings="Daily")).notes == ()


@pytest.mark.parametrize("minutes, settings, said", [
    ((0, 5, 12, 17, 24, 29, 36), "Hourly", "Write BarSize in Import: the bars are 5 and 7 minutes apart."),
    ((0, 3, 6, 9, 12, 15), "Hourly", "The bars are 3 minutes apart. PhotonTest reads bars of 1, 2, 5, 10, 15, 20 and 30 minutes"),
    ((0, 2, 5, 11, 13, 16), "1m", None),  # thin 1-minute bars: the Settings BarSize fits every step, so it stands as before
])
def test_times_that_name_no_size_are_asked_for(tmp_path, minutes, settings, said):
    rows = [("AAA", day, f"10:{minute:02d}", 100, 100, 100, 100, 1) for day in ("01/06/2025", "01/07/2025") for minute in minutes]
    pd.DataFrame(rows, columns=HEAD).to_csv(tmp_path / "bars.csv", index=False)
    script = _script(tmp_path, settings=settings)
    if said is None:
        assert run_rts(script).data_used["rows"] == 2 * len(minutes)
    else:
        with pytest.raises(RtsRefusal, match=said):
            run_rts(script)
        assert photontest(["-check", str(script)]) == 2


def test_an_import_without_bar_size_runs_as_one_that_writes_it(tmp_path):
    # What the read size does is what the written one does, down to the trades and the saved recipe.
    _file(tmp_path)
    results = [run_rts(_script(tmp_path, imports=imports, setup="C > C[1]", leave="C < C[1]")) for imports in ("", MINUTE)]
    assert _trades(results[0]) == _trades(results[1]) and results[0].data_used == results[1].data_used
