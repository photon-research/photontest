"""``photontest data check`` / ``pt.data_check``: each planted fault is named with its symbol and day, and a real market is left alone."""
import json

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest.app_services.services import data_quality
from photontest.app_services.services.data_quality import check_lines, prices_note
from photontest.cli import main
from photontest.data import completed_sessions
from photontest.data_validation import validate_ohlcv_frame

DAYS = completed_sessions("2024-01-02", pd.Timestamp("2024-06-01", tz="UTC"))


def panel(symbols=("AAA", "BBB", "CCC"), days=DAYS, seed=0):
    """Ordinary daily bars: 1% moves, a 2% range, steady volume."""
    rng = np.random.default_rng(seed)
    frames = []
    for symbol in symbols:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
        open_ = close * np.exp(rng.normal(0, 0.003, len(days)))
        frames.append(pd.DataFrame({"O": open_, "H": np.maximum(open_, close) * 1.01, "L": np.minimum(open_, close) * 0.99, "C": close,
                                    "V": rng.uniform(0.9, 1.1, len(days)) * 1e6, "date": days, "symbol": symbol}))
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


def scale(frame, symbol, first, last=None, prices=1.0, volume=1.0):
    """Multiply a symbol's prices and volume from its bar number ``first`` up to and without ``last``."""
    rows = np.flatnonzero(frame.index.get_level_values("symbol") == symbol)[first:last]
    frame = frame.copy()
    frame.iloc[rows, :4] *= prices
    frame.iloc[rows, 4] *= volume
    return frame


def found(report):
    return {finding["title"]: [(row["name"], row["text"][:10]) for row in finding["rows"]] for finding in report["findings"]}


def drop(frame, symbol, *days):
    return frame.drop([(day, symbol) for day in days])


def test_an_ordinary_market_has_nothing_to_say():
    report = pt.data_check(panel(), calendar="NYSE")
    assert report["findings"] == [] and report["wrong"] == 0 and report["notes"] == []
    assert (report["symbols"], report["bars"], report["first"], report["last"]) == (3, 3 * len(DAYS), "2024-01-02", "2024-05-31")
    assert prices_note(panel()) is None
    assert "Nothing looks wrong." in check_lines(report)


DAY = str(DAYS[60].date())


@pytest.mark.parametrize("title, frame", [
    ("A new price level overnight", scale(panel(), "BBB", 60, prices=0.25, volume=4)),        # a 4-for-1 split left in
    ("A new price level overnight", scale(panel(), "BBB", 60, prices=10, volume=0.1)),        # a reverse split
    ("A new price level overnight", scale(panel(), "BBB", 60, prices=0.17, volume=0.01)),     # another company, hardly traded
    ("One odd bar", scale(panel(), "BBB", 60, 61, prices=10)),                                # a decimal point
    ("One odd bar", scale(panel(), "BBB", 60, 61, prices=0.01, volume=0.5)),
])
def test_a_jump_on_an_ordinary_day_is_named_with_its_day_and_neighbours(title, frame):
    report = pt.data_check(frame, calendar="NYSE")
    assert found(report) == {title: [("BBB", DAY)]} and report["wrong"] == 1
    closes = frame["C"].xs("BBB", level="symbol").iloc[59:62]
    assert ", ".join(f"{close:g}" for close in closes) in report["findings"][0]["rows"][0]["text"]
    assert prices_note(frame) == "The prices of 1 symbol look wrong (BBB). The data check shows them."


def test_a_plain_split_is_called_one():
    text = lambda **change: pt.data_check(scale(panel(), "BBB", 60, **change))["findings"][0]["rows"][0]["text"]
    assert text(prices=0.25, volume=4).endswith("as after a 4-for-1 split")
    assert text(prices=10, volume=0.1).endswith("as after a 1-for-10 reverse split")
    assert "split" not in text(prices=0.15, volume=0.01)


@pytest.mark.parametrize("frame", [
    scale(scale(panel(), "BBB", 60, prices=0.4), "BBB", 60, 62, volume=20),                    # a crash
    scale(panel(), "BBB", 60, 61, prices=2.0, volume=30),                                      # a squeeze, over the next day
    scale(scale(panel(), "BBB", 57, prices=0.7), "BBB", 60, prices=0.5),                       # a slide that goes on
    scale(panel(), "BBB", 60, 61, prices=1.35),                                                # 35%, not above 40%
    scale(panel(), "BBB", 3, prices=0.25),                                                     # too early to know what is usual
], ids=["crash", "squeeze", "slide", "small", "new"])
def test_real_moves_are_no_faults(frame):
    assert pt.data_check(frame, calendar="NYSE")["findings"] == [] and prices_note(frame) is None


@pytest.mark.parametrize("bars", range(1, 30))
def test_a_jump_in_a_short_history_is_no_trouble(bars):
    for at in range(1, bars):
        frame = scale(panel(("AAA",), DAYS[:bars]), "AAA", at, prices=0.25, volume=4)
        assert (prices_note(frame) is None) == (at < 5), (bars, at)


def test_a_symbol_that_trades_once_a_day_may_jump():
    frame = scale(panel(), "BBB", 60, 61, prices=2)
    rows = frame.index.get_level_values("symbol") == "BBB"
    frame.loc[rows, ["O", "H", "L"]] = frame.loc[rows, ["C"] * 3].to_numpy()
    assert pt.data_check(frame)["findings"] == []


@pytest.mark.parametrize("change, words", [
    ({"H": 50.0}, "the high is below the low"), ({"O": 500.0}, "the open or close is outside"), ({"L": 0.0}, "zero or negative"),
    ({"O": -1.0}, "zero or negative"), ({"L": np.nan}, "a price is missing"), ({"C": np.nan}, "a price is missing"),
    ({"V": -5.0}, "the volume is missing or negative"), ({"V": np.nan}, "the volume is missing or negative"),
    (dict.fromkeys("OHLC", np.nan), None), ({"V": 0.0}, None), ({"C": 100.0, "H": 100.0, "L": 100.0, "O": 100.0}, None)])
def test_impossible_bars_are_the_bars_a_run_refuses(change, words):
    frame = panel()
    frame.loc[(DAYS[60], "BBB"), list(change)] = list(change.values())
    report = pt.data_check(frame, calendar=None)
    if words is None:
        validate_ohlcv_frame(frame.reset_index())
        assert report["findings"] == []
        return
    with pytest.raises(ValueError):
        validate_ohlcv_frame(frame.reset_index())
    assert found(report)["Impossible bars"] == [("BBB", DAY)] and words in report["findings"][0]["rows"][0]["text"]


def test_the_same_bar_twice_says_whether_the_copies_agree():
    frame = panel()
    again = frame.loc[[(DAYS[60], "BBB"), (DAYS[61], "CCC")]].copy()
    again.iloc[1, :4] *= 1.001
    report = pt.data_check(pd.concat([frame, again]))
    rows = {row["name"]: row["text"] for row in report["findings"][0]["rows"]}
    assert report["findings"][0]["title"] == "The same bar twice" and report["wrong"] == 2
    assert rows["BBB"] == f"{DAY}  twice, with the same numbers" and "twice, with closes" in rows["CCC"]


def test_missing_days_are_named_only_where_an_exchange_is_known():
    frame = drop(panel(), "BBB", *DAYS[10:13], DAYS[40])
    report = pt.data_check(frame, calendar="NYSE")
    assert report["wrong"] == 0 and [finding["title"] for finding in report["findings"]] == ["Days without a bar"]
    assert report["findings"][0]["rows"] == [
        {"name": "BBB", "text": f"{DAYS[10].date()} to {DAYS[12].date()} (3 days), {DAYS[40].date()}"}]
    unknown = pt.data_check(frame)
    assert unknown["findings"] == [] and "were not checked" in unknown["notes"][0]
    thin = pt.data_check(drop(panel(), "BBB", *DAYS[5:60:2]), calendar="NYSE")
    assert thin["findings"] == [] and thin["notes"] == [
        "1 symbol lacked days or bars on more than 10 occasions, as thinly traded ones do; those are not listed."]
    with pytest.raises(ValueError, match="no exchange calendar 'NOPE'"):
        pt.data_check(frame, calendar="NOPE")


def intraday(symbols=("AAA", "BBB"), days=DAYS[:20], close=16):
    """Half-hour bars from 10:00 on, with a lunch break and one short day."""
    stamps = [day + pd.Timedelta(hours=10, minutes=30 * k) for day in days for k in range(2 * (close - 10))
              if k not in (4, 5) and (day != days[7] or k < 4)]
    return panel(symbols, pd.DatetimeIndex(stamps))


def test_gaps_within_a_day_are_named_but_no_lunch_break_or_short_day():
    frame = intraday()
    assert pt.data_check(frame, calendar="NYSE")["findings"] == []
    noon, stamps = DAYS[12] + pd.Timedelta(hours=10), frame.index.get_level_values("date").unique()
    lost = drop(frame, "BBB", *[noon + pd.Timedelta(minutes=30 * k) for k in (1, 2)], stamps[3 * 10 + 7])
    report = pt.data_check(lost, calendar="NYSE")
    assert [(finding["title"], finding["wrong"], finding["rows"]) for finding in report["findings"]] == [
        ("Gaps within a day", False, [{"name": "BBB", "text": f"{DAYS[12].date()} 11:30:00  2 bars missing since 10:00:00 (and 1 earlier)"}])]
    thin = pt.data_check(drop(frame, "BBB", *(day + pd.Timedelta(hours=11) for day in DAYS[:12])), calendar="NYSE")
    assert thin["findings"] == [] and "more than 10 occasions" in thin["notes"][0]


def test_other_columns_keep_their_numbers_and_say_where_they_are_empty():
    frame = panel()
    frame["Score"] = np.arange(len(frame), dtype=float)
    frame.loc[(slice(None), "BBB"), "Score"] = np.nan
    frame["Sector"] = "Energy"
    frame["Never"] = np.nan
    report = pt.data_check(frame)
    empty, = report["findings"]
    assert empty["unit"] == "column" and not empty["wrong"] and empty["rows"] == [
        {"name": "Score", "text": f"empty on {len(DAYS)} of {len(frame)} bars, in 1 symbol"},
        {"name": "Never", "text": f"empty on {len(frame)} of {len(frame)} bars, in 3 symbols"}]
    assert "Empty cells in other columns: 2 columns" in "\n".join(check_lines(report))
    assert list(report["columns"]) == ["O", "H", "L", "C", "V", "Score", "Never"]
    assert report["columns"]["Score"] == {"filled": 2 * len(DAYS), "lowest": 0.0, "highest": len(frame) - 1.0,
                                          "average": pytest.approx(frame["Score"].mean())}
    assert report["columns"]["Never"] == {"filled": 0, "lowest": None, "highest": None, "average": None}


@pytest.mark.parametrize("symbols, years, ended, named", [
    (60, 8, 0, True), (60, 8, 1, True), (60, 8, 6, False), (11, 20, 0, False), (60, 3, 0, False)],
    ids=["today's members", "one gone since", "with those that left", "sector ETFs", "a short time"])
def test_a_long_list_in_which_hardly_anyone_ends_is_named(symbols, years, ended, named):
    days = pd.bdate_range("2010-01-04", periods=52 * years, freq="W-FRI")
    frame = panel([f"S{k:02d}" for k in range(symbols)], days)
    for k in range(ended):
        frame = drop(frame, f"S{k:02d}", *days[100 + k:])
    titles = [finding["title"] for finding in pt.data_check(frame)["findings"] if not finding["wrong"]]
    assert ("Hardly any symbol ever ended" in titles) is named and ("Prices end early" in titles) is bool(ended)


def test_crypto_trades_every_day():
    days = pd.date_range("2024-01-01", "2024-05-31")
    frame = panel(("BTC", "ETH"), days)
    assert pt.data_check(frame, calendar="NYSE")["findings"] == []
    report = pt.data_check(drop(frame, "ETH", pd.Timestamp("2024-03-03")), calendar="24/7")  # a Sunday
    assert found(report) == {"Days without a bar": [("ETH", "2024-03-03")]}


def test_a_symbol_that_stops_is_good_to_know_not_wrong():
    frame = drop(panel(("AAA", "BBB", "BTC")), "BBB", *DAYS[80:])
    frame = drop(frame, "AAA", *DAYS[-4:])  # a few days behind: a late update, or another market's holiday
    report = pt.data_check(frame)
    assert found(report) == {"Prices end early": [("BBB", str(DAYS[79].date()))]} and report["wrong"] == 0
    assert {row["name"]: row["text"] for row in pt.data_check(frame, calendar="NYSE")["findings"][1]["rows"]} == {
        "AAA": f"{DAYS[-4].date()} to {DAYS[-1].date()} (4 days)"}


def test_volume():
    frame = panel()
    silent = pt.data_check(scale(frame, "BBB", 0, volume=0))
    assert [row["name"] for row in silent["findings"][0]["rows"]] == ["BBB"] and silent["wrong"] == 0
    split = scale(frame, "BBB", 60, prices=0.25).assign(V=0.0)
    none = pt.data_check(split)
    assert none["findings"] == [] and "no volume" in none["notes"][-1]


def write_csv(frame, path):
    names = {"date": "Date", "symbol": "Symbol", "O": "Open", "H": "High", "L": "Low", "C": "Close", "V": "Volume"}
    frame.reset_index().rename(columns=names)[list(names.values())].to_csv(path, index=False)


SCRIPT = """Import:
    DataSource: CSV
    CSVFile: prices.csv
{extra}
Settings:
    AccountSize: 100000
    BarSize: Daily
{settings}
Data:
    Up: C > MA(C, 5)

Strategy: Trend
    Side: Long
    EntrySetup: Up
    ExitRule: not Up
    QtyType: Percent
    Quantity: 20
"""


def script(tmp_path, frame, extra="", settings=""):
    write_csv(frame, tmp_path / "prices.csv")
    path = tmp_path / "trend.rts"
    path.write_text(SCRIPT.format(extra=extra, settings=settings))
    return path


def test_a_script_brings_its_calendar_and_delisting_dates(tmp_path):
    frame = drop(drop(panel(), "BBB", *DAYS[80:]), "CCC", DAYS[30])
    plain = pt.data_check(script(tmp_path, frame))
    assert found(plain) == {"Prices end early": [("BBB", str(DAYS[79].date()))]}
    (tmp_path / "ends.csv").write_text(f"Symbol,DelistDate\nBBB,{DAYS[79].date()}\n")
    told = pt.data_check(script(tmp_path, frame, extra="    SymInfoFile: ends.csv\n", settings="    Calendar: NYSE\n"))
    assert found(told) == {"Days without a bar": [("CCC", str(DAYS[30].date()))]}


def test_a_test_says_one_line_and_changes_nothing(tmp_path, monkeypatch):
    path = script(tmp_path, scale(scale(panel(), "BBB", 60, prices=0.25, volume=4), "CCC", 50, 51, prices=10))
    run = lambda: pt.run_rts(path, trial_log=False, engine_options={"core": "rust_only"})
    first = run()
    lines = [note for note in first.notes if "look wrong" in note]
    assert lines == ["The prices of 2 symbols look wrong (BBB, CCC). The data check shows them."]
    monkeypatch.setattr(data_quality, "NOTE_BARS", 10)
    quiet = run()
    assert not [note for note in quiet.notes if "look wrong" in note]
    pd.testing.assert_series_equal(pd.Series(first.results[0]["equity_curve"]), pd.Series(quiet.results[0]["equity_curve"]))


def test_only_a_test_someone_starts_looks_at_the_prices(tmp_path, monkeypatch):
    from photontest import rts_variants
    from photontest.research.rts_walk_forward import walk_forward_script

    looks = []
    monkeypatch.setattr(data_quality, "prices_note", lambda frame: looks.append(len(frame)))
    path = script(tmp_path, panel())
    path.write_text(path.read_text().replace("Data:\n", "Parameters:\n    Len: From 5 to 10 Step 5 Def 5\n\nData:\n").replace("MA(C, 5)", "MA(C, Len)"))
    core = {"engine_options": {"core": "rust_only"}}
    walk_forward_script(path, {"Len": [5, 10]}, first_oos="2024-04-01", oos_months=1, min_is_years=0.1, trial_log=False, **core)
    pt.robust(path, copies=2, workers=1, trial_log=False, **core)
    alone = rts_variants.run_variant({"variant_id": "a", "path": str(path), "execution_text": path.read_text(), **core})
    assert alone["status"] == "completed"  # one of a sweep whose runs cannot share their prices
    pt.run_rts(path, mode="optimize", trial_log=False, **core)
    assert looks == []
    pt.run_rts(path, trial_log=False, **core)
    assert len(looks) == 1


def test_the_command_prints_the_same_report(tmp_path, capsys):
    path = script(tmp_path, scale(panel(), "BBB", 60, prices=0.25, volume=4))
    assert main(["data", "check", str(path), "--calendar", "NYSE", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(json.dumps(pt.data_check(path, calendar="NYSE")))
    assert main(["data", "check", str(tmp_path / "prices.csv")]) == 0
    printed = capsys.readouterr().out
    assert "A new price level overnight: 1 symbol\n" in printed and "Name it: --calendar NYSE." in printed
    assert main(["-test", str(path), "--core", "rust_only", "--no-trial-log"]) == 0
    assert "info: The prices of 1 symbol look wrong (BBB). photontest data check SCRIPT shows them." in capsys.readouterr().out
    assert main(["data", "check", str(tmp_path / "none.csv")]) == 2


@pytest.mark.parametrize("names", ["date,symbol,open,high,low,close,volume", "Date,Symbol,Open,High,Low,Close,Volume",
                                   "Date,Time,Symbol,Open,High,Low,Close,Volume"])
def test_a_file_a_run_would_refuse_is_still_read(tmp_path, names):
    clock = "10:00," if "Time" in names else ""
    path = tmp_path / "prices.csv"
    path.write_text("\n".join([names, f"2024-01-02,{clock}AAA,10,11,9,10,5", f"2024-01-03,{clock}AAA,10,8,9,10,5"]))
    assert "the high is below the low" in pt.data_check(path)["findings"][0]["rows"][0]["text"]


def test_a_run_that_only_warns_reads_a_lower_case_file(tmp_path):
    from photontest.app_services.adapters.photontest_adapter import load_data
    from photontest.app_services.domain.models import RunSpec

    path = tmp_path / "prices.csv"
    path.write_text("date,symbol,open,high,low,close,volume\n2024-01-02,AAA,10,8,9,10,5\n")
    spec = lambda mode: RunSpec("x", str(path), "1900-01-01", "2100-01-01", engine_options={"data_validation_mode": mode})
    with pytest.raises(ValueError, match="violates OHLC invariants"):
        load_data(spec("strict"))
    with pytest.warns(UserWarning, match="violates OHLC invariants"):
        assert len(load_data(spec("warn"))) == 1


def test_what_is_not_a_price_table_is_said(tmp_path):
    with pytest.raises(ValueError, match="There is no High, Low in the frame"):
        pt.data_check(panel()[["O", "C"]])
    with pytest.raises(ValueError, match="There is no date, symbol in the frame"):
        pt.data_check(panel().reset_index(drop=True))
    with pytest.raises(ValueError, match="no prices"):
        pt.data_check(panel().iloc[:0])
