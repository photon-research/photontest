"""RTS ``Offsets:`` sections and ``--offset`` (photontest.rts_offsets), on a local 5-minute CSV and the Rust core."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.realtest_execution import run_rts
from photontest.rts_check import RtsRefusal
from photontest.rts_import import parse_rts_text

RUST = {"core": "rust_only"}


@pytest.fixture(autouse=True)
def _no_user_default_data(monkeypatch, tmp_path):
    monkeypatch.delenv("PHOTONTEST_DEFAULT_DATA", raising=False)
    monkeypatch.setenv("PHOTONTEST_GUI_SETTINGS_PATH", str(tmp_path / "settings" / "settings.json"))


def write_bars(folder, days=6, symbols=("AAA", "BBB"), stamp_shift="0min", funding="funding_rate"):
    """5-minute bars stamped at their close (BarTimes End), with a funding rate at 00/08/16 UTC. ``stamp_shift``
    moves every stamp (``-5min`` stamps the same bars at their start); ``funding`` is the funding column's header."""
    rng = np.random.default_rng(3)
    closes = pd.date_range("2024-01-01", periods=288 * days, freq="5min")
    stamps = closes + pd.Timedelta(stamp_shift)
    frames = []
    for symbol in symbols:
        price = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, len(stamps))))
        frames.append(pd.DataFrame({
            "Date": stamps.strftime("%Y-%m-%d"), "Time": stamps.strftime("%H:%M"), "Symbol": symbol,
            "Open": price, "High": price * 1.001, "Low": price * 0.999, "Close": price * 1.0005, "Volume": 1000.0,
            funding: np.where((closes.hour % 8 == 0) & (closes.minute == 0), 0.0005, 0.0)}))
    pd.concat(frames).to_csv(folder / "bars.csv", index=False)


def script(bar="Hourly", length=24, offsets="", extra_settings="", body="", import_bar="5m"):
    return f"""Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date, Time, Symbol, Open, High, Low, Close, Volume, funding_rate
    BarSize: {import_bar}
    ImportMode: Full

Settings:
    BarSize: {bar}
    AccountSize: 100000
    StartDate: Earliest
    EndDate: Latest
{extra_settings}
Parameters:
    Len: {length}
{body}
Strategy: t
    Side: Long
    EntrySetup: C > MA(C, Len)
    ExitRule: BarsHeld >= 3
    Quantity: 40
    QtyType: Percent
    MaxPositions: 2
{offsets}"""


HOURLY_SET = """
Offsets:
    m50: Len = 6, Weight = 0.4
    m20: Weight = 0.6
"""


def write(folder, text, name="book.rts", days=6):
    write_bars(folder, days=days)
    path = folder / name
    path.write_text(text)
    return path


def children(result):
    book = result.results[0]
    return book["offsets"] + ([book["compare"]] if book["compare"] else [])


# -- parser ---------------------------------------------------------------------------------------------------


def test_parser_reads_the_section():
    parsed = parse_rts_text(script(offsets="""
Offsets:
    Rebalance: None
    Compare: m10
    m50: Len = 6, Weight = 0.25
    m20: len = 3.5, Weight = 0.75
"""))
    section = parsed.offsets
    assert section.rebalance == "none" and section.compare == -10
    assert [(m.offset, m.name, m.params, m.weight) for m in section.members] == [
        (-50, "m50", {"Len": 6}, 0.25), (-20, "m20", {"Len": 3.5}, 0.75)]
    assert not [note for note in parsed.source_notes if note.level == "error"]
    assert parse_rts_text(script()).offsets is None
    defaults = parse_rts_text(script(offsets="Offsets:\n    m20:\n")).offsets
    assert (defaults.rebalance, defaults.compare, defaults.members[0].params) == ("continuous", 0, {})
    assert parse_rts_text(script(offsets="Offsets:\n    Compare: None\n    m20:\n")).offsets.compare is None


@pytest.mark.parametrize("lines,message", [
    ("m20: Len = 3\n    m20: Len = 4", "listed twice"),
    ("m20: Lenn = 3", "not a Parameters name"),
    ("m20: Len = fast", "needs a number"),
    ("m20: Len = 3, Weight = 0.5\n    m40: Len = 4", "every offset or to none"),
    ("m20: Weight = 0.5\n    m40: Weight = 0.4", "add up to 0.9"),
    # the combiner's tolerance: a sum the combiner would refuse is refused when the script is read
    ("m20: Weight = 0.5\n    m40: Weight = 0.5000000005", "add up to 1.0000000005"),
    ("m22: Len = 3", "multiple of 5"),
    ("x20: Len = 3", "not an offset"),
    ("Rebalance: Weekly\n    m20:", "Continuous or None"),
])
def test_parser_refusals(lines, message):
    parsed = parse_rts_text(script(offsets=f"\nOffsets:\n    {lines}\n"))
    errors = [note.message for note in parsed.source_notes if note.level == "error"]
    assert any(message in error for error in errors), errors


def test_offsets_with_a_value_is_a_parameters_name_as_before():
    text = script(body="").replace("    Len: 24\n", "    Len: 24\nOffsets: 2\n").replace(
        "EntrySetup: C > MA(C, Len)", "EntrySetup: C > MA(C, Len + Offsets)")
    parsed = parse_rts_text(text)
    assert parsed.offsets is None and parsed.parameters["Offsets"] == "2"
    assert not [note for note in parsed.source_notes if note.level == "error"]


def test_an_offset_cannot_change_an_ensemble_axis():
    text = script(offsets="\nOffsets:\n    m20: Pick = 3\n").replace(
        "    Len: 24\n", "    Len: 24\n    Pick: 1, 2\n").replace("    Side: Long\n", "    Ensemble: Pick\n    Side: Long\n")
    errors = [note.message for note in parse_rts_text(text).source_notes if note.level == "error"]
    assert any("Ensemble axis" in error for error in errors), errors


# -- runs -----------------------------------------------------------------------------------------------------


def test_hourly_set_unequal_weights_override_and_compare(tmp_path):
    path = write(tmp_path, script(offsets=HOURLY_SET))
    result = run_rts(path, engine_options=RUST)
    book = result.results[0]
    assert result.core_path == "rust"
    for entry in children(result):
        assert all(row["core_path"] == "rust" for row in entry["rts_results"])
    assert [row["strategy_name"] for row in result.results] == ["PORTFOLIO", "m50", "m20", "m00"]
    first, second = book["offsets"]
    # unequal weights: each child traded its own share of the account
    assert first["result"]["initial_capital"] == pytest.approx(40000.0)
    assert second["result"]["initial_capital"] == pytest.approx(60000.0)
    assert book["compare"]["result"]["initial_capital"] == pytest.approx(100000.0)
    assert {t.strftime("%M") for t in first["result"]["bar_dates"]} == {"10"}
    assert {t.strftime("%M") for t in second["result"]["bar_dates"]} == {"40"}
    assert {t.strftime("%M") for t in book["compare"]["result"]["bar_dates"]} == {"00"}
    assert {t.strftime("%M") for t in book["bar_dates"]} == {"10", "40"}
    assert first["rts_results"][0]["bar_offset_minutes"] == -50
    assert book["bar_offset_minutes"] == [-50, -20] and book["offset_weights"] == [0.4, 0.6]
    assert book["equity_curve"][0] == pytest.approx(100000.0)
    assert {trade["offset"] for trade in book["trades"]} == {-50, -20}
    assert book["offset_set"]["compare"]["offset"] == 0
    # percent sizing on a smaller account: smaller trades
    assert (np.mean([t["shares"] * t["entry_price"] for t in first["result"]["trades"]])
            < np.mean([t["shares"] * t["entry_price"] for t in second["result"]["trades"]]))
    # the m50 override (Len = 6) is in its trades: m50 as written (Len = 24) trades differently
    plain = write(tmp_path, script(offsets=HOURLY_SET.replace("Len = 6, ", "")), name="plain.rts")
    as_written = run_rts(plain, engine_options=RUST, offset="m50").results[0]
    assert [t["entry_date"] for t in as_written["trades"]] != [t["entry_date"] for t in first["result"]["trades"]]


def test_an_offset_in_the_set_equals_the_same_offset_alone(tmp_path):
    path = write(tmp_path, script(offsets=HOURLY_SET))
    in_set = run_rts(path, engine_options=RUST).results[0]["offsets"][0]["rts_results"]
    alone = run_rts(path, engine_options=RUST, offset="m50")
    assert alone.core_path == "rust"
    assert alone.results[0]["initial_capital"] == pytest.approx(40000.0)
    assert len(alone.results) == len(in_set)
    for a, b in zip(alone.results, in_set):
        np.testing.assert_array_equal(a["equity_curve"], b["equity_curve"])
        assert a["trades"] == b["trades"]


def test_daily_set_with_funding_none_rebalance_and_no_compare(tmp_path):
    path = write(tmp_path, script(bar="Daily", length=3, extra_settings="    Funding: FundingFee\n", offsets="""
Offsets:
    Rebalance: None
    Compare: None
    m20:
    m40:
"""), days=24)
    result = run_rts(path, engine_options=RUST)
    book = result.results[0]
    assert result.core_path == "rust" and book["compare"] is None
    assert book["rebalance"] == "none" and book["offset_weights"] == [0.5, 0.5]
    first, second = book["offsets"]
    assert {t.strftime("%H:%M") for t in first["result"]["bar_dates"]} == {"23:40"}
    assert {t.strftime("%H:%M") for t in second["result"]["bar_dates"]} == {"23:20"}
    funding = [trade.get("funding_accrual", 0.0) for trade in book["trades"]]
    assert any(abs(value) > 0 for value in funding)
    assert len(book["trades"]) == len(first["result"]["trades"]) + len(second["result"]["trades"])


def test_offset_alone_on_a_script_without_offsets(tmp_path):
    path = write(tmp_path, script())
    result = run_rts(path, engine_options=RUST, offset="m30")
    row = result.results[0]
    assert result.core_path == "rust" and row["initial_capital"] == pytest.approx(100000.0)
    assert {t.strftime("%M") for t in row["bar_dates"]} == {"30"}
    assert row["bar_offset_minutes"] == -30


@pytest.mark.parametrize("change,message", [
    (dict(bar="Hourly", import_bar="Hourly"), "BarSize: 5m or 10m"),
    (dict(bar="5m"), "Daily or Hourly"),
    (dict(extra_settings="    Calendar: NYSE\n"), "Calendar"),
    (dict(body="\nData:\n    BarSize: Daily\n    DayUp: C > C[1]\n"), "second clock"),
    (dict(body="\nLibrary:\n    Dd: Extern(~Daily, C)\n"), "second clock"),
])
def test_v1_refusals(tmp_path, change, message):
    path = write(tmp_path, script(offsets=HOURLY_SET, **change))
    with pytest.raises(RtsRefusal, match=message):
        run_rts(path, engine_options=RUST)


def test_v1_refusals_of_files_modes_and_holdout(tmp_path):
    path = write(tmp_path, script(offsets=HOURLY_SET))
    with pytest.raises(RtsRefusal, match="Test mode only"):
        run_rts(path, mode="optimize", engine_options=RUST)
    with pytest.raises(RtsRefusal, match="holdout"):
        run_rts(path, engine_options=RUST, trial_log=tmp_path / "trials.json")
    with pytest.raises(RtsRefusal, match="hourly offsets are m00 to m55"):
        run_rts(path, engine_options=RUST, offset="m90")
    (tmp_path / "values.csv").write_text("Date,Symbol,Field,Value\n2024-01-01,AAA,x,1\n")
    files = write(tmp_path, script(offsets=HOURLY_SET) + "\nDataValueFile: values.csv\n", name="files.rts")
    with pytest.raises(RtsRefusal, match="DataValueFile"):
        run_rts(files, engine_options=RUST)
    sessions = write(tmp_path, script(offsets=HOURLY_SET) + "\nSessions:\n    Day: 00:00-23:59\n", name="s.rts")
    with pytest.raises(RtsRefusal, match="Sessions"):
        run_rts(sessions, engine_options=RUST)


def test_the_import_bar_size_must_match_the_fine_bars(tmp_path):
    # 5-minute bars under an Import that says 10m: the fold refuses instead of folding with the wrong count
    path = write(tmp_path, script(offsets=HOURLY_SET, import_bar="10m"))
    with pytest.raises(RtsRefusal, match="not the declared 10 minutes"):
        run_rts(path, engine_options=RUST)


def test_dollar_allocation_sizes_from_the_child_account(tmp_path):
    # Allocation: 10000 of the m50 child's 40000 account (AccountSize 100000 x Weight 0.4), Quantity 100 Percent:
    # positions of about 10000, not 10000 / 100000 of the child account (4000)
    text = script(offsets=HOURLY_SET).replace("    Quantity: 40\n", "    Quantity: 100\n    Allocation: 10000\n")
    text = text.replace("MaxPositions: 2", "MaxPositions: 1")
    path = write(tmp_path, text)
    in_set = run_rts(path, engine_options=RUST).results[0]["offsets"][0]["result"]
    alone = run_rts(path, engine_options=RUST, offset="m50").results[0]
    for row in (in_set, alone):
        assert row["initial_capital"] == pytest.approx(40000.0)
        first = row["trades"][0]
        assert first["shares"] * first["entry_price"] == pytest.approx(10000.0, rel=0.03)


def test_the_bar_label_override_folds_start_stamped_bars_as_the_loader_reads_them(tmp_path):
    # the same bars stamped at their start, no Import BarTimes, engine_options bar_label="start": the folded bars
    # (and so the run) equal those of the end-stamped file
    end_dir, start_dir = tmp_path / "end", tmp_path / "start"
    end_dir.mkdir(), start_dir.mkdir()
    text = script(offsets=HOURLY_SET)
    write(end_dir, text)
    start = start_dir / "book.rts"
    start.write_text(text)
    write_bars(start_dir, stamp_shift="-5min")
    expected = run_rts(end_dir / "book.rts", engine_options=RUST).results[0]
    got = run_rts(start, engine_options={**RUST, "bar_label": "start"}).results[0]
    for a, b in zip(got["offsets"], expected["offsets"]):
        assert list(a["result"]["bar_dates"]) == list(b["result"]["bar_dates"])
        np.testing.assert_allclose(a["result"]["equity_curve"], b["result"]["equity_curve"])


def test_save_exports_are_refused_in_offset_runs(tmp_path):
    path = write(tmp_path, script(offsets=HOURLY_SET, extra_settings="    SaveTradesAs: rt_trades.csv\n"))
    with pytest.raises(RtsRefusal, match="Save\\*As exports"):
        run_rts(path, engine_options=RUST)
    with pytest.raises(RtsRefusal, match="SaveTradesAs"):
        run_rts(path, engine_options=RUST, offset="m20")
    assert not (tmp_path / "rt_trades.csv").exists()


def test_a_parent_child_second_clock_is_refused(tmp_path):
    write_bars(tmp_path)
    (tmp_path / "daily.csv").write_text("Date,Symbol,Open,High,Low,Close,Volume\n2024-01-02,AAA,1,1,1,1,1\n")
    text = script(offsets=HOURLY_SET).replace("""Import:
    DataSource: CSV
""", """Import:
    DataSource: CSV {"daily"}
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    CSVFile: daily.csv
    BarSize: Daily
    DataSource: CSV
    Parent: "DAILY"
""")
    path = tmp_path / "book.rts"
    path.write_text(text)
    with pytest.raises(RtsRefusal, match="second clock"):
        run_rts(path, engine_options=RUST)


@pytest.mark.parametrize("header", ["Funding_Rate", "funding", "FUNDING_RATE"])
def test_a_funding_column_in_any_case_with_csv_fields_auto(tmp_path, header):
    text = script(bar="Daily", length=3, extra_settings="    Funding: FundingFee\n",
                  offsets="\nOffsets:\n    Compare: None\n    m20:\n")
    text = text.replace("CSVFields: Date, Time, Symbol, Open, High, Low, Close, Volume, funding_rate", "CSVFields: Auto")
    path = tmp_path / "book.rts"
    path.write_text(text)
    write_bars(tmp_path, days=12, funding=header)
    book = run_rts(path, engine_options=RUST).results[0]
    assert any(abs(trade.get("funding_accrual", 0.0)) > 0 for trade in book["trades"])


def test_a_commented_offsets_header_after_notes_still_parses(tmp_path):
    text = script(offsets="") + "\nNotes:\n    Book notes\nOffsets: // shifted book\n    m50: Weight = 0.4\n    m20: Weight = 0.6\n"
    parsed = parse_rts_text(text)
    assert [member.offset for member in parsed.offsets.members] == [-50, -20]
