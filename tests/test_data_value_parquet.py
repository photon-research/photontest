"""A parquet DataValueFile in the CSV's long layout reads and aligns exactly like the CSV."""
from __future__ import annotations

import sys
from io import StringIO

import numpy as np
import pandas as pd
import pytest

import photontest.data_value_files as dvf


TEXTS = [
    ("Date,Symbol,a,b\n2024-01-01,AAA,1.5,\n2024-01-01,BBB,,2\n2024-01-02,AAA,3,4\n2024-01-02,AAA,5,\n", False),
    ("Date,Time,Symbol,a\n2024-01-01,10:00,AAA,1\n2024-01-01,11:00,BBB,2.25\n2024-01-01,11:00,BBB,\n"
     "2024-01-01,12:00,AAA,3\n", True),
]


def _read(path):
    dvf._PARSED.clear()
    try:
        return dvf.read_data_value_file(path)
    finally:
        dvf._PARSED.clear()


def _write(frame, path):
    pytest.importorskip("pyarrow")
    frame.to_parquet(path, engine="pyarrow")
    return path


def _labels(text):
    return [name for name in text.split("\n", 1)[0].split(",") if name in {"Date", "Time", "Symbol"}]


def _parquet_variant(text, variant):
    frame = pd.read_csv(StringIO(text), dtype={"Date": str, "Time": str, "Symbol": str})
    if variant != "text":
        frame["Date"] = pd.to_datetime(frame["Date"])
    if variant == "typed":
        frame["Date"] = frame["Date"].dt.date
        if "Time" in frame:
            frame["Time"] = pd.to_datetime(frame["Time"], format="%H:%M").dt.time
        frame["Symbol"] = frame["Symbol"].astype("category")
    if variant == "multiindex":
        frame = frame.set_index(_labels(text))
    return frame


@pytest.mark.parametrize("variant", ["text", "datetime", "typed", "multiindex"])
@pytest.mark.parametrize("text, intraday", TEXTS)
def test_parquet_read_and_alignment_equal_the_csv(tmp_path, text, intraday, variant):
    csv_path = tmp_path / "values.csv"
    csv_path.write_text(text)
    parquet = _read(_write(_parquet_variant(text, variant), tmp_path / "values.parquet"))
    csv = _read(csv_path)
    assert list(parquet.columns) == list(csv.columns)
    assert parquet.attrs["has_time"] == csv.attrs["has_time"]
    assert parquet["Symbol"].astype(str).tolist() == csv["Symbol"].astype(str).tolist()
    pd.testing.assert_series_equal(parquet["Date"], csv["Date"])
    dates = pd.DatetimeIndex(sorted(csv["Date"].unique()))
    valid = np.ones((len(dates), 2), dtype=bool)
    for field in [name for name in csv.columns if name not in {"Date", "Time", "Symbol"}]:
        pd.testing.assert_series_equal(parquet[field], csv[field])
        np.testing.assert_array_equal(
            dvf.align_data_value_file(parquet, field, dates, ["AAA", "BBB"], valid, intraday=intraday),
            dvf.align_data_value_file(csv, field, dates, ["AAA", "BBB"], valid, intraday=intraday))


def test_the_pq_suffix_and_integer_fields_are_read_as_parquet(tmp_path):
    frame = pd.DataFrame({"Date": ["2024-01-02"], "Symbol": ["AAA"], "Score": [3]})
    raw = _read(_write(frame, tmp_path / "values.PQ"))
    assert raw["Score"].dtype == np.float64 and raw["Score"].tolist() == [3.0]


def _frame(**columns):
    base = {"Date": ["2024-01-01", "2024-01-02"], "Symbol": ["AAA", "AAA"], "a": [1.0, 2.0]}
    return pd.DataFrame({**base, **columns})


@pytest.mark.parametrize("frame, csv_text, match", [
    (_frame()[["Symbol", "Date", "a"]], "Symbol,Date,a\nAAA,2024-01-01,1\n", "must begin with Date,Symbol"),
    (_frame(Date=pd.to_datetime(["2024-01-01 00:00", "2024-01-02 16:00"])), "Date,Symbol,a\n2024-01-02 16:00,AAA,1\n",
     "timed Date values are refused"),
    (_frame(Date=["2024-01-01", "2024-01-02 16:00"]), "Date,Symbol,a\n2024-01-02 16:00,AAA,1\n",
     "timed Date values are refused"),
    (_frame(a=["1.5", "nope"]), "Date,Symbol,a\n2024-01-01,AAA,nope\n", "field 'a'"),
    (_frame(a=[True, False]), "Date,Symbol,a\n2024-01-01,AAA,true\n", "field 'a'"),
    (_frame(Symbol=["AAA", None]), "Date,Symbol,a\n2024-01-01,AAA,1\n2024-01-02,,2\n",
     "Symbol is empty at parquet row 2"),
    (_frame(Symbol=["AAA", " "]), "Date,Symbol,a\n2024-01-01,AAA,1\n2024-01-02, ,2\n",
     "Symbol is empty at parquet row 2"),
    (_frame(Date=pd.to_datetime(["2024-01-01", None])), "Date,Symbol,a\n2024-01-01,AAA,1\n,AAA,2\n",
     "Date is empty at parquet row 2"),
    (_frame(Date=pd.to_datetime(["2024-01-01", "2024-01-02"]).tz_localize("UTC")), None, "naive local wall times"),
])
def test_parquet_refusals_match_the_csv_refusals(tmp_path, frame, csv_text, match):
    path = _write(frame, tmp_path / "bad.parquet")
    with pytest.raises(ValueError, match=match):
        _read(path)
    if csv_text is not None:
        (tmp_path / "bad.csv").write_text(csv_text)
        with pytest.raises(ValueError):
            _read(tmp_path / "bad.csv")


def test_missing_pyarrow_names_the_install_command(tmp_path, monkeypatch):
    path = tmp_path / "values.parquet"
    path.write_bytes(b"PAR1")
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    with pytest.raises(ValueError, match=r"pip install 'photontest\[parquet\]'"):
        _read(path)


def test_a_broken_parquet_file_is_a_value_error(tmp_path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "values.parquet"
    path.write_bytes(b"not a parquet file")
    with pytest.raises(ValueError, match="cannot read DataValueFile parquet"):
        _read(path)


def test_rust_dvf_node_gives_identical_columns_for_parquet(tmp_path):
    from photontest.engine.rust.lower import Node, Program
    from photontest.engine.rust.spec import prepare_static_inputs

    text = ("Date,Symbol,Score\n2023-12-31,ZZZ,2\n2024-01-02,AAA,8\n"
            "2024-01-02,AAA,9\n2024-01-02,AAA,\n2024-01-03,ZZZ,4\n")
    (tmp_path / "values.csv").write_text(text)
    _write(pd.read_csv(StringIO(text)), tmp_path / "values.parquet")
    dates = pd.date_range("2024-01-01", periods=4)
    valid = np.array([[True, False], [False, True], [True, True], [True, True]])
    columns = {}
    for name in ["values.csv", "values.parquet"]:
        program = Program(nodes=[Node("dvf", (), (str(tmp_path / name), "#DataValueFile #DVFAlign #DVFFill", "score"))])
        columns[name] = prepare_static_inputs(program, dates, ["ZZZ", "AAA"], valid, base_timeframe="1d")[0]
    np.testing.assert_array_equal(columns["values.parquet"], columns["values.csv"])
    np.testing.assert_array_equal(columns["values.parquet"][0], [2., np.nan, 4., 4.])


def test_rts_import_of_a_parquet_value_file_does_not_crash(tmp_path):
    from photontest.rts_import import import_rts

    # Thirty dates make the file's first bytes invalid UTF-8, which a CSV header read cannot decode.
    days = pd.date_range("2023-12-04", periods=30).strftime("%Y-%m-%d")
    _write(pd.DataFrame({"Date": days, "Symbol": "AAA", "Tick": 0.01, "DelistDate": 20240103}),
           tmp_path / "specs.parquet")
    (tmp_path / "prices.csv").write_text(
        "Date,Symbol,Open,High,Low,Close,Volume\n"
        "2024-01-02,AAA,10,11,9,10,100\n"
        "2024-01-03,AAA,10,11,9,10,100\n"
    )
    source = tmp_path / "case.rts"
    source.write_text(
        "Import:\n    DataSource: CSV\n"
        "    CSVFields: Date,Symbol,Open,High,Low,Close,Volume\n"
        "    CSVFile: prices.csv\n"
        "\nSettings:\n    StartDate: 2024-01-02\n    EndDate: 2024-01-03\n"
        "\nData:\n    DataValueFile: specs.parquet\n    Tick: #DataValueFile #DVFFill\n"
        "\nStrategy: S\n    EntrySetup: C > 0\n    ExitRule: 0\n"
    )
    cfg, notes = import_rts(source)
    assert not [note for note in notes if note.level == "error"]
    assert cfg["data_definitions"]["Tick"]["value_file"] == str(tmp_path / "specs.parquet")


@pytest.mark.parametrize("core", ["python", "rust_only"])
@pytest.mark.parametrize("metadata", [
    {"DelistDate": pd.Timestamp("2024-01-03")},
    {"DelistDate": "2024-01-03", "Currency": "USD", "PointValue": 1},
    {"delist_date": pd.Timestamp("2024-01-03").date()},
])
def test_a_parquet_value_file_with_delisting_metadata_imports_and_runs(tmp_path, core, metadata):
    from photontest.realtest_execution import run_rts
    from photontest.rts_import import import_rts

    _write(pd.DataFrame({"Date": [pd.Timestamp("2024-01-02")], "Symbol": ["AAA"], "Tick": [0.01],
                         **{name: [value] for name, value in metadata.items()}}), tmp_path / "specs.parquet")
    (tmp_path / "prices.csv").write_text(
        "Date,Symbol,Open,High,Low,Close,Volume\n"
        "2024-01-02,AAA,10,11,9,10,100\n"
        "2024-01-03,AAA,10,11,9,10,100\n")
    source = tmp_path / "case.rts"
    source.write_text(
        "Import:\n    DataSource: CSV\n    CSVFields: Date,Symbol,Open,High,Low,Close,Volume\n"
        "    CSVFile: prices.csv\n"
        "\nSettings:\n    StartDate: 2024-01-02\n    EndDate: 2024-01-03\n"
        "\nData:\n    DataValueFile: specs.parquet\n    Tick: #DataValueFile #DVFFill\n"
        "\nStrategy: S\n    EntrySetup: Tick > 0\n    ExitRule: 0\n")
    cfg, notes = import_rts(source)
    assert not [note for note in notes if note.level == "error"]
    assert cfg["engine_options"]["instrument_metadata_by_symbol"]["AAA"]["delist_date"] == "2024-01-03"
    dvf._PARSED.clear()
    result = run_rts(source, engine_options={"core": core})
    assert result.core_path == ("rust" if core == "rust_only" else "python"), result.core_fallback
    assert len(result.results[0]["trades"]) == 1


def test_a_parquet_value_file_reads_a_number_delisting_column_as_a_field_like_the_csv(tmp_path):
    frame = pd.DataFrame({"Date": ["2024-01-02"], "Symbol": ["AAA"], "Tick": [0.01], "DelistDate": [20240103]})
    (tmp_path / "specs.csv").write_text("Date,Symbol,Tick,DelistDate\n2024-01-02,AAA,0.01,20240103\n")
    parquet = _read(_write(frame, tmp_path / "specs.parquet"))
    csv = _read(tmp_path / "specs.csv")
    assert list(parquet.columns) == list(csv.columns)
    pd.testing.assert_series_equal(parquet["DelistDate"], csv["DelistDate"])


def test_a_parquet_text_field_that_is_not_delisting_metadata_is_still_refused(tmp_path):
    frame = pd.DataFrame({"Date": ["2024-01-02"], "Symbol": ["AAA"], "Tick": [0.01], "Sector": ["Tech"]})
    with pytest.raises(ValueError, match="field 'Sector' in parquet must be a number column"):
        _read(_write(frame, tmp_path / "specs.parquet"))
