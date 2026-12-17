import numpy as np
import pandas as pd
import pytest

import photontest.data_value_files as dvf


def _read(path, *, general=False, monkeypatch=None):
    dvf._PARSED.clear()
    if general:
        monkeypatch.setattr(dvf, "_read_clean_value_file", lambda *_: None)
    frame = dvf.read_data_value_file(path)
    dvf._PARSED.clear()
    if general:
        monkeypatch.undo()
    return frame


@pytest.mark.parametrize("text, intraday", [
    ("Date,Symbol,a,b\n2024-01-01,AAA,1.5,\n2024-01-01,BBB,,2\n2024-01-02,AAA,3,4\n2024-01-02,AAA,5,\n", False),
    ("Date,Time,Symbol,a\n2024-01-01,10:00,AAA,1\n2024-01-01,11:00,BBB,2.25\n2024-01-01,11:00,BBB,\n"
     "2024-01-01,12:00,AAA,3\n", True),
])
def test_threaded_read_matches_the_general_reader(tmp_path, monkeypatch, text, intraday):
    path = tmp_path / "values.csv"
    path.write_text(text)
    fast, general = _read(path), _read(path, general=True, monkeypatch=monkeypatch)
    assert isinstance(fast["Symbol"].dtype, pd.CategoricalDtype)
    assert fast["Symbol"].astype(str).tolist() == general["Symbol"].tolist()
    pd.testing.assert_series_equal(fast["Date"], general["Date"])
    dates = pd.DatetimeIndex(sorted(general["Date"].unique()))
    valid = np.ones((len(dates), 2), dtype=bool)
    for field in [name for name in general.columns if name not in {"Date", "Time", "Symbol"}]:
        pd.testing.assert_series_equal(fast[field], general[field])
        np.testing.assert_array_equal(
            dvf.align_data_value_file(fast, field, dates, ["AAA", "BBB"], valid, intraday=intraday),
            dvf.align_data_value_file(general, field, dates, ["AAA", "BBB"], valid, intraday=intraday))


@pytest.mark.parametrize("cell", ["nan", "text", " ", "0x10"])
def test_unusual_number_cells_keep_the_general_reader_rules(tmp_path, monkeypatch, cell):
    path = tmp_path / "values.csv"
    path.write_text(f"Date,Symbol,a\n2024-01-01,AAA,1\n2024-01-02,AAA,{cell}\n")
    def outcome(general):
        try:
            return _read(path, general=general, monkeypatch=monkeypatch)["a"].tolist()
        except ValueError as exc:
            return str(exc)
    fast, general = outcome(False), outcome(True)
    assert fast == general or (np.isnan(fast[1]) and np.isnan(general[1]) and fast[0] == general[0])
