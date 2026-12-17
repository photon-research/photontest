from __future__ import annotations

import numpy as np
import pandas as pd

import photontest.data_value_files as dvf


def _old_numeric_column(values: pd.Series, name: str) -> pd.Series:
    empty = values.map(dvf._is_empty)
    converted = pd.to_numeric(values.mask(empty, np.nan), errors="coerce")
    bad = (~empty) & converted.isna()
    if bool(bad.any()):
        row = int(np.flatnonzero(bad.to_numpy())[0]) + 2
        raise ValueError(f"DataValueFile field {name!r} has non-numeric value at CSV row {row}")
    return converted.astype(np.float64)


def test_csv_numeric_mask_matches_old_string_semantics_without_cell_helper(
    tmp_path, monkeypatch,
) -> None:
    tokens = pd.Series(["", "  \t", "\u00a0", "\u2003", "\x1c\x1d\x1e\x1f", "\u202f\u3000", "1", "-2.5"], dtype=str)
    expected_empty = tokens.map(dvf._is_empty)
    expected = _old_numeric_column(tokens, "Value")
    actual_empty = tokens.eq("") | tokens.str.isspace()
    converted = pd.to_numeric(tokens.mask(actual_empty, np.nan), errors="coerce")
    np.testing.assert_array_equal(actual_empty.to_numpy(), expected_empty.to_numpy())
    pd.testing.assert_series_equal(converted.astype(np.float64), expected)

    csv_path = tmp_path / "values.csv"
    csv_path.write_text(
        "Date,Symbol,Value\n"
        "2025-01-06,AAA,\n"
        "2025-01-07,AAA,  \t\n"
        "2025-01-08,AAA,\u00a0\n"
        "2025-01-09,AAA,\u2003\n"
        "2025-01-10,AAA,1\n"
        "2025-01-11,AAA,-2.5\n",
        encoding="utf-8",
    )

    def unexpected_cell_check(value):
        raise AssertionError(f"per-cell empty check used for CSV string {value!r}")

    monkeypatch.setattr(dvf, "_is_empty", unexpected_cell_check)
    frame = dvf._read_data_value_file(csv_path)
    pd.testing.assert_series_equal(frame["Value"], pd.Series(
        [np.nan, np.nan, np.nan, np.nan, 1.0, -2.5], name="Value", dtype=np.float64
    ))


def test_numeric_column_keeps_generic_mixed_input_semantics() -> None:
    values = pd.Series([None, np.nan, pd.NA, " \t", 1, 2.5, "3", "bad"], dtype=object)
    with np.testing.assert_raises_regex(ValueError, "CSV row 9"):
        _old_numeric_column(values, "Value")
    with np.testing.assert_raises_regex(ValueError, "CSV row 9"):
        dvf._numeric_column(values, "Value")


def test_numeric_column_generic_values_match_old_conversion() -> None:
    values = pd.Series([None, np.nan, pd.NA, " \t", 1, 2.5, "3"], dtype=object)
    pd.testing.assert_series_equal(dvf._numeric_column(values, "Value"), _old_numeric_column(values, "Value"))


def test_csv_numeric_column_preserves_invalid_string_error_row() -> None:
    values = pd.Series(["1", "not numeric"], dtype=str)
    with np.testing.assert_raises_regex(ValueError, "CSV row 3"):
        _old_numeric_column(values, "Value")
    with np.testing.assert_raises_regex(ValueError, "CSV row 3"):
        dvf._numeric_csv_column(values, "Value")


def test_alignment_keeps_generic_numeric_and_mixed_value_path() -> None:
    dates = pd.date_range("2025-01-06", periods=3, freq="D")
    raw = pd.DataFrame({
        "Date": dates,
        "Symbol": ["AAA"] * 3,
        "Value": pd.Series([1, " \t", 3.5], dtype=object),
    })
    expected_values = _old_numeric_column(raw["Value"].astype(object), "Value")
    expected = np.full((3, 1), np.nan, dtype=np.float64)
    expected[:, 0] = expected_values.to_numpy()
    actual = dvf.align_data_value_file(
        raw, "Value", dates, ["AAA"], np.ones((3, 1), dtype=bool)
    )
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.float64
