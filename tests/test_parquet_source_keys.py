"""The optimized key projection must match the original pandas computation."""
from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from photontest.app_services.adapters import photontest_adapter as adapter


def _legacy_source_keys(path):
    keys = pd.read_parquet(path, columns=["date", "symbol"])
    keys["date"] = pd.to_datetime(keys["date"])
    source_levels = pd.MultiIndex.from_frame(keys).levels
    first_dates = keys.groupby("symbol", sort=False, observed=True, dropna=False)["date"].min()
    first_index = first_dates.reset_index().set_index(["date", "symbol"]).sort_index().index
    source_symbols = list(map(str, first_index.get_level_values("symbol").unique()))
    return source_levels, source_symbols


def _assert_matches_legacy(path):
    expected_levels, expected_symbols = _legacy_source_keys(path)
    actual_levels, actual_symbols = adapter._parquet_source_keys(path)
    assert len(actual_levels) == len(expected_levels) == 2
    for actual, expected in zip(actual_levels, expected_levels):
        assert actual.equals(expected)
        assert actual.dtype == expected.dtype
        assert actual.name == expected.name
        pd.testing.assert_index_equal(actual, expected, exact=True)
    assert actual_symbols == expected_symbols


@pytest.mark.parametrize("timezone", [None, "America/New_York", "Asia/Tokyo"])
@pytest.mark.parametrize("unit", ["ns", "us"])
@pytest.mark.parametrize("symbol_dtype", ["object", "string", "string[pyarrow]", "category", "ordered"])
def test_source_keys_match_pandas(tmp_path, timezone, unit, symbol_dtype):
    # Unsorted duplicates, tied first dates, mixed/all-NaT groups, and a null group.
    dates = pd.to_datetime([
        "2025-01-03", None, "2025-01-01", "2025-01-01", None,
        "2025-01-02", "2025-01-01", "2025-01-01", None, "2025-01-01",
        "2025-01-01 00:00:00.000001", "2025-01-01 00:00:00.000000001",
    ], format="mixed").as_unit(unit)
    if timezone:
        dates = dates.tz_localize(timezone)
    symbols = ["B", "NAT_ONLY", "B", "A", "B", None, "A", "Z", None, None, "US", "NS"]
    if symbol_dtype in {"category", "ordered"}:
        symbols = pd.Categorical(symbols, categories=["UNUSED", "Z", "B", "NAT_ONLY", "A", "US", "NS"],
                                 ordered=symbol_dtype == "ordered")
    else:
        symbols = pd.Series(symbols, dtype=symbol_dtype)
    frame = pd.DataFrame({"date": dates, "symbol": symbols})
    path = tmp_path / "keys.parquet"
    frame.to_parquet(path, index=False, row_group_size=3)
    _assert_matches_legacy(path)


@pytest.mark.parametrize("case", ["empty", "all_nat", "all_null", "both_null"])
@pytest.mark.parametrize("categorical", [False, True])
def test_empty_and_missing_keys(tmp_path, case, categorical):
    symbols = [None, None] if case in {"all_null", "both_null"} else ["B", "A"]
    if categorical:
        symbols = pd.Categorical(symbols, categories=["UNUSED", "B", "A"], ordered=True)
    dates = pd.to_datetime([None, None] if case in {"all_nat", "both_null"} else ["2025-01-02", "2025-01-01"])
    frame = pd.DataFrame({"date": dates, "symbol": symbols})
    if case == "empty":
        frame = frame.iloc[:0]
    path = tmp_path / "missing.parquet"
    frame.to_parquet(path, index=False)
    _assert_matches_legacy(path)


@pytest.mark.parametrize("dictionary", [False, True])
def test_arrow_files_without_pandas_metadata(tmp_path, dictionary):
    # Each chunk has a different dictionary, as can happen across row groups.
    symbols = pa.chunked_array([pa.array(["B", None, "A"]), pa.array(["Z", "B", "A"])])
    if dictionary:
        symbols = symbols.dictionary_encode()
    dates = pa.array(pd.to_datetime(["2025-01-03", None, "2025-01-01", "2025-01-01", None, "2025-01-01"]))
    path = tmp_path / "arrow.parquet"
    pq.write_table(pa.table({"date": dates, "symbol": symbols}), path, row_group_size=3)
    _assert_matches_legacy(path)
