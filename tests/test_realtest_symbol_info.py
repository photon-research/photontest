"""Explicit SymInfo input merging; no provider-derived metadata."""
from __future__ import annotations

import pandas as pd
import pytest

from photontest.data_sources.symbol_info import (
    attach_sym_info_columns, merge_sym_info_tables, read_sym_info_files,
)


def test_merge_overrides_authored_fields_without_replacing_symbol_row():
    first = pd.DataFrame([
        {"Symbol": "a a", "Sector": "Technology", "Shares": "100.5", "PointValue": "50"},
        {"Symbol": "BBB", "Sector": "Finance", "Shares": "200", "PointValue": "1"},
    ])
    second = pd.DataFrame([
        {"symbol": "A_A", "currency": "USD"},
        {"symbol": "bbb", "currency": "EUR"},
    ])
    original = first.copy(deep=True)

    merged = merge_sym_info_tables([first, second])

    assert merged == {
        "A_A": {"Sector": "Technology", "Shares": "100.5", "PointValue": "50", "Currency": "USD"},
        "BBB": {"Sector": "Finance", "Shares": "200", "PointValue": "1", "Currency": "EUR"},
    }
    pd.testing.assert_frame_equal(first, original)


def test_merge_uses_native_last_nonblank_repeated_economics():
    table = pd.DataFrame([{"Symbol": "ES", "PointValue": "50", "TickSize": ".25"},
                          {"Symbol": "ES", "PointValue": "5", "TickSize": ""}])
    assert merge_sym_info_tables([table])["ES"] == {"PointValue": "5", "TickSize": ".25"}


def test_merge_identical_repeated_rows_are_result_neutral():
    table = pd.DataFrame([{"Symbol": "aaa", "Name": "Alpha, Inc.", "Shares": ""},
                          {"Symbol": "AAA", "Name": "Alpha, Inc.", "Shares": ""}])
    assert merge_sym_info_tables([table]) == {"AAA": {"Name": "Alpha, Inc.", "Shares": ""}}


def test_merge_later_file_blank_text_leaves_prior_value_intact():
    first = pd.DataFrame([{"Symbol": "aaa", "Name": "Alpha, Inc.", "Industry": "Software"}])
    second = pd.DataFrame([{"Symbol": "AAA", "Name": 'ALPHA "Holdings"', "Industry": ""}])
    assert merge_sym_info_tables([first, second]) == {
        "AAA": {"Name": 'ALPHA "Holdings"', "Industry": "Software"},
    }


def test_merge_repeated_text_rows_use_last_nonblank_value():
    table = pd.DataFrame([
        {"Symbol": "AAA", "Sector": "Tech", "Industry": "Chip"},
        {"Symbol": "AAA", "Sector": "Finance", "Industry": ""},
    ])
    assert merge_sym_info_tables([table]) == {"AAA": {"Sector": "Finance", "Industry": "Chip"}}


def test_native_stock_and_economics_blanks_retain_previous_fields():
    first = pd.DataFrame([{"Symbol": "AAA", "Sector": "Tech", "PointValue": "50"}])
    second = pd.DataFrame([{"Symbol": "AAA", "Sector": "", "PointValue": ""}])
    assert merge_sym_info_tables([first, second]) == {"AAA": {"Sector": "Tech", "PointValue": "50"}}


@pytest.mark.parametrize("prefix", ["", "\n", " \n\n"])
def test_read_files_refuses_duplicate_headers_before_pandas_mangles_them(tmp_path, prefix):
    path = tmp_path / "info.csv"
    path.write_text(prefix + "Symbol,Sector,Sector\nAAA,Tech,Finance\n")
    with pytest.raises(ValueError, match="duplicate column"):
        read_sym_info_files([path])


def test_read_files_preserves_raw_values_and_order(tmp_path):
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    first.write_text('Symbol,Name,Shares,Float,GICS,DelistDate,Type,Margin\n'
                     'aaa,"Alpha, Inc.",123456789.5,0,10101010,12/31/2025,Stock,0\n', encoding="utf-8")
    second.write_text('symbol,exchange,currency,PriceMult\nAAA,NYSE,USD,1\n', encoding="utf-8")

    assert read_sym_info_files([first, second]) == {
        "AAA": {"Name": "Alpha, Inc.", "Shares": "123456789.5", "Float": "0",
                "GICS": "10101010", "DelistDate": "12/31/2025", "Type": "Stock",
                "Margin": "0", "Exchange": "NYSE", "Currency": "USD", "PriceMult": "1"},
    }


def test_reader_does_not_interpret_na_labels_or_blank_fields(tmp_path):
    path = tmp_path / "info.csv"
    path.write_text("Symbol,Name,Sector,Shares\nAAA,NA,None,\n", encoding="utf-8")

    assert read_sym_info_files([path]) == {"AAA": {"Name": "NA", "Sector": "None", "Shares": ""}}


@pytest.mark.parametrize("table, message", [
    (pd.DataFrame({"Sector": ["Tech"]}), "Symbol column"),
    (pd.DataFrame([["AAA", "BBB"]], columns=["Symbol", "symbol"]), "duplicate column"),
    (pd.DataFrame({"Symbol": [""]}), "empty Symbol"),
    (pd.DataFrame({"Symbol": [None]}), "empty Symbol"),
])
def test_merge_rejects_ambiguous_or_missing_identity(table, message):
    with pytest.raises(ValueError, match=message):
        merge_sym_info_tables([table])


def test_merge_preserves_unmapped_fields_for_futures_owner():
    table = pd.DataFrame([{"Symbol": "&es", "Expiry": "20251219", "CustomField": "original"}])

    assert merge_sym_info_tables([table]) == {"&ES": {"Expiry": "20251219", "CustomField": "original"}}


def test_empty_file_list_and_header_only_table_are_empty(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("Symbol,Sector\n", encoding="utf-8")

    assert read_sym_info_files([]) == {}
    assert read_sym_info_files([path]) == {}


def _panel():
    index = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-01", periods=2), ["a a", "BBB"]], names=["date", "symbol"],
    )
    return pd.DataFrame({"C": [10.0, 20.0, 11.0, 21.0]}, index=index)


def test_number_bindings_attach_only_requested_finite_values():
    panel = _panel()
    metadata = {"A_A": {"Shares": "123456789.5", "Float": "0", "GICS": "10101010"},
                "BBB": {"Shares": "0", "Float": "50.25", "GICS": "20202020"}}

    result = attach_sym_info_columns(panel, metadata, [
        {"column": "InfoShares", "field": "Shares", "kind": "number"},
    ])

    assert list(result.columns) == ["C", "InfoShares"]
    assert result["InfoShares"].tolist() == [123456789.5, 0.0, 123456789.5, 0.0]
    assert list(panel.columns) == ["C"]
    pd.testing.assert_index_equal(result.index, panel.index)


def test_group_bindings_keep_supplied_labels_only_for_requested_group():
    panel = _panel()
    result = attach_sym_info_columns(panel, {"A_A": {"Sector": "Technology"}, "BBB": {"Sector": "Finance"}}, [
        {"column": "sector", "field": "Sector", "kind": "group"},
    ])

    assert list(result.columns) == ["C", "sector"]
    assert result["sector"].iloc[0] == result["sector"].iloc[2] == "technology"
    assert result["sector"].iloc[[1, 3]].eq("finance").all()


@pytest.mark.parametrize("value", [None, "", " ", float("nan")])
def test_group_binding_refuses_unproved_missing_metadata_defaults(value):
    with pytest.raises(ValueError, match="missing supplied Sector.*native missing-group"):
        attach_sym_info_columns(_panel(), {"A_A": {"Sector": value}}, [
            {"column": "sector", "field": "Sector", "kind": "group"},
        ])


@pytest.mark.parametrize("field,values,expected", [
    ("Float", ["0", "50.25"], [0.0, 50.25, 0.0, 50.25]),
    ("GICS", ["10101010", "20202020"], [10101010.0, 20202020.0, 10101010.0, 20202020.0]),
])
def test_numeric_fields_preserve_supplied_values_without_category_encoding(field, values, expected):
    result = attach_sym_info_columns(_panel(), {
        symbol: {field: value} for symbol, value in zip(("A_A", "BBB"), values)
    }, [{"column": f"Info{field}", "field": field, "kind": "number"}])

    assert result[f"Info{field}"].tolist() == expected


@pytest.mark.parametrize("field,value,message", [
    ("Float", "inf", "finite number"),
    ("Float", "nan", "finite number"),
    ("Shares", "unknown", "finite number"),
    ("GICS", "10101010.5", "integer GICS"),
    ("DelistDate", "01/02/2024", "ISO date|YYYYMMDD"),
    ("DelistDate", "20240199", "ISO date|YYYYMMDD"),
])
def test_number_bindings_refuse_unproved_or_invalid_values(field, value, message):
    metadata = {symbol: {field: value} for symbol in ("A_A", "BBB")}
    with pytest.raises(ValueError, match=message):
        attach_sym_info_columns(_panel(), metadata, [
            {"column": "InfoDelist" if field == "DelistDate" else f"Info{field}",
             "field": field, "kind": "number"},
        ])


@pytest.mark.parametrize("value", [None, "", " ", float("nan")])
def test_number_bindings_use_native_zero_default_for_missing_symbol_or_field(value):
    result = attach_sym_info_columns(_panel(), {"A_A": {"Shares": value}}, [
        {"column": "InfoShares", "field": "Shares", "kind": "number"},
    ])
    assert result["InfoShares"].eq(0).all()


def test_delist_dates_bind_as_native_yyyymmdd_without_inferred_lifecycle():
    result = attach_sym_info_columns(_panel(), {"A_A": {"DelistDate": "2024-01-03"}}, [
        {"column": "InfoDelist", "field": "DelistDate", "kind": "number"},
    ])
    assert result["InfoDelist"].tolist() == [20240103, 0, 20240103, 0]


@pytest.mark.parametrize("binding", [
    {"column": "Sector", "field": "Sector", "kind": "string"},
    {"column": "Sector", "field": "Sector", "kind": "group"},
    {"column": "currency", "field": "Currency", "kind": "group"},
    {"column": "InfoId", "field": "AssetId", "kind": "number"},
    {"column": "predicate", "field": "Sector", "op": ">", "value": "Tech"},
])
def test_unsupported_bindings_refuse_instead_of_emitting_bare_strings(binding):
    with pytest.raises(ValueError):
        attach_sym_info_columns(_panel(), {}, [binding])


def test_absent_bindings_add_no_columns():
    panel = _panel()
    pd.testing.assert_frame_equal(attach_sym_info_columns(panel, {}, []), panel)


def test_literal_predicates_are_case_insensitive_numeric_masks_preserving_punctuation():
    metadata = {"A_A": {"Sector": "Tech", "Name": 'Alpha, "Holdings"'},
                "BBB": {"Sector": "Finance", "Name": "Beta"}}
    result = attach_sym_info_columns(_panel(), metadata, [
        {"column": "_rt_meta_0", "field": "Sector", "op": "==", "value": "tech"},
        {"column": "_rt_meta_1", "field": "Name", "op": "!=", "value": 'ALPHA, "holdings"'},
        {"column": "_rt_meta_2", "field": "Name", "op": "==", "value": ""},
    ])

    assert list(result.columns) == ["C", "_rt_meta_0", "_rt_meta_1", "_rt_meta_2"]
    assert result["_rt_meta_0"].tolist() == [1.0, 0.0, 1.0, 0.0]
    assert result["_rt_meta_1"].tolist() == [0.0, 1.0, 0.0, 1.0]
    assert result["_rt_meta_2"].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert all(pd.api.types.is_numeric_dtype(result[column]) for column in result.columns)
    assert metadata["A_A"]["Name"] == 'Alpha, "Holdings"'


@pytest.mark.parametrize("value", [None, "", " ", float("nan")])
def test_literal_predicate_missing_metadata_uses_native_na_string(value):
    result = attach_sym_info_columns(_panel(), {"A_A": {"Sector": value}}, [
        {"column": "_rt_meta_0", "field": "Sector", "op": "==", "value": "Tech"},
        {"column": "_rt_meta_1", "field": "Sector", "op": "!=", "value": "Tech"},
        {"column": "_rt_meta_2", "field": "Sector", "op": "==", "value": "n/a"},
        {"column": "_rt_meta_3", "field": "Sector", "op": "==", "value": ""},
    ])
    assert result["_rt_meta_0"].eq(0).all()
    assert result["_rt_meta_1"].eq(1).all()
    assert result["_rt_meta_2"].eq(1).all()
    assert result["_rt_meta_3"].eq(0).all()


def test_literal_predicate_absent_symbol_metadata_uses_native_na_string():
    result = attach_sym_info_columns(_panel(), {"A_A": {"Sector": "Tech"}}, [
        {"column": "_rt_meta_0", "field": "Sector", "op": "!=", "value": "Tech"},
    ])
    assert result["_rt_meta_0"].tolist() == [0, 1, 0, 1]
