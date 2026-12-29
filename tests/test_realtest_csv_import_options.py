"""Direct recipe-aware RealTest CSV admission contracts."""
from pathlib import Path

import pandas as pd
import pytest

from photontest.realtest_artifacts import ArtifactValidationError
from photontest.realtest_execution import load_ohlcv_csv

FIELDS = "Date,Symbol,Open,High,Low,Close,Volume"


def write_csv(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "prices.csv"
    path.write_text(text, encoding="utf-8")
    return path


def test_csvfields_maps_positions_instead_of_header_labels(tmp_path):
    path = write_csv(tmp_path, FIELDS + "\n20250106,aaa,113,115,109,111,100\n")
    frame = load_ohlcv_csv(path, recipe={"csvfields": " Date , Symbol , Close , High , Low , Open , Volume "})
    assert frame.index.tolist() == [(pd.Timestamp("2025-01-06"), "AAA")]
    assert frame.iloc[0].tolist() == [111, 115, 109, 113, 100]


@pytest.mark.parametrize("recipe", [{}, {"csvfields": "Auto"}, {"csvfields": FIELDS}])
def test_headerless_keeps_first_bar(tmp_path, recipe):
    path = write_csv(tmp_path, "20250106,AAA,111,115,109,113,100\n20250107,AAA,121,125,119,123,200\n")
    frame = load_ohlcv_csv(path, recipe=recipe)
    assert frame.index.tolist() == [(pd.Timestamp("2025-01-06"), "AAA"), (pd.Timestamp("2025-01-07"), "AAA")]
    assert frame.O.tolist() == [111, 121]


def test_csvfields_preserves_ignored_positions_and_feature_columns(tmp_path):
    path = write_csv(tmp_path, "Date,Ignore,Symbol,Open,High,Low,Close,Volume,Feature\n20250106,decoy,AAA,111,115,109,113,100,kept\n")
    frame = load_ohlcv_csv(path, recipe={"csvfields": "Date,,Symbol,Open,High,Low,Close,Volume,Feature"})
    assert frame.columns.tolist() == ["O", "H", "L", "C", "V", "Feature"]
    assert frame.iloc[0].Feature == "kept"


def test_normalized_keys_keep_first_authored_duplicate(tmp_path):
    path = write_csv(tmp_path, FIELDS + "\n20250107,aaa,121,125,119,123,200\n20250106,aaa,111,115,109,113,100\n20250106,AAA,211,215,209,213,300\n20250106, AAA ,311,315,309,313,400\n")
    frame = load_ohlcv_csv(path, recipe={})
    assert frame.loc[(pd.Timestamp("2025-01-06"), "AAA"), "O"] == 111
    assert frame.loc[(pd.Timestamp("2025-01-06"), "_AAA_"), "O"] == 311
    assert len(frame) == 3


def test_generic_loader_preserves_symbol_and_duplicate_behavior(tmp_path):
    path = write_csv(tmp_path, FIELDS + "\n2025-01-06,aaa,111,115,109,113,100\n2025-01-06,aaa,211,215,209,213,300\n")
    frame = load_ohlcv_csv(path)
    assert frame.index.get_level_values("symbol").tolist() == ["aaa", "aaa"]


def test_projection_reads_only_identity_clock_and_close_presence(tmp_path, monkeypatch):
    path = write_csv(tmp_path, "Date,Time,Symbol,Open,High,Low,Close,Volume,Feature\n20250106,0900,aaa,111,115,109,113,100,kept\n")
    reads = []
    original = pd.read_csv
    def read(*args, **kwargs):
        reads.append(kwargs)
        return original(*args, **kwargs)
    monkeypatch.setattr(pd, "read_csv", read)
    monkeypatch.setattr("photontest.realtest_execution._read_clean_csv", lambda *args, **kwargs: None)
    frame = load_ohlcv_csv(path, recipe={"barsize": "5-Minute", "bartimes": "Start"}, projection=True)
    assert frame.index.tolist() == [(pd.Timestamp("2025-01-06 09:00"), "AAA")]
    assert frame.columns.empty
    assert frame.attrs == {"timeframe": "5m", "bar_label": "start"}
    assert len(reads) == 1
    assert reads[0]["usecols"] == [0, 1, 2, 6]
    assert reads[0]["converters"]["C"]("123") is True


def test_excludeif_refuses_even_when_future_prices_change(tmp_path):
    for close in [1, 100]:
        path = write_csv(tmp_path, FIELDS + f"\n20250106,AAA,111,115,109,{close},100\n")
        with pytest.raises(ArtifactValidationError, match="ExcludeIf.*look-ahead"):
            load_ohlcv_csv(path, recipe={"excludeif": "C < 10"})


def test_import_only_bounds_are_admitted_without_settings(tmp_path):
    path = write_csv(tmp_path, FIELDS + "\n20250106,AAA,111,115,109,113,100\n20250107,AAA,121,125,119,123,200\n20250108,AAA,131,135,129,133,300\n")
    frame = load_ohlcv_csv(path, recipe={"startdate": "20250107", "enddate": "2025-01-08"})
    projection = load_ohlcv_csv(path, recipe={"startdate": "20250107", "enddate": "2025-01-08"}, projection=True)
    assert frame.O.tolist() == [121, 131]
    assert projection.index.equals(frame.index)


def test_date_only_import_end_keeps_intraday_times(tmp_path):
    path = write_csv(tmp_path, "Date,Time,Symbol,Open,High,Low,Close,Volume\n20250107,0900,AAA,111,115,109,113,100\n20250107,1000,AAA,121,125,119,123,200\n")
    recipe = {"barsize": "Hourly", "startdate": "Earliest", "enddate": "2025-01-07"}
    assert len(load_ohlcv_csv(path, recipe=recipe)) == 2
    recipe["enddate"] = "2025-01-07 09:00"
    assert len(load_ohlcv_csv(path, recipe=recipe)) == 1


def test_recipe_options_are_parsed_not_reread_from_raw_comments(tmp_path):
    from photontest.realtest_execution import _csv_loader_options
    path = tmp_path / "source.rts"
    path.write_text("Import:\n    CSVDateFmt: MDY {comment}\n", encoding="utf-8")
    config = {"realtest_source": {"import_sources": [{"DataSource": "CSV", "CSVDateFmt": "DMY", "CSVFields": FIELDS}]}}
    options = _csv_loader_options(path, {}, config)
    assert options["csv_date_format"] == "DMY"
    assert options["recipe"]["csvfields"] == FIELDS


def test_point_number_format_accepts_native_quoted_thousands(tmp_path):
    path = write_csv(tmp_path, FIELDS + '\n20250106,AAA,"1,234.50",1300,1200,1250,"10,000"\n')
    frame = load_ohlcv_csv(path, recipe={"csvnumfmt": "point"})
    assert frame.iloc[0].tolist() == [1234.5, 1300, 1200, 1250, 10000]


@pytest.mark.parametrize("key,value", [("csvdelim", "pipe"), ("csvnumfmt", "French")])
def test_unknown_recipe_number_options_refuse(tmp_path, key, value):
    path = write_csv(tmp_path, FIELDS + "\n20250106,AAA,111,115,109,113,100\n")
    with pytest.raises(ArtifactValidationError, match=key):
        load_ohlcv_csv(path, recipe={key: value})


def test_required_price_parse_failure_names_field_and_row(tmp_path):
    path = write_csv(tmp_path, FIELDS + "\n20250106,AAA,wrong,115,109,113,100\n")
    with pytest.raises(ArtifactValidationError, match="O.*row 2"):
        load_ohlcv_csv(path, recipe={})


@pytest.mark.parametrize("token", ["1234,50", "1.234,50"])
def test_comma_decimal_default_semicolon_and_european_grouping(tmp_path, token):
    path = write_csv(tmp_path, FIELDS.replace(",", ";") + f"\n20250106;AAA;{token};1300;1200;1250;10000\n")
    frame = load_ohlcv_csv(path, recipe={"csvnumfmt": "Comma"})
    assert frame.iloc[0].O == 1234.5


def test_explicit_tab_delimiter_overrides_numeric_default(tmp_path):
    path = write_csv(tmp_path, FIELDS.replace(",", "\t") + "\n20250106\tAAA\t111\t115\t109\t113\t100\n")
    frame = load_ohlcv_csv(path, recipe={"csvdelim": "tAb", "csvnumfmt": "Point"})
    assert frame.iloc[0].O == 111


def test_select_csv_recipe_matches_tagged_parent_identity(tmp_path):
    from photontest.realtest_execution import select_import_csv_recipe
    parent, child = tmp_path / "daily.csv", tmp_path / "hourly.csv"
    config = {"realtest_source": {"import_sources": [
        {"datasource": 'CSV {"daily"}', "csvfile": str(parent), "barsize": "Daily"},
        {"datasource": "CSV", "csvfile": str(child), "barsize": "Hourly"},
    ]}}
    assert select_import_csv_recipe(config, data_path=parent)["barsize"] == "Daily"
    assert select_import_csv_recipe(config, data_path=child)["barsize"] == "Hourly"
    with pytest.raises(ArtifactValidationError, match="matching declared data identity"):
        select_import_csv_recipe(config, data_path=tmp_path / "other.csv")


def test_datapath_reads_immediate_files_and_infers_filename_symbols(tmp_path):
    folder = tmp_path / "prices"
    folder.mkdir()
    fields = "Date,Open,High,Low,Close,Volume"
    (folder / "AAA.csv").write_text(fields + "\n20250106,111,115,109,113,100\n")
    (folder / "bbb.CSV").write_text("20250106,211,215,209,213,200\n")
    nested = folder / "nested"
    nested.mkdir()
    (nested / "CCC.csv").write_text(fields + "\n20250106,311,315,309,313,300\n")
    recipe = {"datapath": [str(folder)], "csvfields": fields}
    frame = load_ohlcv_csv(folder, recipe=recipe)
    assert frame.index.get_level_values("symbol").tolist() == ["AAA", "bbb"]
    assert frame.O.tolist() == [111, 211]
    assert load_ohlcv_csv(folder, recipe=recipe, projection=True).index.equals(frame.index)


def test_empty_datapath_refuses(tmp_path):
    folder = tmp_path / "prices"
    folder.mkdir()
    with pytest.raises(ArtifactValidationError, match="no CSV files"):
        load_ohlcv_csv(folder, recipe={"datapath": [str(folder)]})


def test_symbol_column_required_for_single_csv_file(tmp_path):
    path = write_csv(tmp_path, "Date,Open,High,Low,Close,Volume\n20250106,111,115,109,113,100\n")
    with pytest.raises(ArtifactValidationError, match="symbol"):
        load_ohlcv_csv(path, recipe={})


def test_datapath_filename_owns_identity_over_explicit_symbol(tmp_path):
    folder = tmp_path / "prices"
    folder.mkdir()
    (folder / "AAA.csv").write_text(FIELDS + "\n20250106,BBB,111,115,109,113,100\n")
    frame = load_ohlcv_csv(folder, recipe={"datapath": [str(folder)], "csvfields": FIELDS})
    assert frame.index.get_level_values("symbol").tolist() == ["AAA"]


def test_repeated_lists_union_then_exclude_and_preserve_first_spelling(tmp_path):
    path = write_csv(tmp_path, FIELDS + "\n20250106,AAA,111,115,109,113,100\n20250106,BBB,211,215,209,213,200\n")
    (tmp_path / "universe.txt").write_text("\ufeff aaa \nBBB\nAAA\nUNKNOWN\n")
    recipe = {"includelist": ['universe.txt {"U"}', "AAA"], "excludelist": ["BBB"], "sourcepath": str(tmp_path / "source.rts")}
    from photontest.realtest_execution import read_csv_symbol_lists
    includes, excludes, named = read_csv_symbol_lists(recipe)
    assert includes == {"AAA": "aaa", "BBB": "BBB", "UNKNOWN": "UNKNOWN"}
    assert excludes == {"BBB"}
    assert named == {"U": ["aaa", "BBB", "UNKNOWN"]}
    frame = load_ohlcv_csv(path, recipe=recipe)
    assert frame.index.get_level_values("symbol").tolist() == ["aaa"]
    assert frame.O.tolist() == [111]


def test_list_csv_unions_all_recognized_columns(tmp_path):
    path = write_csv(tmp_path, FIELDS + "\n20250106,AAA,111,115,109,113,100\n20250106,BBB,211,215,209,213,200\n")
    (tmp_path / "universe.csv").write_text("name,Symbol,Ticker\nx,BBB,AAA\n")
    recipe = {"includelist": [str(tmp_path / "universe.csv")]}
    assert load_ohlcv_csv(path, recipe=recipe).index.get_level_values("symbol").tolist() == ["AAA", "BBB"]


@pytest.mark.parametrize("value", ["UNKNOWN", ""])
def test_explicit_list_with_no_admitted_symbols_refuses(tmp_path, value):
    path = write_csv(tmp_path, FIELDS + "\n20250106,AAA,111,115,109,113,100\n")
    (tmp_path / "universe.txt").write_text(value)
    with pytest.raises(ArtifactValidationError, match="no matching"):
        load_ohlcv_csv(path, recipe={"includelist": [str(tmp_path / "universe.txt")]})


def test_positional_date_need_not_be_first_column(tmp_path):
    fields = "Symbol,Date,Open,High,Low,Close,Volume"
    path = write_csv(tmp_path, fields + "\nAAA,20250106,111,115,109,113,100\n")
    frame = load_ohlcv_csv(path, recipe={"csvfields": fields})
    assert frame.index.tolist() == [(pd.Timestamp("2025-01-06"), "AAA")]


def test_symbol_named_date_does_not_look_like_a_header(tmp_path):
    path = write_csv(tmp_path, "20250106,DATE,111,115,109,113,100\n")
    assert load_ohlcv_csv(path, recipe={}).index.get_level_values("symbol").tolist() == ["DATE"]


def test_recipe_symbol_na_remains_a_symbol_and_leading_blank_lines_are_ignored(tmp_path):
    path = write_csv(tmp_path, "\n" + FIELDS + "\n20250106,NA,111,115,109,113,100\n")
    assert load_ohlcv_csv(path, recipe={}).index.get_level_values("symbol").tolist() == ["NA"]


def test_explicit_positional_fields_ignore_arbitrary_header_labels(tmp_path):
    path = write_csv(tmp_path, "d,s,o,h,l,c,v\n20250106,AAA,111,115,109,113,100\n")
    assert load_ohlcv_csv(path, recipe={"csvfields": FIELDS}).O.tolist() == [111]


def test_trailing_empty_field_declarations_do_not_require_extra_input_columns(tmp_path):
    path = write_csv(tmp_path, FIELDS + "\n20250106,AAA,111,115,109,113,100\n")
    assert load_ohlcv_csv(path, recipe={"csvfields": FIELDS + ","}).O.tolist() == [111]


def test_semicolon_csvfields_refuses_with_named_field_rule(tmp_path):
    path = write_csv(tmp_path, FIELDS + "\n20250106,AAA,111,115,109,113,100\n")
    with pytest.raises(ArtifactValidationError, match="CSVFields"):
        load_ohlcv_csv(path, recipe={"csvfields": FIELDS.replace(",", ";")})


def test_generic_feature_names_are_not_reserved_by_recipe_ignored_slots(tmp_path):
    path = write_csv(tmp_path, FIELDS + ",__ignored_feature\n20250106,AAA,111,115,109,113,100,kept\n")
    assert load_ohlcv_csv(path).iloc[0]["__ignored_feature"] == "kept"


def test_native_csvfields_does_not_accept_generic_ohlcv_short_names(tmp_path):
    path = write_csv(tmp_path, FIELDS + "\n20250106,AAA,111,115,109,113,100\n")
    with pytest.raises(ArtifactValidationError, match="CSVFields"):
        load_ohlcv_csv(path, recipe={"csvfields": "Date,Symbol,O,H,L,C,V"})


@pytest.mark.parametrize("token,expected", [
    ("01/07/00", "2000-01-07"), ("01/07/49", "2049-01-07"),
    ("01/07/50", "1950-01-07"), ("01/07/68", "1968-01-07"),
    ("01/07/99", "1999-01-07"), ("07-jAn-25", "2025-01-07"),
])
def test_csv_dates_use_native_century_pivot_and_month_names(tmp_path, token, expected):
    path = write_csv(tmp_path, FIELDS + f"\n{token},AAA,111,115,109,113,100\n")
    recipe = {"csvdatefmt": "MDY", "startdate": "1900-01-01", "enddate": "2099-12-31"}
    assert load_ohlcv_csv(path, recipe=recipe).index.get_level_values("date").tolist() == [pd.Timestamp(expected)]


def test_csvdatefmt_controls_csv_independently_of_script_dateinput(tmp_path):
    path = write_csv(tmp_path, FIELDS + "\n01/07/25,AAA,111,115,109,113,100\n")
    assert load_ohlcv_csv(path, recipe={"dateinput": "DMY", "csvdatefmt": "MDY"}).index.get_level_values("date")[0] == pd.Timestamp("2025-01-07")
    assert load_ohlcv_csv(path, recipe={"csvdatefmt": "DMY"}).index.get_level_values("date")[0] == pd.Timestamp("2025-07-01")


def test_import_mdy_bounds_share_native_script_date_parser(tmp_path):
    path = write_csv(tmp_path, FIELDS + "\n20250106,AAA,111,115,109,113,100\n20250107,AAA,121,125,119,123,200\n")
    assert load_ohlcv_csv(path, recipe={"startdate": "01/07/2025"}).O.tolist() == [121]


def test_multiple_datapaths_later_rows_override_and_partial_history_merges(tmp_path):
    fields = "Date,Open,High,Low,Close,Volume"
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "AAA.csv").write_text(fields + "\n20250106,111,115,109,113,100\n20250107,121,125,119,123,200\n20250108,131,135,129,133,300\n")
    (second / "AAA.csv").write_text(fields + "\n20250107,311,315,309,313,400\n20250107,411,415,409,413,500\n")
    frame = load_ohlcv_csv(first, recipe={"datapath": [str(first), str(second)], "csvfields": fields})
    assert frame.O.tolist() == [111, 311, 131]


def test_explicit_fields_preserve_additional_header_features(tmp_path):
    path = write_csv(tmp_path, FIELDS + ",Feature\n20250106,AAA,111,115,109,113,100,kept\n")
    frame = load_ohlcv_csv(path, recipe={"csvfields": FIELDS})
    assert frame.iloc[0].Feature == "kept"


def test_headerless_extra_positions_are_ignored_without_guessed_feature_names(tmp_path):
    path = write_csv(tmp_path, "20250106,AAA,111,115,109,113,100,decoy\n")
    frame = load_ohlcv_csv(path, recipe={"csvfields": FIELDS})
    assert frame.columns.tolist() == ["O", "H", "L", "C", "V"]


def test_native_leading_preamble_then_header_does_not_drop_data(tmp_path):
    path = write_csv(tmp_path, "Source export notice\n" + FIELDS + "\n20250106,AAA,111,115,109,113,100\n")
    assert load_ohlcv_csv(path, recipe={"csvfields": FIELDS}).O.tolist() == [111]


def test_missing_open_cell_uses_native_close_value(tmp_path):
    path = write_csv(tmp_path, FIELDS + "\n20250106,AAA,,115,109,113,100\n")
    assert load_ohlcv_csv(path, recipe={"csvfields": FIELDS}).O.tolist() == [113]


@pytest.mark.parametrize("enabled,expected", [(False, ["2025-01-10", "2025-01-11", "2025-01-12", "2025-01-13"]), (True, ["2025-01-10", "2025-01-13"])])
def test_noweekends_filters_authored_source_dates(tmp_path, enabled, expected):
    path = write_csv(tmp_path, FIELDS + "".join(f"\n{day},AAA,111,115,109,113,100" for day in ["2025-01-10", "2025-01-11", "2025-01-12", "2025-01-13"]) + "\n")
    frame = load_ohlcv_csv(path, recipe={"noweekends": str(enabled)})
    assert frame.index.get_level_values("date").tolist() == list(map(pd.Timestamp, expected))


def test_removelatest_uses_global_daily_tail_after_lists_and_bounds(tmp_path):
    path = write_csv(tmp_path, FIELDS + "\n20250109,AAA,111,115,109,113,100\n20250110,AAA,121,125,119,123,200\n20250113,AAA,131,135,129,133,300\n20250109,BBB,211,215,209,213,100\n20250110,BBB,221,225,219,223,200\n")
    frame = load_ohlcv_csv(path, recipe={"removelatest": "True"})
    assert frame.index.get_level_values("date").max() == pd.Timestamp("2025-01-10")
    assert len(frame) == 4
    excluded = load_ohlcv_csv(path, recipe={"removelatest": "True", "excludelist": ["AAA"]})
    assert excluded.index.tolist() == [(pd.Timestamp("2025-01-09"), "BBB")]
    cropped = load_ohlcv_csv(path, recipe={"removelatest": "True", "enddate": "2025-01-10"})
    assert cropped.index.get_level_values("date").tolist() == [pd.Timestamp("2025-01-09")] * 2


def test_weekend_filter_precedes_daily_tail_removal_and_projection_matches(tmp_path):
    path = write_csv(tmp_path, FIELDS + "\n20250109,AAA,111,115,109,113,100\n20250110,AAA,121,125,119,123,200\n20250111,AAA,131,135,129,133,300\n")
    recipe = {"noweekends": "True", "removelatest": "True"}
    frame = load_ohlcv_csv(path, recipe=recipe)
    assert frame.index.tolist() == [(pd.Timestamp("2025-01-09"), "AAA")]
    assert load_ohlcv_csv(path, recipe=recipe, projection=True).index.equals(frame.index)


@pytest.mark.parametrize("fields,rows", [
    (FIELDS.removesuffix(",Volume"), "20250106,AAA,111,115,109,113\n"),
    (FIELDS, "20250106,AAA,111,115,109,113\n20250107,AAA,121,125,119,123,42\n"),
])
def test_native_volume_is_optional_and_missing_values_are_zero(tmp_path, fields, rows):
    path = write_csv(tmp_path, fields + "\n" + rows)
    frame = load_ohlcv_csv(path, recipe={"csvfields": fields})
    assert frame.V.tolist() == ([0] if len(frame) == 1 else [0, 42])
    assert load_ohlcv_csv(path, recipe={"csvfields": fields}, projection=True).index.equals(frame.index)


def test_native_blank_high_and_low_repair_from_open_and_close(tmp_path):
    path = write_csv(tmp_path, FIELDS + "\n20250106,AAA,111,,,113,\n20250107,AAA,123,,,121,100\n")
    frame = load_ohlcv_csv(path, recipe={"csvfields": FIELDS})
    assert frame.H.tolist() == [113, 123]
    assert frame.L.tolist() == [111, 121]
    assert frame.V.tolist() == [0, 100]


def test_native_missing_close_skips_entire_bar_in_full_and_projection(tmp_path):
    path = write_csv(tmp_path, FIELDS + "\n20250106,AAA,111,115,109\n20250107,AAA,121,125,119,123,100\n20250108,AAA,131,135,129,,100\n")
    frame = load_ohlcv_csv(path, recipe={"csvfields": FIELDS})
    assert frame.index.tolist() == [(pd.Timestamp("2025-01-07"), "AAA")]
    assert load_ohlcv_csv(path, recipe={"csvfields": FIELDS}, projection=True).index.equals(frame.index)


def test_hourly_removelatest_is_native_result_neutral(tmp_path):
    path = write_csv(tmp_path, "Date,Time,Symbol,Open,High,Low,Close,Volume\n20250110,0900,AAA,111,115,109,113,100\n20250113,0900,AAA,121,125,119,123,100\n")
    frame = load_ohlcv_csv(path, recipe={"barsize": "Hourly", "removelatest": "True"})
    assert len(frame) == 2


def test_selected_config_source_identity_defaults_for_multiple_recipes(tmp_path):
    from photontest.realtest_execution import select_import_csv_recipe
    child = tmp_path / "child.csv"
    parent = tmp_path / "parent.csv"
    config = {"data_source": str(child), "realtest_source": {"import_sources": [
        {"datasource": 'CSV {"daily"}', "csvfile": str(parent)},
        {"datasource": "CSV", "csvfile": str(child)},
    ]}}
    assert select_import_csv_recipe(config)["csvfile"] == str(child)


def test_datafile_only_import_preamble_is_not_a_csv_recipe():
    from photontest.realtest_execution import select_import_csv_recipe
    config = {"realtest_source": {"import_sources": [{"datafile": "prices.csv"}, {"datasource": "CSV", "csvfields": FIELDS}]}}
    assert select_import_csv_recipe(config)["csvfields"] == FIELDS


def test_no_csv_recipe_keeps_generic_loader_options(tmp_path):
    from photontest.realtest_execution import _csv_loader_options, select_import_csv_recipe
    config = {"realtest_source": {"import_sources": [{"datafile": "prices.csv"}], "import_settings": {"csv_file": None}}}
    assert select_import_csv_recipe(config, source_path=tmp_path / "source.rts") == {}
    assert _csv_loader_options(tmp_path / "source.rts", {}, config)["recipe"] is None


def test_csvfile_and_datapath_union_declared_histories(tmp_path):
    folder = tmp_path / "prices"
    folder.mkdir()
    (folder / "AAA.csv").write_text(FIELDS + "\n20250106,decoy,111,115,109,113,100\n")
    path = write_csv(tmp_path, FIELDS + "\n20250106,BBB,411,415,409,413,100\n")
    recipe = {"csvfile": str(path), "datapath": [str(folder)], "csvfields": FIELDS}
    frame = load_ohlcv_csv(path, recipe=recipe)
    assert frame.index.tolist() == [(pd.Timestamp("2025-01-06"), "AAA"), (pd.Timestamp("2025-01-06"), "BBB")]
    assert frame.O.tolist() == [111, 411]
    assert load_ohlcv_csv(path, recipe=recipe, projection=True).index.equals(frame.index)


@pytest.mark.parametrize("recipe", [{}, {"csvfields": "Date,Symbol,Close"}])
def test_close_only_native_columns_repair_optional_prices(tmp_path, recipe):
    path = write_csv(tmp_path, "Date,Symbol,Close\n20250106,AAA,113\n20250107,AAA,123\n")
    frame = load_ohlcv_csv(path, recipe=recipe)
    assert frame.iloc[0].tolist() == [113, 113, 113, 113, 0]
    assert load_ohlcv_csv(path, recipe=recipe, projection=True).index.equals(frame.index)


@pytest.mark.parametrize("field", ["startdate", "enddate"])
def test_unsettled_dmy_inheritance_for_numeric_import_bounds_refuses(tmp_path, field):
    path = write_csv(tmp_path, FIELDS + "\n20250107,AAA,111,115,109,113,100\n")
    with pytest.raises(ArtifactValidationError, match="DateInput inheritance for Import.*unsettled"):
        load_ohlcv_csv(path, recipe={"dateinput": "DMY", field: "07/01/2025"})


def test_unsettled_dmy_inheritance_for_ambiguous_csv_date_requires_csvdatefmt(tmp_path):
    path = write_csv(tmp_path, FIELDS + "\n07/01/2025,AAA,111,115,109,113,100\n")
    with pytest.raises(ArtifactValidationError, match="DateInput inheritance for Import.*unsettled"):
        load_ohlcv_csv(path, recipe={"dateinput": "DMY"})
    assert load_ohlcv_csv(path, recipe={"dateinput": "DMY", "csvdatefmt": "DMY"}).index.get_level_values("date")[0] == pd.Timestamp("2025-01-07")


def test_dmy_inheritance_does_not_block_unambiguous_import_or_csv_dates(tmp_path):
    path = write_csv(tmp_path, FIELDS + "\n20250107,AAA,111,115,109,113,100\n")
    assert len(load_ohlcv_csv(path, recipe={"dateinput": "DMY", "startdate": "07-Jan-25", "enddate": "2025-01-07"})) == 1


@pytest.mark.parametrize("file_last,expected", [(False, 111), (True, 411)])
def test_file_and_folder_overlap_obeys_declaration_order(tmp_path, file_last, expected):
    folder = tmp_path / "prices"
    folder.mkdir()
    (folder / "AAA.csv").write_text(FIELDS + "\n20250106,decoy,111,115,109,113,100\n")
    path = write_csv(tmp_path, FIELDS + "\n20250106,AAA,411,415,409,413,100\n")
    recipe = ({"datapath": [str(folder)], "csvfile": str(path)} if file_last
              else {"csvfile": str(path), "datapath": [str(folder)]})
    assert load_ohlcv_csv(path, recipe=recipe).O.tolist() == [expected]


@pytest.mark.parametrize("body", [
    "2025-01-06,10:00,bbb x,3,4,2,3.5,30\n2025-01-06,09:00,AAA,1.5,2,1,1.75,10\n",  # file order, symbol spelling
    "2025-01-06,09:00,AAA,1.5,2,1,1.75,10\n2025-01-06,09:00,aaa,9,9,9,9,9\n",  # the first of a repeated bar wins
    "\n2025-01-06,09:00,AAA,1.5,2,1,1.75,10\n\n2025-01-06,10:00,AAA,1,2,1,1,20\n",  # blank lines
    "2025-01-06,09:00,AAA,,2,1,1.75,\n2025-01-06,10:00,AAA,1,2,1,,20\n",  # blank cells
    "2025-01-06,09:00,AAA,nan,2,1,1.75,10\n",  # text the fast reader must leave to the general one
])
@pytest.mark.parametrize("projection", [False, True])
def test_fast_and_general_csv_readers_load_the_same_bars(tmp_path, monkeypatch, body, projection):
    path = write_csv(tmp_path, "date,time,symbol,open,high,low,close,volume\n" + body)
    recipe = {"barsize": "Hourly"}

    def load():
        try:
            return load_ohlcv_csv(path, recipe=recipe, projection=projection)
        except ArtifactValidationError as exc:
            return type(exc)

    fast = load()
    monkeypatch.setattr("photontest.realtest_execution._read_clean_csv", lambda *args, **kwargs: None)
    general = load()
    if isinstance(general, type):
        assert fast is general
    else:
        pd.testing.assert_frame_equal(fast, general, check_exact=True)


def test_clean_numeric_csv_takes_the_fast_reader(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    path = write_csv(tmp_path, "date,time,symbol,open,high,low,close,volume\n2025-01-06,09:00,AAA,1.5,2,1,1.75,10\n")
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: pytest.fail("the general reader ran on a clean file"))
    frame = load_ohlcv_csv(path, recipe={"barsize": "Hourly"})
    assert frame.loc[(pd.Timestamp("2025-01-06 09:00"), "AAA"), "C"] == 1.75


def test_a_file_replaced_during_the_projection_read_is_parsed_again(tmp_path, monkeypatch):
    # A refresh that replaces the file while the projection reads it: the bar load must not pair the old parsed
    # times with the new file's prices (the same row count).
    import os
    from pyarrow import csv as arrow_csv
    from photontest.realtest_execution import _shared_csv_reads
    header = "Date,Time,Symbol,Open,High,Low,Close,Volume\n"
    path = write_csv(tmp_path, header + "20250106,0900,aaa,111,115,109,113,100\n20250106,1000,aaa,112,116,110,114,200\n")
    fresh = tmp_path / "fresh.csv"
    fresh.write_text(header + "20250107,0900,aaa,121,125,119,123,300\n20250107,1000,aaa,122,126,120,124,400\n",
                     encoding="utf-8")
    recipe = {"csvfields": "Date,Time,Symbol,Open,High,Low,Close,Volume", "barsize": "Hourly", "bartimes": "Start"}
    original = arrow_csv.read_csv
    def read_then_replace(*args, **kwargs):
        table = original(*args, **kwargs)
        if fresh.exists():
            os.replace(fresh, path)
        return table
    monkeypatch.setattr(arrow_csv, "read_csv", read_then_replace)
    with _shared_csv_reads():
        load_ohlcv_csv(path, recipe=recipe, projection=True, _window_dates_only=True, source_bar_size="Hourly")
        loaded = load_ohlcv_csv(path, recipe=recipe, source_bar_size="Hourly")
    assert loaded.V.tolist() == [300, 400]
    assert loaded.index.get_level_values("date").normalize().unique().tolist() == [pd.Timestamp("2025-01-07")]


def test_shared_reads_parse_a_file_once_for_projection_and_load(tmp_path, monkeypatch):
    # An RTS run's test-window projection and bar load read one file: inside _shared_csv_reads it is parsed once,
    # the frames equal separate reads, and a file that changes between them is parsed again.
    import os
    from pyarrow import csv as arrow_csv
    from photontest.realtest_execution import _shared_csv_reads
    path = write_csv(tmp_path, "Date,Time,Symbol,Open,High,Low,Close,Volume\n"
                     "20250106,0900,aaa,111,115,109,113,100\n20250106,1000,aaa,112,116,110,114,200\n")
    recipe = {"csvfields": "Date,Time,Symbol,Open,High,Low,Close,Volume", "barsize": "Hourly", "bartimes": "Start"}
    def both():
        window = load_ohlcv_csv(path, recipe=recipe, projection=True, _window_dates_only=True, source_bar_size="Hourly")
        return window, load_ohlcv_csv(path, recipe=recipe, source_bar_size="Hourly")
    plain = both()
    reads = []
    original = arrow_csv.read_csv
    monkeypatch.setattr(arrow_csv, "read_csv", lambda *args, **kwargs: reads.append(1) or original(*args, **kwargs))
    with _shared_csv_reads():
        shared = both()
    assert len(reads) == 1
    for a, b in zip(plain, shared):
        pd.testing.assert_frame_equal(a, b)
        assert a.attrs == b.attrs
    reads.clear()
    with _shared_csv_reads():
        load_ohlcv_csv(path, recipe=recipe, projection=True, _window_dates_only=True, source_bar_size="Hourly")
        path.write_text(path.read_text().replace("113,100", "113,900"), encoding="utf-8")
        os.utime(path, ns=(1, 1))
        changed = load_ohlcv_csv(path, recipe=recipe, source_bar_size="Hourly")
    assert len(reads) == 2
    assert changed.V.tolist() == [900, 200]
    # outside the block nothing is kept
    reads.clear()
    both()
    assert len(reads) == 2


def test_a_decimal_comma_is_never_read_as_a_thousands_mark(tmp_path):
    def open_of(token, delimiter="Semicolon", **recipe):
        mark = {"Semicolon": ";", "Comma": ","}[delimiter]
        path = write_csv(tmp_path, FIELDS.replace(",", mark) + "\n" + mark.join(["20250106", "AAA", f'"{token}"', *["9000000"] * 3, "100"]) + "\n")
        return load_ohlcv_csv(path, recipe={"csvdelim": delimiter, **recipe}).iloc[0].O

    for token, delimiter in (("98,54", "Semicolon"), ("98,54", "Comma"), ("1.234,50", "Semicolon"), ("0,125", "Semicolon")):
        with pytest.raises(ArtifactValidationError, match=f"{token!r} uses ',' as the decimal mark: write CSVNumFmt: Comma and CSVDelim: {delimiter}"):
            open_of(token, delimiter)
        assert open_of(token, delimiter, csvnumfmt="Comma") == float(token.replace(".", "").replace(",", "."))
    with pytest.raises(ArtifactValidationError, match="'98.54' uses '.' as the decimal mark: write CSVNumFmt: Point"):
        open_of("98.54", csvnumfmt="Comma")
    for token, value in (("1,234.50", 1234.5), ("10,000", 10000), ("1,23,45,678", 12345678), ("98.54", 98.54)):  # thousands, Indian ones too
        assert open_of(token) == value
    for token, value in (("1.234,50", 1234.5), ("1.000.000", 1000000), ("1234,5", 1234.5)):
        assert open_of(token, csvnumfmt="Comma") == value
