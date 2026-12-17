"""Source-text and supplied-input ownership boundaries for stock data binding."""
from __future__ import annotations

import pandas as pd
import pytest

from photontest.data import bind_realtest_stock_data
from photontest.rts_import import _lower_stock_data_bindings, import_rts, parse_rts_file


@pytest.mark.parametrize("literal", [
    "'?Sector = \"Tech\"; Event(7); Dividend'",
    '"?Sector = \'Tech\'; Event(7,1); Dividend"',
])
def test_quoted_source_text_is_preserved_without_stock_bindings(tmp_path, literal):
    source = tmp_path / "quoted.rts"
    source.write_text(
        f"Library:\n    Quoted: {literal}\n"
        f"Strategy: QuotedEntry\n    EntrySetup: {literal}\n    ExitRule: 0\n",
        encoding="utf-8",
    )
    script, bindings = _lower_stock_data_bindings(parse_rts_file(source))

    assert script.library["Quoted"] == literal
    assert script.strategies[0].fields["EntrySetup"] == literal
    assert bindings == {"events": [], "metadata": []}


def test_quoted_metadata_text_does_not_hide_adjacent_actual_predicate(tmp_path):
    literal = "'?Sector = \"Tech\"; Event(7); Dividend'"
    source = tmp_path / "mixed.rts"
    source.write_text(
        f"Library:\n    Mixed: {literal} + (?Sector = \"Tech\") + Event(7) + Dividend\n"
        "Strategy: Plain\n    EntrySetup: C > 0\n    ExitRule: 0\n",
        encoding="utf-8",
    )
    script, bindings = _lower_stock_data_bindings(parse_rts_file(source))

    assert script.library["Mixed"] == f"{literal} + (_rt_meta_0) + _rt_event_7_0 + dividend"
    assert bindings == {
        "events": [{"type": 7, "latest": False, "column": "_rt_event_7_0"},
                   {"type": -1, "latest": False, "column": "_rt_event_m1_0"}],
        "metadata": [{"column": "_rt_meta_0", "field": "Sector", "op": "==", "value": "Tech"}],
    }


def test_datavaluefile_dividend_filename_remains_a_source_path(tmp_path):
    values = tmp_path / "Dividend.csv"
    values.write_text("Date,Symbol,Value\n2024-01-02,AAA,5\n", encoding="utf-8")
    source = tmp_path / "value_file.rts"
    source.write_text(
        "Data:\n    DataValueFile: Dividend.csv\n    Supplied: #DataValueFile\n"
        "Strategy: Values\n    EntrySetup: Supplied > 0\n    ExitRule: 0\n",
        encoding="utf-8",
    )

    config, notes = import_rts(source)

    assert not [note.message for note in notes if note.level == "error"]
    assert config["data_definitions"]["Supplied"]["value_file"] == str(values)
    assert not config["engine_options"].get("realtest_data_bindings")


def test_absent_stock_features_preserve_input_and_do_not_import_flexdata(tmp_path, monkeypatch):
    import sys
    source = tmp_path / "plain.rts"
    source.write_text("Strategy: Plain\n    EntrySetup: C > 0\n    ExitRule: 1\n")
    monkeypatch.setitem(sys.modules, "photondata", None)
    config, _notes = import_rts(source)
    assert "realtest_data_bindings" not in config.get("engine_options", {})
    panel = _panel()
    assert bind_realtest_stock_data(panel, config) is panel
    assert list(panel.columns) == ["O", "H", "L", "C", "V"]
    assert sys.modules["photondata"] is None


def test_event_dates_preserve_inherited_dmy_refusal_without_explicit_csvdatefmt(tmp_path):
    events = tmp_path / "events.csv"
    events.write_text("Symbol,Date,Type,Value\nAAA,03/04/2025,7,3\n")
    config = {"realtest_source": {"execution_settings": {"raw_fields": {"DateInput": "DMY"}},
               "import_sources": [{"EventListFile": str(events)}]},
              "engine_options": {"realtest_data_bindings": {"events": [{"type": 7, "latest": False}]}}}
    index = pd.MultiIndex.from_product([pd.to_datetime(["2025-03-04", "2025-04-03"]), ["AAA"]], names=["date", "symbol"])
    frame = pd.DataFrame(100., columns=["O", "H", "L", "C", "V"], index=index)
    with pytest.raises(ValueError, match="DateInput|CSVDateFmt"):
        bind_realtest_stock_data(frame, config)
    config["realtest_source"]["import_sources"][0]["CSVDateFmt"] = "DMY"
    assert bind_realtest_stock_data(frame, config)["_rt_event_7_0"].tolist() == [0, 3]


def test_latest_only_dividend_requests_refuse_conflicting_sources(tmp_path):
    events = tmp_path / "events.csv"
    events.write_text("Symbol,Date,Type,Value\nAAA,2024-01-03,-1,0.5\n")
    frame = _panel()
    frame["dividend"] = [0, .75, 0, 0]
    config = {"realtest_source": {"import_sources": [{"EventListFile": str(events)}]},
              "engine_options": {"realtest_data_bindings": {"events": [{"type": -1, "latest": True}]}}}
    with pytest.raises(ValueError, match="Conflicting authoritative dividend"):
        bind_realtest_stock_data(frame, config)
    frame["dividend"] = [0, .5, 0, 0]
    bound = bind_realtest_stock_data(frame, config)
    assert bound["_rt_event_m1_1"].tolist() == [0, .5, .5, .5]
    assert "_rt_event_m1_0" not in bound
    assert bound["dividend"].tolist() == frame["dividend"].tolist()


def test_event_files_keep_their_own_explicit_date_format(tmp_path):
    dmy = tmp_path / "dmy.csv"
    mdy = tmp_path / "mdy.csv"
    dmy.write_text("Symbol,Date,Type,Value\nAAA,03/04/2025,7,3\n")
    mdy.write_text("Symbol,Date,Type,Value\nAAA,03/04/2025,8,4\n")
    config = {"realtest_source": {"import_sources": [
        {"EventListFile": str(dmy), "CSVDateFmt": "DMY"},
        {"EventListFile": str(mdy), "CSVDateFmt": "MDY"}]},
        "engine_options": {"realtest_data_bindings": {"events": [
            {"type": 7, "latest": False}, {"type": 8, "latest": False}]}}}
    index = pd.MultiIndex.from_product([pd.to_datetime(["2025-03-04", "2025-04-03"]), ["AAA"]], names=["date", "symbol"])
    frame = pd.DataFrame(100., columns=["O", "H", "L", "C", "V"], index=index)
    bound = bind_realtest_stock_data(frame, config)
    assert bound["_rt_event_7_0"].tolist() == [0, 3]
    assert bound["_rt_event_8_0"].tolist() == [4, 0]


@pytest.mark.parametrize("prefix", ["", "\n", " \n\n"])
def test_event_file_refuses_duplicate_headers_before_pandas_mangles_them(tmp_path, prefix):
    events = tmp_path / "events.csv"
    events.write_text(prefix + "Symbol,Date,Type,Value,Date\nAAA,2024-01-03,7,3,2024-01-04\n")
    config = {"realtest_source": {"import_sources": [{"EventListFile": str(events)}]},
              "engine_options": {"realtest_data_bindings": {"events": [{"type": 7, "latest": False}]}}}
    with pytest.raises(ValueError, match="unique Symbol, Date, Type, Value headers"):
        bind_realtest_stock_data(_panel(), config)


def test_supplied_dividend_dates_use_new_york_session_dates_on_aware_daily_panel():
    frame = _panel()
    frame.index = pd.MultiIndex.from_arrays([
        frame.index.get_level_values("date").tz_localize("America/New_York"),
        frame.index.get_level_values("symbol")], names=["date", "symbol"])
    frame["DIV"] = [0, .5, 0, 0]
    config = {"engine_options": {"realtest_data_bindings": {"events": [{"type": -1, "latest": False}]}}}
    bound = bind_realtest_stock_data(frame, config)
    assert bound["dividend"].tolist() == bound["_rt_event_m1_0"].tolist() == [0, .5, 0, 0]


def _panel():
    index = pd.MultiIndex.from_product(
        [pd.bdate_range("2024-01-02", periods=4), ["AAA"]], names=["date", "symbol"],
    )
    return pd.DataFrame({"O": 10.0, "H": 11.0, "L": 9.0, "C": 10.0, "V": 100.0}, index=index)


@pytest.mark.parametrize("dividend_column", ["dividend", "Dividends", "DIV"])
def test_ordinary_event_list_preserves_supplied_authoritative_dividend_alias(tmp_path, dividend_column):
    events = tmp_path / "ordinary.csv"
    events.write_text("Symbol,Date,Type,Value\nAAA,2024-01-02,7,3\n", encoding="utf-8")
    panel = _panel()
    panel[dividend_column] = [0.0, .5, 0.0, 0.0]
    original = panel.copy(deep=True)
    config = {
        "realtest_source": {"import_sources": [{"EventListFile": str(events)}]},
        "engine_options": {"realtest_data_bindings": {
            "events": [{"type": 7, "latest": False, "column": "_rt_event_7_0"},
                       {"type": -1, "latest": False, "column": "_rt_event_m1_0"},
                       {"type": -1, "latest": True, "column": "_rt_event_m1_1"}],
            "metadata": [],
        }},
    }

    bound = bind_realtest_stock_data(panel, config)

    assert bound["dividend"].tolist() == bound["_rt_event_m1_0"].tolist() == [0.0, .5, 0.0, 0.0]
    assert bound["_rt_event_m1_1"].tolist() == [0.0, .5, .5, .5]
    assert bound["_rt_event_7_0"].tolist() == [3.0, 0.0, 0.0, 0.0]
    assert "corporate_action_policy" not in config["engine_options"]
    pd.testing.assert_frame_equal(panel, original)
    pd.testing.assert_index_equal(bound.index, original.index)


@pytest.mark.parametrize("binding", [
    {"column": "_rt_meta_0", "field": "Sector", "op": "==", "value": "Tech"},
    {"column": "sector", "field": "Sector", "kind": "group"},
    {"column": "InfoShares", "field": "Shares", "kind": "number"},
])
def test_metadata_binding_collision_refuses_without_replacing_supplied_input(tmp_path, binding):
    info = tmp_path / "info.csv"
    info.write_text("Symbol,Sector,Shares\nAAA,Tech,100\n", encoding="utf-8")
    panel = _panel()
    column = binding["column"]
    panel[column] = 17.0
    original = panel.copy(deep=True)
    config = {
        "realtest_source": {"import_sources": [{"SymInfoFile": [str(info)]}]},
        "engine_options": {"realtest_data_bindings": {"events": [], "metadata": [binding]}},
    }

    with pytest.raises(ValueError, match=f"binding column collides with supplied input: {column}"):
        bind_realtest_stock_data(panel, config)

    pd.testing.assert_frame_equal(panel, original)
