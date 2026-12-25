"""``Name: Column("module:function", ...)`` Data items in RTS scripts (phase 1 of the columns plan).

The importer turns each item into a script column feature provider (``photontest.columns``). ``-check``,
``expand`` and MCP validation never import the target. Tests trust ``tests.columns_fixtures`` through
``PHOTONTEST_TRUSTED_COLUMN_MODULES``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest.columns import TRUSTED_COLUMN_MODULES_ENV, Column
from photontest.realtest_execution import run_rts
from photontest.rts_import import import_rts, parse_rts_file

FIXTURES = "tests.columns_fixtures"
TARGET = f"{FIXTURES}:rolling_mean"

HEAD = """Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    BarSize: Daily
    SaveAs: bars.rtd

Settings:
    DataFile: bars.rtd
    StartDate: Earliest
    EndDate: Latest
"""

MOMZ = f'\nData:\n    MomZ: Column("{TARGET}", window = 3)\n'

STRATEGY = """
Strategy: Trend
    Side: Long
    EntrySetup: C > MomZ and BarNum > 5
    ExitRule: C < MomZ
    Quantity: 10
    QtyType: Shares
"""

# Runs use two strategies: a one-strategy run with feature providers on the Rust glue is a known bug outside this
# package (engine/rust/spec.py passes the bare strategy to coerce_to_cache).
SECOND = """
Strategy: Dip
    Side: Long
    EntrySetup: C < MomZ * 0.97 and BarNum > 5
    ExitRule: BarsHeld >= 3
    Quantity: 5
    QtyType: Shares
"""


@pytest.fixture(autouse=True)
def _environment(monkeypatch, tmp_path):
    monkeypatch.delenv("PHOTONTEST_DEFAULT_DATA", raising=False)
    monkeypatch.setenv("PHOTONTEST_GUI_SETTINGS_PATH", str(tmp_path / "settings" / "settings.json"))
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, FIXTURES)


def _bars(path: Path) -> None:
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2024-01-02", periods=160)
    frames = []
    for k, symbol in enumerate(("AAA", "BBB", "CCC")):
        close = 50.0 * (k + 1) * np.exp(np.cumsum(rng.normal(0.0005, 0.015, len(dates))))
        open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0.0, 0.002, len(dates)))
        frames.append(pd.DataFrame({
            "Date": dates.strftime("%Y-%m-%d"), "Symbol": symbol, "Open": open_.round(4),
            "High": (np.maximum(open_, close) * 1.005).round(4), "Low": (np.minimum(open_, close) * 0.995).round(4),
            "Close": close.round(4), "Volume": 10000}))
    pd.concat(frames).sort_values(["Date", "Symbol"]).to_csv(path, index=False)


def write(tmp_path: Path, text: str, name: str = "case.rts") -> Path:
    if not (tmp_path / "bars.csv").exists():
        _bars(tmp_path / "bars.csv")
    path = tmp_path / name
    path.write_text(text)
    return path


def errors(notes) -> list[str]:
    return [f"{note.path}: {note.message}" for note in notes if note.level == "error"]


def imported(tmp_path: Path, text: str, **kwargs):
    return import_rts(write(tmp_path, text), read_bars=False, **kwargs)


# -- import ---------------------------------------------------------------------------------------------------


def test_a_column_item_becomes_one_script_column_provider(tmp_path):
    cfg, notes = imported(tmp_path, HEAD + MOMZ + "    Calm: MomZ > 0\n" + STRATEGY)
    assert not errors(notes)
    assert cfg["engine_options"]["feature_providers"] == [dict(Column(TARGET, alias="MomZ", window=3))]
    assert "MomZ" not in cfg.get("library", {}) and "MomZ" not in cfg.get("data_definitions", {})
    assert "Calm" in cfg["library"]
    assert parse_rts_file(tmp_path / "case.rts").columns == {"MomZ": f'Column("{TARGET}", window = 3)'}


def test_a_script_without_a_column_keeps_its_options(tmp_path):
    cfg, notes = imported(tmp_path, HEAD + "\nData:\n    MomZ: MA(C, 3)\n" + STRATEGY)
    assert not errors(notes)
    assert "feature_providers" not in cfg["engine_options"]
    assert parse_rts_file(tmp_path / "case.rts").columns == {}


def test_column_names_count_as_data_names_for_reduce_and_caps(tmp_path):
    text = (HEAD + MOMZ + STRATEGY + "    Reduce: MomZ > 1000\n"
            + "\nStatsGroup: G\n    Using: Trend\n    MaxPositions: IIF(MomZ > 0, 2, 3)\n")
    cfg, notes = imported(tmp_path, text)
    assert not errors(notes)
    assert cfg["strategies"][0]["reduce"] == "MomZ > 1000"


def test_parameters_resolve_per_override(tmp_path):
    text = HEAD + "\nParameters:\n    Win: from 2 to 4 step 1\n" + MOMZ.replace("window = 3", "window = Win") + STRATEGY
    cfg, notes = imported(tmp_path, text, mode="optimize", parameter_overrides={"Win": 4})
    assert not errors(notes)
    assert cfg["engine_options"]["feature_providers"][0]["config"]["params"] == {"window": 4}


MULTI_LINE = f"""
Data:
    MomZ: Column(
        "{TARGET}",
        window = 3)
"""


def test_a_multi_line_column_with_the_module_on_its_own_line_parses(tmp_path):
    from photontest.rts_check import check_rts

    cfg, notes = imported(tmp_path, HEAD + MULTI_LINE + STRATEGY)
    assert not errors(notes)
    assert cfg["engine_options"]["feature_providers"][0]["config"]["target"] == TARGET
    assert not [d for d in check_rts(tmp_path / "case.rts") if d.severity == "error"]


def test_a_column_error_points_at_the_data_item(tmp_path):
    from photontest.rts_check import check_rts

    path = write(tmp_path, HEAD + MULTI_LINE.replace("window = 3", "window = Missing") + STRATEGY)
    found = [d for d in check_rts(path) if d.severity == "error"]
    assert len(found) == 1, found
    item_line = path.read_text().splitlines().index("    MomZ: Column(") + 1
    assert (found[0].file, found[0].line) == (str(path), item_line)
    assert "'MomZ'" in found[0].message and "Missing" in found[0].message


INCLUDE = f"""Namespace: inc
Parameters:
    window: 4
Data:
    MomZ: Column(
        "{TARGET}",
        window = window)
"""


def test_a_multi_line_column_in_a_namespace_include(tmp_path):
    from photontest.rts_check import check_rts

    (tmp_path / "inc.rts").write_text(INCLUDE)
    path = write(tmp_path, HEAD + "\nInclude: inc.rts\n" + STRATEGY.replace("MomZ", "inc.MomZ"))
    cfg, notes = import_rts(path, read_bars=False)
    assert not errors(notes)
    spec = cfg["engine_options"]["feature_providers"][0]["config"]
    assert (spec["alias"], spec["params"]) == ("inc.MomZ", {"window": 4})
    assert not [d for d in check_rts(path) if d.severity == "error"]

    (tmp_path / "inc.rts").write_text(INCLUDE.replace("window = window", "window = Nope"))
    found = [d for d in check_rts(path) if d.severity == "error"]
    assert len(found) == 1, found
    assert (Path(found[0].file).name, found[0].line) == ("inc.rts", 5)
    assert "'inc.MomZ'" in found[0].message and "Nope" in found[0].message


def test_a_user_item_named_column_keeps_todays_behaviour(tmp_path):
    base = HEAD + "\nLibrary:\n    {name}: Arg1 * 2\n\nData:\n    X: {name}(C)\n" + STRATEGY.replace("MomZ", "X")
    cfg, notes = imported(tmp_path, base.format(name="Column"))
    reference, reference_notes = imported(tmp_path, base.format(name="Twice"))
    assert errors(notes) == errors(reference_notes) == []
    assert parse_rts_file(tmp_path / "case.rts").columns == {}
    assert "feature_providers" not in cfg["engine_options"]
    assert cfg["library"]["X"] == reference["library"]["X"]


# -- refusals -------------------------------------------------------------------------------------------------


def test_a_clock_word_column_name_is_refused_and_moves_nothing(tmp_path):
    text = HEAD + f'\nData:\n    DailyMom: Column("{TARGET}", window = 3)\n    Y: C * 2\n' + STRATEGY.replace(
        "MomZ", "Y")
    cfg, notes = imported(tmp_path, text)
    assert [e for e in errors(notes) if "'DailyMom'" in e and "runs on the test bar size only" in e], errors(notes)
    assert "Y" in cfg["library"] and not cfg.get("data_definitions")


@pytest.mark.parametrize("scope", ["    BarSize: Weekly\n", "    Session: Day\n"])
def test_a_column_on_another_clock_is_refused(tmp_path, scope):
    text = HEAD + "\nData:\n" + scope + f'    MomZ: Column("{TARGET}", window = 3)\n' + STRATEGY
    _, notes = imported(tmp_path, text)
    assert [e for e in errors(notes) if "'MomZ'" in e and "runs on the test bar size only" in e], errors(notes)


def test_a_column_above_a_barsize_line_is_fine(tmp_path):
    text = HEAD + MOMZ + "    BarSize: Weekly\n    W: C\n" + STRATEGY
    _, notes = imported(tmp_path, text)
    assert not [e for e in errors(notes) if "MomZ" in e], errors(notes)


@pytest.mark.parametrize("library, item", [
    ("", "    X: MomZ * 2\n"),
    ("\nLibrary:\n    L: MomZ + 1\n", "    X: L * 2\n"),
])
def test_a_clocked_data_item_reading_a_column_is_refused(tmp_path, library, item):
    text = HEAD + library + "\nData:\n    BarSize: Daily\n" + MOMZ.split("Data:\n")[1] + item + STRATEGY
    _, notes = imported(tmp_path, text)
    found = [e for e in errors(notes) if e.startswith("_portfolio.data.X")]
    assert found and "'MomZ'" in found[0], errors(notes)
    # The strategy reads MomZ directly: that is fine.
    assert not [e for e in errors(notes) if e.startswith("Trend")], errors(notes)


@pytest.mark.parametrize("entry", ["C > MomZ", "C > MA(C, 5) and Calm"])
def test_a_strategy_on_another_clock_reading_a_column_is_refused(tmp_path, entry):
    weekly = STRATEGY.replace("Strategy: Trend", "Strategy: Wk").replace(
        "C > MomZ and BarNum > 5", entry) + "    BarSize: Weekly\n"
    _, notes = imported(tmp_path, HEAD + MOMZ + "    Calm: MomZ > 0\n" + weekly)
    found = [e for e in errors(notes) if e.startswith("Wk.")]
    assert found and "'MomZ'" in found[0] and "Weekly" in found[0], errors(notes)
    assert "a strategy on the test bar size may read it" in found[0], found[0]


def test_a_strategy_whose_bar_size_is_the_test_bar_size_reads_a_column(tmp_path):
    _, notes = imported(tmp_path, HEAD + MOMZ + STRATEGY + "    BarSize: Daily\n")
    assert not errors(notes)


@pytest.mark.parametrize("other", [
    "\nLibrary:\n    MomZ: C * 0\n" + MOMZ,
    MOMZ + "\nLibrary:\n    MOMZ: C * 0\n",
    "\nParameters:\n    momz: 3\n" + MOMZ,
    MOMZ + "    momz: C * 2\n",
])
def test_a_column_name_reused_by_another_item_is_refused(tmp_path, other):
    path = write(tmp_path, HEAD + other + STRATEGY + SECOND)
    _, notes = import_rts(path, read_bars=False)
    assert [e for e in errors(notes) if "momz" in e.casefold()], errors(notes)
    with pytest.raises(ValueError, match="(?i)momz"):
        run_rts(path)


@pytest.mark.parametrize("line", ['        "a b": 1)', f'        "{TARGET}",'])
def test_quoted_text_on_a_continuation_line_starts_no_item(line):
    from photontest.rts_import import _validate_user_item_names

    assert _validate_user_item_names(["Data:", "    Foo: Max(C,", line]) == []


def test_a_strategy_on_another_clock_that_reads_no_column_is_fine(tmp_path):
    weekly = STRATEGY.replace("Strategy: Trend", "Strategy: Wk").replace("MomZ", "MA(C, 3)") + "    BarSize: Weekly\n"
    _, notes = imported(tmp_path, HEAD + MOMZ + STRATEGY + weekly)
    assert not [e for e in errors(notes) if "MomZ" in e], errors(notes)


def test_scan_with_a_column_is_refused(tmp_path):
    text = HEAD + MOMZ + "\nScan:\n    Filter: C > 0\n    Mom: MomZ\n"
    _, notes = imported(tmp_path, text, mode="scan")
    assert [e for e in errors(notes) if "'MomZ'" in e and "not available in -scan" in e], errors(notes)


@pytest.mark.parametrize("section", [
    '\nLibrary:\n    X: Column("m.n:f") > 0\n',
    '\nData:\n    X: 2 * Column("m.n:f")\n',
    '\nData:\n    X: Column("m.n:f") * 2\n',
    '\nGraphs:\n    G: Column("m.n:f")\n',
])
def test_column_anywhere_but_a_whole_data_item_is_refused(tmp_path, section):
    _, notes = imported(tmp_path, HEAD + section + STRATEGY.replace("MomZ", "C"))
    assert [e for e in errors(notes) if "whole Data item" in e], errors(notes)


def test_column_in_a_strategy_item_is_refused(tmp_path):
    _, notes = imported(tmp_path, HEAD + STRATEGY.replace("C > MomZ and", 'Column("m.n:f") > 0 and'))
    assert [e for e in errors(notes) if e.startswith("Trend.") and "whole Data item" in e], errors(notes)


def test_ensemble_inside_a_column_is_refused(tmp_path):
    _, notes = imported(tmp_path, HEAD + MOMZ.replace("window = 3", "window = Ensemble(3, 5)") + STRATEGY)
    assert [e for e in errors(notes) if "'MomZ'" in e and "Ensemble" in e], errors(notes)


def test_a_column_reading_an_ensemble_axis_is_refused(tmp_path):
    text = (HEAD + "\nParameters:\n    Win: 3, 5\n" + MOMZ.replace("window = 3", "window = Win")
            + STRATEGY + "    Ensemble: Win\n")
    _, notes = imported(tmp_path, text)
    assert [e for e in errors(notes) if "'MomZ'" in e and "Ensemble axis" in e], errors(notes)


def test_a_keyword_named_like_an_ensemble_axis_reads_nothing(tmp_path):
    text = (HEAD + "\nParameters:\n    window: 3, 5\n" + MOMZ
            + STRATEGY.replace("BarNum > 5", "BarNum > window") + "    Ensemble: window\n")
    cfg, notes = imported(tmp_path, text)
    assert not errors(notes)
    assert cfg["engine_options"]["feature_providers"][0]["config"]["params"] == {"window": 3}


# -- check, expand and MCP never import the target ------------------------------------------------------------


def test_check_expand_and_mcp_validation_never_import_the_target(tmp_path, monkeypatch, capsys):
    from photontest.cli import main
    from photontest.rts_check import check_rts
    from photontest.rts_expand import expand_rts
    from photontest_mcp.script_tools import script_tool

    module = "wp3_column_probe_never_imported"
    marker = tmp_path / "imported.txt"
    (tmp_path / f"{module}.py").write_text(f"open({str(marker)!r}, 'w').close()\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, module)
    text = HEAD + MOMZ.replace(TARGET, f"{module}:momentum") + "    Calm: MomZ > 0\n" + STRATEGY.replace(
        "BarNum > 5", "Calm")
    path = write(tmp_path, text)

    assert not [d for d in check_rts(path) if d.severity == "error"]
    assert main(["-check", str(path)]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert out[-2:] == ["PhotonTest additions (not RealTest): Column()", "check: ok. Prices and history are checked by the test."]
    expanded = expand_rts(path).splitlines()
    item = expanded.index(f'    MomZ: Column("{module}:momentum", window = 3)')
    assert expanded[item - 1].startswith("    // not RealTest: Column()")
    assert script_tool("check_script", {"path": str(path)}, [tmp_path])["ok"] is True
    assert module not in sys.modules and not marker.exists()


def test_check_plain_script_output_is_unchanged(tmp_path, capsys):
    from photontest.cli import main

    path = write(tmp_path, HEAD + "\nData:\n    MomZ: MA(C, 3)\n" + STRATEGY)
    assert main(["-check", str(path)]) == 0
    assert capsys.readouterr().out == "check: ok. Prices and history are checked by the test.\n"


# -- runs -----------------------------------------------------------------------------------------------------


def _trades(result) -> pd.DataFrame:
    return pd.DataFrame(result.results[0]["trades"])


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_a_column_trades_like_the_same_formula(tmp_path, core):
    # Offsets, indicators and ranks over a column, in Library items and strategies.
    reads = (STRATEGY.replace("ExitRule: C < MomZ", "ExitRule: C < MomZ[1] or Fast < MomZ")
             + SECOND.replace("BarNum > 5", "BarNum > 5 and RankLow <= 2"))
    items = "    Fast: MA(MomZ, 2)\n    RankLow: #Rank MomZ / C\n"
    column = run_rts(write(tmp_path, HEAD + MOMZ + items + reads), engine_options={"core": core})
    formula = run_rts(write(tmp_path, HEAD + "\nData:\n    MomZ: MA(C, 3)\n" + items + reads, name="formula.rts"),
                      engine_options={"core": core})
    assert len(_trades(column)) > 20
    pd.testing.assert_frame_equal(_trades(column), _trades(formula))
    assert column.core_path == ("rust" if core == "rust_only" else "python"), column.core_fallback


def _spy(monkeypatch) -> list[tuple[str, dict]]:
    import photontest.columns as columns

    seen: list[tuple[str, dict]] = []
    original = columns.script_column_provider

    def spy(config):
        seen.append((config["alias"], dict(config["params"])))
        return original(config)

    monkeypatch.setattr(columns, "script_column_provider", spy)
    return seen


OTHER = dict(Column(TARGET, alias="Other", window=5))


def test_caller_providers_are_added_to_script_columns(tmp_path, monkeypatch):
    seen = _spy(monkeypatch)
    run_rts(write(tmp_path, HEAD + MOMZ + STRATEGY + SECOND), engine_options={"feature_providers": [OTHER]})
    assert {alias for alias, _ in seen} == {"MomZ", "Other"}


def test_merged_engine_options_keep_script_columns_first():
    from photontest.realtest_execution import _merged_engine_options

    script = dict(Column(TARGET, alias="MomZ", window=3))
    merged = _merged_engine_options({"engine_options": {"feature_providers": [script]}}, {},
                                    {"feature_providers": [OTHER]})
    assert merged["feature_providers"] == [script, OTHER]
    plain = _merged_engine_options({"engine_options": {}}, {}, {"feature_providers": [OTHER]})
    assert plain["feature_providers"] == [OTHER]


@pytest.mark.parametrize("empty", [None, ""])
def test_an_empty_caller_provider_setting_keeps_script_columns(tmp_path, empty):
    from photontest.realtest_execution import _merged_engine_options

    script = dict(Column(TARGET, alias="MomZ", window=3))
    given = {"feature_providers": empty}
    merged = _merged_engine_options({"engine_options": {"feature_providers": [script]}},
                                    {"engine_options": given}, given)
    assert merged["feature_providers"] == [script]

    # Without MomZ both runs stop on an unknown name.
    text = HEAD + "\nParameters:\n    Win: from 2 to 3 step 1 {x}\n" + MOMZ.replace("window = 3", "window = Win")
    path = write(tmp_path, text + STRATEGY + SECOND)
    assert len(_trades(run_rts(path, engine_options=given))) > 0
    assert len(run_rts(path, mode="optimize", engine_options=given).tables["testlist"]) == 2


def test_causal_check_off_shows_in_the_run_notes(tmp_path, monkeypatch, capsys):
    import json

    from photontest.app_services.services.data_catalog import DataCatalog
    from photontest.cli import main
    from photontest_mcp.desk_bridge import DeskBridge
    from photontest_mcp.server import PhotonTestMCPServer

    note = "look-ahead checks are off for script columns 'MomZ' (causal_check = \"off\")"
    off = MOMZ.replace("window = 3", 'window = 3, causal_check = "off"')
    path = write(tmp_path, HEAD + off + STRATEGY + SECOND)
    assert note in run_rts(path).notes
    assert main(["-test", str(path)]) == 0
    assert f"info: {note}" in capsys.readouterr().out.splitlines()
    assert main(["-test", str(path), "--json"]) == 0
    assert note in json.loads(capsys.readouterr().out)["notes"]
    monkeypatch.setattr(DeskBridge, "discover", lambda: None)
    server = PhotonTestMCPServer()
    server.session._data_catalog = DataCatalog([str(tmp_path)])
    response = server.handle_tool_call("run_rts_script", {"path": str(path)})
    assert response["success"] and note in response["result"]["notes"], response
    assert note in run_rts(path, mode="orders", output_dir=tmp_path / "out").notes

    optimize = write(tmp_path, HEAD + "\nParameters:\n    Q: from 5 to 6 step 1 {x}\n" + off
                     + STRATEGY.replace("Quantity: 10", "Quantity: Q") + SECOND, name="optimize.rts")
    assert note in run_rts(optimize, mode="optimize").notes
    assert not [line for line in run_rts(write(tmp_path, HEAD + MOMZ + STRATEGY + SECOND)).notes
                if "look-ahead" in line]


def test_optimize_gives_each_candidate_its_parameter_and_keeps_caller_columns(tmp_path, monkeypatch):
    seen = _spy(monkeypatch)
    text = (HEAD + "\nParameters:\n    Win: from 2 to 4 step 1 {x}\n" + MOMZ.replace("window = 3", "window = Win")
            + STRATEGY + SECOND)
    run_rts(write(tmp_path, text), mode="optimize", engine_options={"feature_providers": [OTHER]})
    assert sorted(params["window"] for alias, params in seen if alias == "MomZ") == [2, 3, 4]
    assert len([alias for alias, _ in seen if alias == "Other"]) == 3


# -- parquet value files --------------------------------------------------------------------------------------


def _value_file_script(tmp_path: Path, value_file: str) -> Path:
    (tmp_path / "prices.csv").write_text(
        "Date,Symbol,Open,High,Low,Close,Volume\n"
        "2024-01-02,AAA,10,11,9,10,100\n"
        "2024-01-03,AAA,10,11,9,10,100\n")
    source = tmp_path / "case.rts"
    source.write_text(
        "Import:\n    DataSource: CSV\n    CSVFields: Date,Symbol,Open,High,Low,Close,Volume\n"
        "    CSVFile: prices.csv\n"
        "\nSettings:\n    StartDate: 2024-01-02\n    EndDate: 2024-01-03\n"
        f"\nData:\n    DataValueFile: {value_file}\n    Tick: #DataValueFile #DVFFill\n"
        "\nStrategy: S\n    EntrySetup: C > 0\n    ExitRule: 0\n")
    return source


@pytest.mark.parametrize("delist", [20240103, "2024-01-03", pd.Timestamp("2024-01-03")])
def test_a_parquet_value_file_keeps_its_delisting_evidence(tmp_path, delist):
    pytest.importorskip("pyarrow")
    specs = tmp_path / "specs.parquet"
    pd.DataFrame({"Date": [pd.Timestamp("2024-01-02")], "Symbol": ["AAA"], "Tick": [0.01],
                  "DelistDate": [delist]}).to_parquet(specs, index=False)
    cfg, notes = import_rts(_value_file_script(tmp_path, "specs.parquet"))
    assert not errors(notes)
    facts = cfg["engine_options"]["instrument_metadata_by_symbol"]["AAA"]
    assert (facts["delist_date"], facts["delisting_source"]) == ("2024-01-03", str(specs.resolve()))


def test_a_parquet_value_file_without_delisting_imports(tmp_path):
    pytest.importorskip("pyarrow")
    pd.DataFrame({"Date": ["2024-01-02"], "Symbol": ["AAA"], "Tick": [0.01]}).to_parquet(
        tmp_path / "specs.pq", index=False)
    cfg, notes = import_rts(_value_file_script(tmp_path, "specs.pq"))
    assert not errors(notes)
    assert not cfg["engine_options"].get("instrument_metadata_by_symbol")


def test_a_parquet_value_file_without_pyarrow_still_imports(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    pd.DataFrame({"Date": ["2024-01-02"], "Symbol": ["AAA"], "Tick": [0.01], "DelistDate": ["2024-01-03"]}).to_parquet(
        tmp_path / "specs.parquet", index=False)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    cfg, notes = import_rts(_value_file_script(tmp_path, "specs.parquet"))
    assert not errors(notes)
    assert not cfg["engine_options"].get("instrument_metadata_by_symbol")
