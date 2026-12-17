"""RTS recipes retain their meaning through the managed research path."""
import json

import pandas as pd
import pytest

from photontest.app_services.adapters.photontest_adapter import load_data
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.domain.portfolio_config import PortfolioConfig
from photontest.loader import load
from photontest.realtest_source_models import RealTestSourceModel
from photontest.rts_import import parse_rts_file


def write_recipe(tmp_path, imports, settings=""):
    path = tmp_path / "case.rts"
    path.write_text(f"""Import:
    DataSource: CSV
{imports}
Settings:
    AccountSize: 100000
{settings}
Strategy: S
    EntrySetup: C[1] > 0
    ExitRule: BarsHeld >= 1
    Quantity: 1
    QtyType: Shares
    QtyRound: 0
    MaxPositions: 1
    Commission: 0
    Slippage: 0
    Compounded: False
""")
    return path


def managed_frame(config):
    restored = PortfolioConfig.from_dict(config.to_dict())
    opts = {**restored.engine_options, "use_portfolio_config": True,
            "portfolio_config_json": json.dumps(restored.to_dict())}
    return load_data(RunSpec(restored.name, restored.data_source,
                            restored.start_date, restored.end_date,
                            engine_options=opts))


def test_ordered_import_lists_and_paths_survive_source_round_trip(tmp_path):
    source = write_recipe(tmp_path, """    DataPath: first
    IncludeList: AAA
    IncludeList: BBB
    ExcludeList: CCC
    DataPath: second
    CSVDelim: Tab
    CSVDelim: Comma""")
    model = parse_rts_file(source).source_model
    restored = RealTestSourceModel.from_dict(model.to_dict())
    recipe = {k.casefold(): v for k, v in restored.import_sources[0].items()}
    assert recipe["includelist"] == ["AAA", "BBB"]
    assert recipe["excludelist"] == ["CCC"]
    assert recipe["datapath"] == ["first", "second"]
    assert recipe["csvdelim"] == "Comma"


def test_managed_headerless_positional_fields_and_import_only_admission(tmp_path):
    (tmp_path / "bars.csv").write_text("""20250106,aaa,103,104,100,101,1000
20250107,aaa,113,114,110,111,1000
20250108,aaa,123,124,120,121,1000
20250109,aaa,133,134,130,131,1000
20250110,aaa,143,144,140,141,1000
""")
    source = write_recipe(tmp_path, """    CSVFile: bars.csv
    CSVFields: Date, Symbol, Close, High, Low, Open, Volume
    StartDate: 2025-01-07
    EndDate: 2025-01-09
    BarSize: Daily""")
    config = load(source)
    frame = managed_frame(config)
    assert frame.index.get_level_values("symbol").unique().tolist() == ["AAA"]
    assert frame.index.get_level_values("date").tolist() == list(pd.date_range("2025-01-07", "2025-01-09"))
    assert frame["O"].tolist() == [111, 121, 131]
    assert frame["C"].tolist() == [113, 123, 133]


def test_bound_folder_and_tagged_list_round_trip(tmp_path):
    folder = tmp_path / "actual"
    folder.mkdir()
    for symbol, price in [("AAA", 100), ("BBB", 200)]:
        (folder / f"{symbol}.csv").write_text(
            "Date,Open,High,Low,Close,Volume\n" +
            "".join(f"2025-01-{day:02d},{price},{price},{price},{price},100\n" for day in range(6, 11)))
    symbols = tmp_path / "actual.txt"
    symbols.write_text("AAA\nBBB\n")
    source = write_recipe(tmp_path, """    DataPath: prices
    CSVFields: Date,Open,High,Low,Close,Volume
    IncludeList: universe.txt {"U"}
    ExcludeList: BBB
    BarSize: Daily""", "    StartDate: Earliest\n    EndDate: Latest")
    config = load(source, file_bindings={"prices": folder, "universe.txt": symbols})
    assert config.include_lists["U"] == ["AAA", "BBB"]
    frame = managed_frame(config)
    assert frame.index.get_level_values("symbol").unique().tolist() == ["AAA"]
    assert frame["C"].tolist() == [100] * 5


@pytest.mark.parametrize("tail", [1, 1000])
def test_excludeif_refusal_survives_future_price_perturbation(tmp_path, tail):
    (tmp_path / "bars.csv").write_text(
        "Date,Symbol,Open,High,Low,Close,Volume\n"
        f"2025-01-06,AAA,10,10,10,10,100\n2025-01-10,AAA,{tail},{tail},{tail},{tail},100\n")
    source = write_recipe(tmp_path, "    CSVFile: bars.csv\n    ExcludeIf: C < 10")
    from photontest.config_schema import ConfigError
    with pytest.raises(ConfigError, match="ExcludeIf"):
        load(source)


@pytest.mark.parametrize("order,token", [
    ("MDY", "01/07/2025"), ("DMY", "07/01/2025"),
    ("MDY", "01/07/25"), ("DMY", "07-Jan-25"),
    ("DMY", "07-jAn-2025"), ("MDY", "20250107"),
])
def test_authored_settings_date_spellings_preserve_warmup(tmp_path, order, token):
    (tmp_path / "bars.csv").write_text(
        "Date,Symbol,Open,High,Low,Close,Volume\n" +
        "".join(f"2025-01-{day:02d},AAA,100,100,100,100,100\n" for day in range(6, 11)))
    source = write_recipe(tmp_path, "    CSVFile: bars.csv\n    BarSize: Daily",
                          f"    DateInput: {order}\n    StartDate: {token}\n    EndDate: Latest")
    config = load(source)
    assert config.start_date == "2025-01-06"
    assert config.end_date == "2025-01-10"
    assert config.engine_options["analysis_start"] == "2025-01-07"
    assert len(managed_frame(config)) == 5


def test_parent_and_child_keep_separate_headerless_date_recipes(tmp_path):
    from photontest.app_services.adapters.photontest_adapter import load_timeframe_sources
    from photontest.app_services.services.run_spec_builder import build_run_spec_from_portfolio
    (tmp_path / "daily.csv").write_text(
        "06/01/2025,AAA,100,101,99,103,100\n07/01/2025,AAA,110,111,109,113,100\n")
    (tmp_path / "fine.csv").write_text(
        "20250107,09:00,AAA,121,122,120,123,100\n")
    source = write_recipe(tmp_path, '''    CSVFile: daily.csv
    CSVFields: Date,Symbol,Close,High,Low,Open,Volume
    CSVDateFmt: DMY
    BarSize: Daily
    DataSource: CSV
    Parent: "D"
    CSVFile: fine.csv
    CSVFields: Date,Time,Symbol,Open,High,Low,Close,Volume
    BarSize: Hourly''', "    StartDate: 2025-01-07\n    EndDate: 2025-01-07")
    source.write_text(source.read_text().replace("DataSource: CSV\n", 'DataSource: CSV {"D"}\n', 1))
    config = load(source)
    spec, _, errors = build_run_spec_from_portfolio(config)
    assert not errors
    parent = load_timeframe_sources(spec)["1d"]
    child = load_data(spec)
    assert parent["O"].tolist() == [103, 113]
    assert parent.index.get_level_values("date").min() == pd.Timestamp("2025-01-06")
    assert child["O"].tolist() == [121]
    assert child.attrs["timeframe"] == "1h"


def test_interleaved_file_folder_priority_is_refused(tmp_path):
    from photontest.config_schema import ConfigError
    source = write_recipe(tmp_path, "    DataPath: first\n    CSVFile: bars.csv\n    DataPath: second")
    with pytest.raises(ConfigError, match="Interleaved DataPath/CSVFile"):
        load(source)


def test_undated_parquet_binding_does_not_scan_csv_admission(tmp_path, monkeypatch):
    panel = tmp_path / "panel.parquet"
    panel.touch()
    source = write_recipe(tmp_path, "    CSVFile: prices.csv\n    BarSize: Hourly")

    def unexpected_read(*args, **kwargs):
        pytest.fail("An undated Parquet binding must not inspect the panel for CSV admission")

    monkeypatch.setattr(pd, "read_parquet", unexpected_read)
    config = load(source, file_bindings={"prices.csv": panel})
    assert config.data_source == str(panel)
    assert "analysis_start" not in config.engine_options
