"""Composition remains shared with CSV/DATA imports and RTS Scan execution."""
import json

import pytest

from photontest.app_services.adapters.photontest_adapter import load_data
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.domain.portfolio_config import PortfolioConfig
from photontest.loader import load
from photontest.realtest_execution import run_rts
from photontest.rts_import import import_rts, parse_rts_text


def test_included_csv_recipe_retains_ordered_lists_syminfo_and_events(tmp_path):
    child = tmp_path / 'inputs'
    child.mkdir()
    (child / 'universe.txt').write_text('AAA\n')
    (child / 'bars.csv').write_text(
        '07/01/2025,AAA,10,11,9,10,100\n07/01/2025,BBB,20,21,19,20,100\n')
    (child / 'first.csv').write_text('Symbol,Sector,Shares\nAAA,Tech,7\nBBB,Tech,8\n')
    (child / 'second.csv').write_text('Symbol,Exchange\nAAA,NYSE\nBBB,NASDAQ\n')
    (child / 'events.csv').write_text('Symbol,Date,Type,Value,Time\nAAA,2025-01-07,7,3,before_open\n')
    (child / 'recipe.rts').write_text('''Import:
    DataSource: CSV
    CSVFile: ?scriptpath?/bars.csv
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    CSVDateFmt: DMY
    IncludeList: universe.txt {"Core"}
    IncludeList: AAA,BBB {"Core"}
    SymInfoFile: ?scriptpath?/first.csv
    SymInfo: ?scriptpath?/second.csv
    EventListFile: ?scriptpath?/events.csv
    BarSize: Daily
''')
    source = tmp_path / 'root.rts'
    source.write_text('''Namespace: research
TestInclude: inputs/recipe.rts
Namespace: none
Settings:
    DateInput: DMY
    StartDate: 07/01/2025
    EndDate: 07/01/2025
Strategy: Demo
    EntrySetup: InList("research.Core") and Event(7) > 0 and InfoShares > 0
    Quantity: 1
''')
    config = load(source)
    assert config.engine_options['analysis_start'] == '2025-01-07'
    restored = PortfolioConfig.from_dict(json.loads(json.dumps(config.to_dict())))
    spec = RunSpec(restored.name, restored.data_source, restored.start_date, restored.end_date,
                   engine_options={**restored.engine_options, 'realtest_source': restored.realtest_source,
                       'use_portfolio_config': True, 'portfolio_config_json': json.dumps(restored.to_dict())})
    frame = load_data(spec)
    assert frame.index.get_level_values('symbol').tolist() == ['AAA', 'BBB']
    model = restored.realtest_source
    assert [item['symbols'] for item in model['ordered_include_lists']] == [['AAA'], ['AAA', 'BBB']]
    assert [item['name'] for item in model['ordered_include_lists']] == ['research.Core'] * 2
    recipe = model['import_sources'][0]
    assert recipe['SymInfoFile'] == [str(child / 'first.csv'), str(child / 'second.csv')]
    assert recipe['EventListFile'] == [str(child / 'events.csv')]
    assert frame['InfoShares'].tolist() == [7, 8]


def test_scan_composition_uses_mode_constants_library_calls_and_source_reuse(tmp_path):
    child = tmp_path / 'scan.rts'
    child.write_text('''Library:
    DoubleValue: Arg1 * 2
Scan:
    Close: DoubleValue(C)
    Witness: ?StartDate = 20250107 and ?RunMode = "scan"
''')
    csv = tmp_path / 'bars.csv'
    csv.write_text('Date,Symbol,Open,High,Low,Close,Volume\n2025-01-07,AAA,10,11,9,10,100\n')
    source = tmp_path / 'root.rts'
    source.write_text('''#ifdef test
Include: missing.rts
#endif
ScanInclude: scan.rts
ScanSettings:
    DataFile: ?datapath?/bars.rtd
    StartDate: 2025-01-07
    EndDate: 2025-01-07
''')
    result = run_rts(source, mode='scan', file_bindings={'?datapath?/bars.rtd': csv})
    assert result.tables['scan']['Close'].tolist() == [20]
    assert result.tables['scan']['Witness'].tolist() == [1]


def test_unnamed_csv_source_preserves_authored_placeholder_and_list_order(tmp_path):
    csv = tmp_path / 'bars.csv'
    csv.write_text('Date,Symbol,Open,High,Low,Close,Volume\n2025-01-07,AAA,10,11,9,10,100\n')
    source = tmp_path / 'root.rts'
    source.write_text('''Import:
    CSVFile: ?scriptpath?/bars.csv
    IncludeList: AAA
    IncludeList: BBB
Strategy: Demo
    EntrySetup: C > 0
    Quantity: 1
''')
    config, _ = import_rts(source)
    assert config['data_source'] == str(csv)
    assert config['realtest_source']['import_sources'][0]['CSVFile'] == '?scriptpath?/bars.csv'
    assert config['realtest_source']['import_sources'][0]['IncludeList'] == ['AAA', 'BBB']


def test_regular_scan_labels_and_projections_keep_existing_scanner_contract():
    script = parse_rts_text('''Data:
    feature: C
Scan:
    feature: feature
    Close: feature
''', mode='scan')
    assert not [note for note in script.source_notes if note.level == 'error']
    invalid = parse_rts_text('Data:\n    feature: 1\nResults:\n    feature: 2\n')
    assert any('different section type' in note.message for note in invalid.source_notes)


@pytest.mark.parametrize('selected', ['first', 'second'])
def test_selected_import_recipe_keeps_its_own_authored_path_overlay(tmp_path, selected):
    for name in ['first', 'second']:
        (tmp_path / f'{name}.csv').write_text(
            'Date,Symbol,Open,High,Low,Close,Volume\n2025-01-07,AAA,10,11,9,10,100\n')
    source = tmp_path / 'root.rts'
    source.write_text('''Import:
    DataSource: CSV
    CSVFile: ?scriptpath?/first.csv
    SaveAs: ?scriptpath?/first.rtd
    DataSource: CSV
    CSVFile: ?scriptpath?/second.csv
    SaveAs: ?scriptpath?/second.rtd
Settings:
    DataFile: ?scriptpath?/second.rtd
Strategy: Demo
    EntrySetup: C > 0
    Quantity: 1
'''.replace('DataFile: ?scriptpath?/second.rtd', f'DataFile: ?scriptpath?/{selected}.rtd'))
    config, notes = import_rts(source)
    assert not [note for note in notes if note.level == 'error']
    assert config['data_source'] == str(tmp_path / f'{selected}.csv')
    recipe, = config['realtest_source']['import_sources']
    assert recipe['CSVFile'] == f'?scriptpath?/{selected}.csv'
    assert recipe['SaveAs'] == f'?scriptpath?/{selected}.rtd'
    assert config['realtest_source']['import_settings']['csv_file'] == f'?scriptpath?/{selected}.csv'


def test_repeated_syminfo_expanded_binding_stays_bound(tmp_path):
    (tmp_path / 'bars.csv').write_text(
        'Date,Symbol,Open,High,Low,Close,Volume\n2025-01-07,AAA,10,11,9,10,100\n')
    bound = tmp_path / 'actual.csv'
    bound.write_text('Symbol,Shares\nAAA,7\n')
    (tmp_path / 'second.csv').write_text('Symbol,Exchange\nAAA,NYSE\n')
    source = tmp_path / 'root.rts'
    source.write_text('''Import:
    DataSource: CSV
    CSVFile: bars.csv
    SymInfoFile: ?scriptpath?/native.csv
    SymInfo: ?scriptpath?/second.csv
Strategy: Demo
    EntrySetup: InfoShares > 0
    Quantity: 1
''')
    config, notes = import_rts(source, file_bindings={str(tmp_path / 'native.csv'): bound})
    assert not [note for note in notes if note.level == 'error']
    assert config['realtest_source']['import_sources'][0]['SymInfoFile'] == [
        str(bound), str(tmp_path / 'second.csv')]


def test_root_composed_file_inputs_remain_runnable_after_config_round_trip(tmp_path):
    prices = tmp_path / 'prices'
    prices.mkdir()
    for symbol in ['AAA', 'BBB']:
        (prices / f'{symbol}.csv').write_text('Date,Open,High,Low,Close,Volume\n2025-01-07,10,11,9,10,100\n')
    (tmp_path / 'universe.txt').write_text('AAA\nBBB\n')
    (tmp_path / 'excluded.txt').write_text('BBB\n')
    (tmp_path / 'info.csv').write_text('Symbol,Shares\nAAA,7\nBBB,8\n')
    (tmp_path / 'events.csv').write_text('Symbol,Date,Type,Value,Time\nAAA,2025-01-07,7,3,before_open\n')
    source = tmp_path / 'root.rts'
    source.write_text('''Import:
    DataSource: CSV
    DataPath: ?scriptpath?/prices
    CSVFields: Date,Open,High,Low,Close,Volume
    IncludeList: ?scriptpath?/universe.txt {"Core"}
    ExcludeList: ?scriptpath?/excluded.txt
    SymInfoFile: ?scriptpath?/info.csv
    EventListFile: ?scriptpath?/events.csv
    BarSize: Daily
Settings:
    StartDate: 2025-01-07
    EndDate: 2025-01-07
Strategy: Demo
    EntrySetup: InfoShares > 0 and Event(7) > 0 and InList("Core")
    Quantity: 1
''')
    config = PortfolioConfig.from_dict(json.loads(json.dumps(load(source).to_dict())))
    spec = RunSpec(config.name, config.data_source, config.start_date, config.end_date,
                   engine_options={**config.engine_options, 'realtest_source': config.realtest_source,
                       'use_portfolio_config': True, 'portfolio_config_json': json.dumps(config.to_dict())})
    frame = load_data(spec)
    assert frame.index.get_level_values('symbol').tolist() == ['AAA']
    assert frame['InfoShares'].tolist() == [7]
