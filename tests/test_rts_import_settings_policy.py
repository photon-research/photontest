from pathlib import Path
import re

import pytest

from photontest.config_schema import ConfigError
from photontest.loader import load
from photontest.realtest_source_models import RealTestSourceModel
from photontest.rt_audit import audit_rts_file
from photontest.rts_import import RTS_SETTINGS_POLICY, import_rts, parse_rts_text

STRATEGY = 'Strategy: S\n    EntrySetup: C > 0\n    ExitRule: BarsHeld > 1\n'


def write_script(tmp_path, text):
    path = tmp_path / 'case.rts'
    path.write_text(text + ('\n' + STRATEGY if not re.search(r'^Strategy:', text, re.M) else ''))
    return path


@pytest.mark.parametrize('section', ['ScanSettings', 'OptimizeSettings', 'OrderSettings'])
def test_inactive_modes_cannot_overwrite_settings_or_strategy(tmp_path, section):
    path = write_script(tmp_path, 'Settings:\n    AccountSize: 100\n' + STRATEGY + f'{section}:\n    AccountSize: 300\n')
    script = parse_rts_text(path.read_text())
    assert script.source_model.execution_settings.account_size == '100'
    assert 'AccountSize' not in script.strategies[0].fields
    assert script.source_model.execution_settings.mode_fields[section] == {'AccountSize': '300'}
    cfg, notes = import_rts(path)
    assert cfg['initial_capital'] == 100
    assert not [n for n in notes if n.level == 'error']
    assert any(section in n.message and 'ignored' in n.message for n in notes)
    assert RealTestSourceModel.from_dict(script.source_model.to_dict()) == script.source_model


def test_testsettings_after_strategy_is_a_boundary_and_applied(tmp_path):
    path = write_script(tmp_path, 'Settings:\n    AccountSize: 100\n' + STRATEGY + 'TestSettings:\n    AccountSize: 300\n')
    script = parse_rts_text(path.read_text())
    assert 'AccountSize' not in script.strategies[0].fields
    cfg, notes = import_rts(path)
    assert cfg['initial_capital'] == 300
    assert not [n for n in notes if n.level == 'error']
    load(path)


@pytest.mark.parametrize('blocks,expected', [
    ('Settings:\n    AccountSize: 100\nSettings:\n    AccountSize: 300\n', 300),
    ('ScanSettings:\n    AccountSize: 300\nSettings:\n    AccountSize: 100\n', 100),
    ('Settings:\n    AccountSize: 100\nScanSettings:\n    AccountSize: 100\nScanSettings:\n    AccountSize: 300\n', 100),
    ('Settings:\n    AccountSize: 100\nTestSettings:\n    AccountSize: 200\nTestSettings:\n    AccountSize: 300\n', 300),
    ('TestSettings:\n    AccountSize: 300\nSettings:\n    AccountSize: 100\n', 100),
    ('Settings:\n    AccountSize: 100\nTestSettings:\n    AccountSize: 300\nSettings:\n    AccountSize: 200\n', 200),
    ('Settings:\n    AccountSize: 100\nOptimizeSettings:\n    AccountSize: 300\nOptimizeSettings:\n    AccountSize: 400\n', 100),
    ('settings:\n    AccountSize: 100\nTESTSETTINGS:\n    accountsize: 200\ntestsettings:\n    ACCOUNTSIZE: 300\n', 300),
])
def test_native_source_order_and_repeated_settings(tmp_path, blocks, expected):
    path = write_script(tmp_path, blocks)
    assert import_rts(path)[0]['initial_capital'] == expected
    load(path)


def test_testsettings_dates_and_clock_use_existing_mapping(tmp_path):
    path = write_script(tmp_path, 'Settings:\n    StartDate: 20200101\n    BarSize: Daily\n'
                        'TestSettings:\n    StartDate: 20200201\n    EndDate: 20200301\n    BarSize: Hourly\n')
    cfg, notes = import_rts(path)
    assert cfg['start_date'] == '2020-02-01'
    assert cfg['end_date'] == '2020-03-01'
    assert cfg['engine_options']['timeframe'] == '1h'
    assert not [n for n in notes if n.level == 'error']


def test_testsettings_invalid_mapped_value_is_refused_in_audit(tmp_path):
    path = write_script(tmp_path, 'TestSettings:\n    AccountSize: -1\n')
    with pytest.raises(ConfigError, match='AccountSize'):
        load(path)
    findings = [f for f in audit_rts_file(path).findings if f.construct == 'AccountSize']
    assert findings
    assert all(f.compatibility_class == 'unsupported' for f in findings)


@pytest.mark.parametrize('key', ['Ambiguity', 'QtyRound', 'Compounded', 'PriceRound', 'MarkToMarket'])
def test_native_rejected_strategy_settings_are_clear_errors(tmp_path, key):
    with pytest.raises(ConfigError, match='unrecognized setting name'):
        load(write_script(tmp_path, f'Settings:\n    {key}: 1\n'))


# Prices and MinOrder are PhotonTest extensions that need a catalog dataset; their import, audit (recipe-required)
# and load paths are covered in tests/test_prices_dataset.py and tests/test_min_order.py.
@pytest.mark.parametrize('key,policy', [(k, v) for k, v in RTS_SETTINGS_POLICY.items()
                                        if k not in {'Prices', 'MinOrder'}])
def test_policy_per_key_in_import_loader_and_audit(tmp_path, key, policy):
    outcome, _reason = policy
    values = {'AccountSize': '100', 'BarSize': 'Daily', 'StartDate': '20200101',
              'EndDate': '20201231', 'AllowSameName': 'True', 'DateSym': 'AAA', 'NumBars': '1',
              'DaysPerYear': '252', 'CashIntPct': '0', 'MarginIntPct': '0',
              'ShortLoanIntPct': '0', 'ShortPrcdsIntPct': '0', 'AccountType': 'Margin', 'DateInput': 'MDY',
              'Calendar': 'NYSE', 'Currency': 'EUR', 'CommCurrency': 'Account'}
    prices = tmp_path / 'prices.csv'
    prices.write_text('date,symbol,O,H,L,C,V\n2020-01-01,AAA,1,1,1,1,1\n')
    values['DataFile'] = str(prices)
    values['RiskFreeRateSym'] = 'AAA'
    context = (f'    DataFile: {prices}\n    StartDate: 20200101\n    EndDate: 20200101\n'
               if key in {'DateSym', 'NumBars', 'DateInput', 'RiskFreeRateSym'} else
               '    Currency: EUR\n' if key in {'CommCurrency', 'CurrencyCost'} else '')
    body = f'Settings:\n{context}    {key}: {values.get(key, "1")}\n'
    if key == 'RiskFreeRateSym':
        body += '\n' + STRATEGY + '    Compounded: True\n'
    path = write_script(tmp_path, body)
    _cfg, notes = import_rts(path)
    key_notes = [n for n in notes if n.path == f'_portfolio.settings.{key}']
    assert key_notes
    assert any(('refused' if outcome == 'error' else outcome) in n.message for n in key_notes)
    report = audit_rts_file(path)
    findings = [f for f in report.findings if f.construct == key and f.path == f'_portfolio.settings.{key}']
    assert len(findings) == 1
    assert findings[0].compatibility_class == {'applied': 'first-class', 'ignored': 'translated', 'error': 'unsupported'}[outcome]
    if outcome == 'error':
        with pytest.raises(ConfigError, match=key):
            load(path)
    else:
        load(path)


def test_policy_covers_guide_inventory():
    # The RealTest manual is a third-party document and is not in this repository; supply a copy to run this.
    path = Path(__file__).resolve().parents[1] / 'docs/realtest_guide.txt'
    if not path.is_file():
        pytest.skip('RealTest manual (docs/realtest_guide.txt) is not in this checkout')
    guide = path.read_text()
    inventory = guide.split('17.17.2. Settings\n')[1].split('17.17.3. Import Specification')[0]
    keys = re.findall(r'^([A-Za-z]+) - ', inventory, re.M)
    assert len(keys) == 49
    assert set(keys) <= RTS_SETTINGS_POLICY.keys()


@pytest.mark.parametrize('key', ['SaveMadeUpAs', 'AcountSize'])
def test_unknown_settings_fail(tmp_path, key):
    path = write_script(tmp_path, f'Settings:\n    {key}: 1\n')
    with pytest.raises(ConfigError, match='unknown RealTest setting'):
        load(path)
    assert any(f.construct == key and f.compatibility_class == 'unsupported' for f in audit_rts_file(path).findings)


def test_invalid_applied_value_is_reported_refused(tmp_path):
    path = write_script(tmp_path, 'Settings:\n    AccountSize: -1\n')
    report = audit_rts_file(path)
    finding = next(f for f in report.findings if f.construct == 'AccountSize')
    assert finding.compatibility_class == 'unsupported'
    assert 'refused' in finding.message
    assert not any(n.path.endswith('.AccountSize') and 'applied' in n.message for n in report.import_notes)


@pytest.mark.parametrize('block', ['TestData:\n', 'TestData:\n    ReportOnly: S.M2M\n'])
def test_empty_or_unreferenced_testdata_is_preserved_with_ignored_note(tmp_path, block):
    path = write_script(tmp_path, block)
    load(path)
    assert any('TestData ignored' in n.message for n in import_rts(path)[1])
    model = parse_rts_text(path.read_text()).source_model
    assert RealTestSourceModel.from_dict(model.to_dict()) == model
    assert any(f.construct == 'TestData' and 'ignored' in f.message for f in audit_rts_file(path).findings)


@pytest.mark.parametrize('definitions,quantity,chain', [
    ('', 'core_pnl', 'core_pnl'),
    ('Library:\n    size: Core_Pnl * 2\n', 'size', 'size -> Core_Pnl'),
    ('Data:\n    alias: core_pnl\nLibrary:\n    size: alias\n', 'size', 'size -> alias -> core_pnl'),
])
def test_testdata_trading_dependencies_are_named_even_with_disabled_gate(tmp_path, definitions, quantity, chain):
    path = tmp_path / 'dependency.rts'
    path.write_text('TestData:\n    core_pnl: Combined(S.M2M)\n' + definitions +
                    f'Strategy: S\n    EntrySetup: False\n    Quantity: {quantity}\n    QtyType: Shares\n')
    with pytest.raises(ConfigError, match=re.escape('S.Quantity -> ' + chain)):
        load(path)
    report = audit_rts_file(path)
    assert any(f.construct == 'TestData' and f.compatibility_class == 'unsupported' and chain in f.message for f in report.findings)
    assert not any('TestData ignored' in f.message for f in report.findings)


def test_scoped_runtime_and_symbol_names_are_not_testdata_dependencies(tmp_path):
    path = write_script(tmp_path, 'TestData:\n    Equity: S.Equity\n    BTC: S.M2M\n')
    path.write_text(path.read_text().replace('C > 0', 'S.Equity > 0 and Symbol = $BTC'))
    assert not [n for n in import_rts(path)[1] if 'TestData' in n.message and n.level == 'error']


def test_absent_new_sections_preserve_existing_source_snapshot_shape():
    payload = parse_rts_text('Settings:\n    AccountSize: 100\n' + STRATEGY).source_model.to_dict()
    assert 'test_data' not in payload
    assert 'mode_fields' not in payload['execution_settings']


def test_testdata_group_cap_dependency_is_refused(tmp_path):
    path = write_script(tmp_path, 'TestData:\n    cash_limit: S.M2M\nCombined:\n    MaxInvested: cash_limit\n')
    assert any(n.level == 'error' and 'Combined.max_invested -> cash_limit' in n.message for n in import_rts(path)[1])


@pytest.mark.parametrize('mixed', [False, True])
def test_testsettings_output_keys_ignored_and_execution_keys_applied(tmp_path, mixed):
    body = 'TestSettings:\n    SaveTradesAs: trades.csv\n'
    if mixed:
        body += '    AccountSize: 200\n'
    path = write_script(tmp_path, body)
    report = audit_rts_file(path)
    finding = next(f for f in report.findings if f.construct == 'SaveTradesAs')
    assert finding.compatibility_class == 'translated'
    assert 'ignored' in finding.message
    if mixed:
        assert import_rts(path)[0]['initial_capital'] == 200
        load(path)
        assert any(f.construct == 'AccountSize' and f.compatibility_class == 'first-class' for f in report.findings)
    else:
        load(path)
        assert not [n for n in report.import_notes if n.level == 'error']


def test_testdata_template_dependency_is_named_after_inheritance(tmp_path):
    path = tmp_path / 'template.rts'
    path.write_text('TestData:\n    core_pnl: Combined(S.M2M)\n'
                    'Template: Base\n    EntrySetup: C > 0\n    Quantity: core_pnl\n'
                    'Strategy: S\n    Using: Base\n')
    with pytest.raises(ConfigError, match='S.Quantity -> core_pnl'):
        load(path)


@pytest.mark.parametrize('prefix', ['Settings:\n    AccountSize: 100\n',
                                    'TestSettings:\n    SaveTradesAs: trades.csv\n', STRATEGY])
def test_testscan_output_is_a_boundary_and_ignored(tmp_path, prefix):
    path = write_script(tmp_path, prefix + 'TestScan:\n    Filter: 1\n    Display: C\n')
    load(path)
    script = parse_rts_text(path.read_text())
    assert 'Filter' not in script.source_model.execution_settings.raw_fields
    assert not any('Filter' in fields for fields in script.source_model.execution_settings.mode_fields.values())
    assert not any('Filter' in strategy.fields for strategy in script.strategies)
    assert any(formula.section == 'TestScan' and formula.name == 'Display' for formula in script.source_model.output_formulas)
    assert RealTestSourceModel.from_dict(script.source_model.to_dict()) == script.source_model
    report = audit_rts_file(path)
    assert any(f.construct == 'TestScan' and 'ignored' in f.message for f in report.findings)
    assert not [n for n in report.import_notes if n.level == 'error']


def test_block_comments_cannot_change_settings_or_duplicate_policy(tmp_path):
    path = write_script(tmp_path, '''Settings:
    AccountSize: 100
    AllowSameName: False
/*
TestSettings:
    AccountSize: 300
    AllowSameName: True
TestScan:
    Filter: 1
*/
Library:
    LotSize: 1
    lotsize: 2
''')
    cfg, notes = import_rts(path)
    assert cfg['initial_capital'] == 100
    assert cfg['library']['LotSize'] == '1'
    assert any(n.level == 'error' and 'AllowSameName' in n.message for n in notes)
    assert not any('Duplicate singleton' in f.message for f in audit_rts_file(path).findings)


def test_comment_stripping_preserves_quotes_attributes_and_line_boundaries(tmp_path):
    text = '''Settings:
    AccountSize: 100 /* hidden */
    TestName: "https://host/*literal*/"
Library:
    label: '/* core_pnl */ // literal'
Strategy: S
    EntrySetup: C > 0
    EntryLimit: C {TIF: DAY} /* keep attribute */
    ExitRule: BarsHeld > 1 // real comment
'''
    script = parse_rts_text(text)
    assert script.source_model.execution_settings.raw_fields['TestName'] == '"https://host/*literal*/"'
    assert script.library['label'] == "'/* core_pnl */ // literal'"
    assert script.strategies[0].fields['EntryLimit'] == 'C {TIF: DAY}'
    path = write_script(tmp_path, text)
    assert not [n for n in import_rts(path)[1] if n.level == 'error']
    assert not any('literal' in f.construct for f in audit_rts_file(path).findings)


def test_notes_apostrophe_cannot_disable_later_comment_stripping(tmp_path):
    path = write_script(tmp_path, "Notes:\n    MONDAY's session\nSettings:\n    AccountSize: 100 // real comment\n")
    cfg, notes = import_rts(path)
    assert cfg['initial_capital'] == 100
    assert not [n for n in notes if n.level == 'error']


@pytest.mark.parametrize('prior', ['Settings:\n    AccountSize: 100\n',
    'Data:\n    datum: C\n', 'Library:\n    lot: 1\n', 'Parameters:\n    count: 2\n'])
@pytest.mark.parametrize('section', ['ScanSettings', 'OptimizeSettings', 'OrderSettings', 'TestSettings'])
def test_indented_known_headers_are_section_boundaries(tmp_path, prior, section):
    path = write_script(tmp_path, 'Settings:\n    AccountSize: 100\n' + prior + f'    {section}:\n        AccountSize: 300\n')
    script = parse_rts_text(path.read_text())
    assert 'AccountSize' not in script.data
    assert 'AccountSize' not in script.library
    assert 'AccountSize' not in script.parameters
    cfg, notes = import_rts(path)
    assert cfg['initial_capital'] == (300 if section == 'TestSettings' else 100)
    assert not [n for n in notes if n.level == 'error']
    assert not [f for f in audit_rts_file(path).findings if f.compatibility_class == 'unknown']


def test_indented_strategy_and_settings_probe_are_recognized(tmp_path):
    path = tmp_path / 'indented.rts'
    path.write_text('    Library:\n        lot: 1\n        LOT: 2\n'
        '    Settings:\n        AllowSameName: True\n'
        '    Strategy: S\n        EntrySetup: C > 0\n        Quantity: lot\n        ExitRule: BarsHeld > 1\n')
    cfg, notes = import_rts(path)
    assert cfg['library'] == {'lot': '2'}
    assert not [n for n in notes if n.level == 'error']
    load(path)


@pytest.mark.parametrize('formula', ['BarDate', 'PeriodSelected'])
def test_unreferenced_testdata_date_metadata_does_not_refuse_execution(tmp_path, formula):
    path = write_script(tmp_path, f'TestData:\n    ReportDate: {formula}\n')
    load(path)
    assert any('TestData ignored' in n.message for n in import_rts(path)[1])
    path.write_text(path.read_text().replace('C > 0', 'ReportDate > 0'))
    with pytest.raises(ConfigError, match='TestData trading dependency'):
        load(path)


@pytest.mark.parametrize('expression', ['10 /* core_pnl */', "'core_pnl' = 'core_pnl'", '"core_pnl" = "core_pnl"'])
def test_testdata_literals_and_comments_are_not_dependencies(tmp_path, expression):
    path = write_script(tmp_path, 'TestData:\n    core_pnl: S.M2M\n')
    path.write_text(path.read_text().replace('C > 0', expression))
    assert not [n for n in import_rts(path)[1] if n.level == 'error' and 'TestData' in n.message]
    assert any('TestData ignored' in n.message for n in import_rts(path)[1])


@pytest.mark.parametrize('library,quantity,chain', [
    ('size: core_pnl * Arg1', 'size(2)', 'size -> core_pnl'),
    ('size: wrapper(Arg1)\n    wrapper: core_pnl * Arg1', 'SIZE(2)', 'SIZE -> wrapper -> core_pnl'),
])
def test_testdata_dependencies_follow_authored_library_calls(tmp_path, library, quantity, chain):
    path = write_script(tmp_path, f'TestData:\n    core_pnl: S.M2M\nLibrary:\n    {library}\n')
    path.write_text(path.read_text().replace('ExitRule:', f'Quantity: {quantity}\n    ExitRule:'))
    with pytest.raises(ConfigError, match=re.escape('S.Quantity -> ' + chain)):
        load(path)
    assert any(chain in f.message and f.compatibility_class == 'unsupported' for f in audit_rts_file(path).findings)


@pytest.mark.parametrize('section', ['Library', 'Data', 'Parameters'])
@pytest.mark.parametrize('repeated_block', [False, True])
@pytest.mark.parametrize('allow', [False, True])
def test_allow_same_name_controls_user_defined_rows(tmp_path, section, repeated_block, allow):
    rows = f'{section}:\n    LotSize: 1\n' + (f'{section}:\n' if repeated_block else '') + '    lotsize: 2\n'
    path = write_script(tmp_path, rows + f'Settings:\n    AllowSameName: {allow}\n')
    script = parse_rts_text(path.read_text())
    fields = getattr(script, section.lower())
    accepted = allow or section == 'Parameters'
    assert fields == {'LotSize': '2' if accepted else '1'}
    if accepted:
        load(path)
        assert not [n for n in import_rts(path)[1] if n.level == 'error']
        assert not any('Duplicate singleton' in f.message for f in audit_rts_file(path).findings)
    else:
        with pytest.raises(ConfigError, match='AllowSameName'):
            load(path)
        assert any('Duplicate user-defined' in f.message and f.compatibility_class == 'unsupported' for f in audit_rts_file(path).findings)


def test_allow_same_name_general_setting_and_clocked_data(tmp_path):
    path = write_script(tmp_path, 'Settings:\n    AllowSameName: True\n'
        'Data:\n    BarSize: Daily\n    LotSize: 1\n    BarSize: Hourly\n    lotsize: 2\n'
        'TestSettings:\n    AllowSameName: True\nScanSettings:\n    AllowSameName: False\n')
    cfg, notes = import_rts(path)
    assert cfg['data_definitions']['LotSize']['expression'] == '2'
    assert cfg['data_definitions']['LotSize']['bar_size'] == '1h'
    assert not [n for n in notes if n.level == 'error']


@pytest.mark.parametrize('section', ['Data', 'Library'])
@pytest.mark.parametrize('general,test,accepted', [(False, True, False), (True, False, False),
    (True, True, True), (None, True, False)])
def test_allow_same_name_requires_parse_and_test_permission(tmp_path, section, general, test, accepted):
    settings = '' if general is None else f'Settings:\n    AllowSameName: {general}\n'
    path = write_script(tmp_path, settings + f'TestSettings:\n    AllowSameName: {test}\n'
        f'{section}:\n    NativeProbe: 100\n    nativeprobe: 200\n')
    script = parse_rts_text(path.read_text())
    assert getattr(script, section.lower()) == {'NativeProbe': '200' if accepted else '100'}
    if accepted:
        load(path)
    else:
        with pytest.raises(ConfigError, match='AllowSameName'):
            load(path)
        assert any(f.compatibility_class == 'unsupported' and 'Duplicate user-defined' in f.message
                   for f in audit_rts_file(path).findings)


@pytest.mark.parametrize('allow', [False, True])
@pytest.mark.parametrize('second', ['nativeparamdup', 'NativeParamDup'])
def test_native_parameters_duplicates_use_last_value_list(tmp_path, allow, second):
    path = write_script(tmp_path, f'Settings:\n    AllowSameName: {allow}\n'
        f'Parameters:\n    NativeParamDup: 1,2\nParameters:\n    {second}: 3,4\n')
    cfg, notes = import_rts(path)
    assert cfg['parameters']['NativeParamDup'] == 3
    assert not [n for n in notes if n.level == 'error']
    load(path)


def test_allow_same_name_does_not_permit_cross_namespace_shadowing(tmp_path):
    path = write_script(tmp_path, 'Settings:\n    AllowSameName: True\n'
        'Data:\n    LotSize: 1\nLibrary:\n    lotsize: 2\n')
    with pytest.raises(ConfigError, match='different section'):
        load(path)


@pytest.mark.parametrize('section', ['ScanSettings', 'OptimizeSettings', 'OrderSettings'])
@pytest.mark.parametrize('key,refused', [('AccountSize', False), ('NumBars', False),
    ('SaveTradesAs', False), ('AcountSize', True), ('Compounded', True), ('StatsRollover', True)])
def test_inactive_mode_settings_are_validated_and_reported_per_key(tmp_path, section, key, refused):
    path = write_script(tmp_path, f'{section}:\n    {key}: 300\n')
    _cfg, notes = import_rts(path)
    key_path = f'_portfolio.settings.{section}.{key}'
    matching = [n for n in notes if n.path == key_path]
    assert len(matching) == 1
    assert matching[0].level == ('error' if refused else 'info')
    report = audit_rts_file(path)
    findings = [f for f in report.findings if f.path == key_path and f.construct == key]
    assert len(findings) == 1
    assert findings[0].compatibility_class == ('unsupported' if refused else 'translated')
    if refused:
        with pytest.raises(ConfigError, match=key):
            load(path)
    else:
        load(path)
