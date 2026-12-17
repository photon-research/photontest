"""Source composition at the shared RTS reader boundary."""
import hashlib

import pytest

from photontest.rts_import import import_rts, parse_rts_file, parse_rts_text, referenced_identifiers
from photontest.rt_audit import audit_rts_file


STRATEGY = "Strategy: Demo\n    EntrySetup: signal > 0\n    Quantity: 1\n"


def test_conditional_source_and_notes_are_inert():
    script = parse_rts_text('''Notes:
This isn't a formula: anything
#define leak
  Include: missing.rts
Data:
#define enabled
#ifdef enabled
    signal: 1
#else
    signal: BadFunction(C)
#endif
#ifndef leak
Strategy: Demo
    EntrySetup: signal
#endif
''')
    assert script.data == {"signal": "1"}
    assert script.strategies[0].fields["EntrySetup"] == "signal"
    assert not script.source_notes
    # An indented Include is Notes prose; a column-zero one ends Notes (RealTest's shipped
    # simple_day_trade_basket_* examples rely on that; test_column_zero_include_ends_notes).


@pytest.mark.parametrize("text", ["#endif", "#else", "#ifdef x\n#else\n#else\n#endif", "#ifdef x"])
def test_malformed_conditions_refuse(text):
    with pytest.raises(ValueError, match="conditional"):
        parse_rts_text(text)


def test_include_once_and_namespace_forward_references(tmp_path):
    (tmp_path / 'child.rts').write_text('''Data:
    twice: factor * 2
    factor: 3
Library:
    witness: Item("twice")
''')
    root = tmp_path / 'root.rts'
    root.write_text('''Namespace: child
Include: child.rts
Include: ./child.rts
Namespace: none
''' + STRATEGY.replace('signal', 'child.witness'))
    script = parse_rts_file(root)
    assert script.data == {"child.twice": "child.factor * 2", "child.factor": "3"}
    assert script.library == {"child.witness": 'Item("child.twice")'}
    assert script.strategies[0].fields['EntrySetup'] == 'child.witness > 0'
    assert referenced_identifiers('child.factor + other.x') == {'child.factor', 'other.x'}


def test_cycle_include_and_inactive_missing_include(tmp_path):
    path = tmp_path / 'root.rts'
    path.write_text('Include: root.rts\n#ifdef scan\nInclude: absent.rts\n#endif\nData:\n    signal: 1\n' + STRATEGY)
    assert parse_rts_file(path).data == {'signal': '1'}
    with pytest.raises(FileNotFoundError):
        parse_rts_file(path, mode='scan')


def test_include_fragment_refuses(tmp_path):
    (tmp_path / 'fragment.rts').write_text('    signal: 1\n')
    path = tmp_path / 'root.rts'
    path.write_text('Data:\nInclude: fragment.rts\n' + STRATEGY)
    with pytest.raises(ValueError, match='whole section'):
        parse_rts_file(path)


def test_source_identity_is_shared_and_includes_mode(tmp_path):
    child = tmp_path / 'child.rts'
    child.write_text('Data:\n    signal: 1\n')
    path = tmp_path / 'root.rts'
    path.write_text('Include: child.rts\n' + STRATEGY)
    first = audit_rts_file(path)
    assert first.source_sha256 == parse_rts_file(path).source_sha256
    child.write_text('Data:\n    signal: 2\n')
    assert audit_rts_file(path).source_sha256 != first.source_sha256
    assert audit_rts_file(path, mode='scan').source_sha256 != audit_rts_file(path).source_sha256
    plain = tmp_path / 'plain.rts'
    plain.write_text('Data:\n    signal: 1\n' + STRATEGY)
    assert audit_rts_file(plain).source_sha256 == hashlib.sha256(plain.read_text().encode()).hexdigest()


@pytest.mark.parametrize('name', ['C', 'Month', 'MA', 'S.Equity', 'x' * 81])
def test_invalid_user_names_refuse_import_with_notes(name):
    script = parse_rts_text(f'Data:\n    {name}: 1\n')
    assert any(note.level == 'error' and 'name' in note.message.lower() for note in script.source_notes)


def test_dotted_and_80_character_names_preserved():
    name = 'x' * 80
    script = parse_rts_text(f'Data:\n    ns.x: 1\n    {name}: ns.x\nResults:\n    ns.result: ns.x\n')
    assert script.data == {'ns.x': '1', name: 'ns.x'}
    assert script.source_model.output_formulas[0].name == 'ns.result'
    assert not script.source_notes


def test_path_placeholders_resolve_for_include_and_data_source(tmp_path):
    folder = tmp_path / 'space here'
    folder.mkdir()
    (folder / 'root-data.rts').write_text('Data:\n    signal: 1\n')
    source = folder / 'root.rts'
    source.write_text('Include: ?scriptpath?\\?scriptname?-data.rts\n' + STRATEGY)
    assert parse_rts_file(source).data == {'signal': '1'}


def test_unsupported_path_context_refuses(tmp_path):
    source = tmp_path / 'root.rts'
    source.write_text('Include: ?scriptspath?/child.rts\n')
    with pytest.raises(ValueError, match='placeholder'):
        parse_rts_file(source)


def test_importer_folds_context_constants_and_keeps_source_metadata(tmp_path):
    source = tmp_path / 'context_case.rts'
    source.write_text('''Settings:
    StartDate: 2020-01-02
    EndDate: 2020-01-07
Library:
    date_span: Days(?StartDate, ?EndDate)
    identity: Length(?ScriptName)
Strategy: Demo
    EntrySetup: date_span = 5 and identity = 12 and ?RunMode = "Test"
    Quantity: 1
''')
    cfg, notes = import_rts(source)
    assert cfg['parameters']['__rts_startdate'] == 20200102
    assert cfg['parameters']['__rts_enddate'] == 20200107
    assert '?ScriptName' not in str(cfg['library'])
    assert '?RunMode' not in str(cfg['strategies'])
    assert not [note for note in notes if note.level == 'error']


def test_importer_callable_library_expands_before_constant_string_folding(tmp_path):
    source = tmp_path / 'calls.rts'
    source.write_text('''Library:
    Mean3: (Arg1 + Arg2 + Arg3) / 3
    TextSize: Length(Arg1)
Data:
    mean_value: Mean3(H,L,C)
Strategy: Demo
    EntrySetup: C > Mean3(H,L,C) and TextSize("abc") = 3
    Quantity: 1
''')
    cfg, notes = import_rts(source)
    assert 'Mean3' not in cfg['library']
    assert 'TextSize' not in cfg['library']
    assert 'arg1' not in str(cfg).lower()
    assert not [note for note in notes if note.level == 'error']


def test_notes_comments_do_not_change_source_lexing():
    script = parse_rts_text('''/*
Notes:
This is inside a real block comment.
*/
Notes:
This isn't parsed. Neither is an unterminated { or /* here.
#define leak
Data:
    signal: 1
''')
    assert script.data == {'signal': '1'}
    assert not script.source_notes


def test_invalid_item_spelling_gets_diagnostic():
    script = parse_rts_text('Data:\n    bad-name: 1\n')
    assert any(note.level == 'error' and 'user item name' in note.message for note in script.source_notes)


def test_notes_blank_line_and_repeated_sections():
    script = parse_rts_text('Notes:\n\nprose\nNotes:\nmore prose\nData:\n    signal: 1\n')
    assert script.data == {'signal': '1'}


def test_actual_mode_selects_settings_in_source_order():
    script = parse_rts_text('''Settings:
    StartDate: 2020-01-01
TestSettings:
    StartDate: 2020-01-02
ScanSettings:
    StartDate: 2020-01-03
''', mode='scan')
    assert script.source_model.execution_settings.start_date == '2020-01-03'


def test_file_bindings_override_unknown_path_placeholders(tmp_path):
    csv = tmp_path / 'bars.csv'
    csv.write_text('date,symbol,open,high,low,close,volume\n2020-01-01,AAA,1,1,1,1,10\n')
    source = tmp_path / 'root.rts'
    source.write_text('Settings:\n    DataFile: ?datapath?/native.rtd\n' + STRATEGY.replace('signal > 0', 'C > 0'))
    cfg, notes = import_rts(source, file_bindings={'?datapath?/native.rtd': csv})
    assert cfg['data_source'] == str(csv)
    assert not [note for note in notes if note.level == 'error']


def test_arg_names_outside_library_are_refused():
    script = parse_rts_text('Data:\n    signal: Arg1 + 1\n')
    assert any(note.level == 'error' and 'only valid in Library' in note.message for note in script.source_notes)


def test_conditional_fragment_include_refuses(tmp_path):
    (tmp_path / 'fragment.rts').write_text('#ifdef test\n    signal: 1\n#endif\n')
    source = tmp_path / 'root.rts'
    source.write_text('Include: fragment.rts\n')
    with pytest.raises(ValueError, match='whole sections'):
        parse_rts_file(source)


def test_included_audit_findings_retain_original_location(tmp_path):
    child = tmp_path / 'child.rts'
    child.write_text('Strategy: Demo\n    EntrySetup: DaysHeld > 0\n    Quantity: 1\n')
    root = tmp_path / 'root.rts'
    root.write_text('Include: child.rts\n')
    report = audit_rts_file(root)
    finding = next(item for item in report.findings if 'DaysHeld' in item.evidence)
    assert finding.source_span['source_path'] == str(child)
    assert finding.source_span['start_line'] == 2


def test_native_conditional_names_and_immutable_mode():
    script = parse_rts_text('''#define MixedName
#ifdef mixedname
Data:
    signal: 1
#endif
#undef MIXEDNAME
#ifdef mixedname
Data:
    signal: 2
#endif
#undef test
#ifdef test
Library:
    mode_seen: 1
#endif
''')
    assert script.data == {'signal': '1'}
    assert script.library == {'mode_seen': '1'}


def test_run_mode_source_literal_uses_native_lowercase(tmp_path):
    source = tmp_path / 'root.rts'
    source.write_text('Library:\n    identity: ?RunMode\n')
    assert parse_rts_file(source).library['identity'] == '"test"'


def test_namespaced_list_and_item_templates_keep_qualified_references():
    script = parse_rts_text('''Namespace: ns
Import:
    IncludeList: AAA {"tag"}
Data:
    factor1: 1
    factor2: 2
Library:
    indexed: Item("factor{#}", 2)
    in_tag: InList("tag")
    qualified_tag: InList("ns.tag")
''')
    assert script.library['ns.indexed'] == 'Item("ns.factor{#}", 2)'
    assert script.library['ns.in_tag'] == 'InList("ns.tag")'
    assert script.library['ns.qualified_tag'] == 'InList("ns.tag")'
    assert script.source_model.include_lists == {'ns.tag': ['AAA']}


@pytest.mark.parametrize('expression', ['Length(?StartDate)', 'Left(?EndDate, 2)', '?StartDate = "1/2/20"'])
def test_date_formatted_string_context_has_named_refusal(tmp_path, expression):
    source = tmp_path / 'dates.rts'
    source.write_text('Settings:\n    StartDate: 2020-01-02\n    EndDate: 2020-01-07\nLibrary:\n    date_text: ' + expression + '\n' + STRATEGY.replace('signal > 0', 'C > 0'))
    with pytest.raises(ValueError, match=r'\?StartDate/\?EndDate formatted-string context.*only numeric date contexts'):
        import_rts(source)


def test_unused_recursive_callable_library_is_refused(tmp_path):
    source = tmp_path / 'recursive.rts'
    source.write_text('Library:\n    recursive: recursive(Arg1)\n' + STRATEGY.replace('signal > 0', 'C > 0'))
    with pytest.raises(ValueError, match='Cyclic Library call'):
        import_rts(source)


def test_retained_output_item_cannot_reuse_data_name():
    script = parse_rts_text('Data:\n    feature: 1\nResults:\n    feature: 2\n')
    assert any(note.level == 'error' and 'different section type' in note.message for note in script.source_notes)


@pytest.mark.parametrize('section,name,expression', [
    ('Data', 'file', 'C'), ('Data', 'path', 'C'), ('Data', 'CSVFile', 'C'),
    ('Library', 'file', 'C'), ('Results', 'file', 'C'), ('Data', 'file', 'DataValueFile("score")'),
])
def test_include_keeps_path_like_formula_item_values(tmp_path, section, name, expression):
    child = tmp_path / 'child.rts'
    child.write_text(f'{section}:\n    {name}: {expression}\n')
    root = tmp_path / 'root.rts'
    root.write_text('Include: child.rts\n')
    direct = parse_rts_file(child)
    included = parse_rts_file(root)
    if section == 'Data':
        assert included.data == direct.data == {name: expression}
    elif section == 'Library':
        assert included.library == direct.library == {name: expression}
    else:
        assert included.source_model.output_formulas == direct.source_model.output_formulas
        assert included.source_model.output_formulas[0].formula == expression


def test_include_still_expands_owned_path_controls(tmp_path):
    folder = tmp_path / 'child'
    folder.mkdir()
    child = folder / 'child.rts'
    child.write_text('''Import:
    CSVFile: prices.csv
Settings:
    DataFile: bars.csv
    SaveStatsAs: ?outputpath?/stats.csv
Data:
    DataValueFile: values.csv
DataValueFile:
    Path: values2.csv
    DateColumn: date
    FieldColumn: field
    ValueColumn: value
EventList:
    File: events.csv
    DateColumn: date
''')
    root = tmp_path / 'root.rts'
    root.write_text('Include: child/child.rts\n')
    script = parse_rts_file(root)
    assert script.source_model.import_settings.csv_file == str(folder / 'prices.csv')
    assert script.source_model.execution_settings.data_file == str(folder / 'bars.csv')
    assert script.source_model.execution_settings.save_stats_as == str(folder / '?outputpath?/stats.csv')
    assert script.data['DataValueFile'] == str(folder / 'values.csv')
    assert script.source_model.data_value_files[0].path == str(folder / 'values2.csv')
    assert script.source_model.event_lists[0].path == str(folder / 'events.csv')


def test_include_section_owns_following_parent_items(tmp_path):
    child = tmp_path / 'child.rts'
    child.write_text('Data:\n    value: C\n')
    root = tmp_path / 'root.rts'
    root.write_text('Settings:\nInclude: child.rts\n    file: C\n')
    assert parse_rts_file(root).data == {'value': 'C', 'file': 'C'}


def test_nested_include_section_owns_following_path_control(tmp_path):
    folder = tmp_path / 'child'
    folder.mkdir()
    (folder / 'settings.rts').write_text('Settings:\n')
    (folder / 'empty.rts').write_text('')
    (folder / 'child.rts').write_text('Data:\nInclude: settings.rts\nInclude: empty.rts\n    DataFile: bars.csv\n')
    root = tmp_path / 'root.rts'
    root.write_text('Include: child/child.rts\n')
    assert parse_rts_file(root).source_model.execution_settings.data_file == str(folder / 'bars.csv')


def test_active_root_import_paths_keep_authored_metadata_and_resolved_input(tmp_path):
    csv = tmp_path / 'bars.csv'
    csv.write_text('Date,Symbol,Open,High,Low,Close,Volume\n2020-01-01,AAA,1,1,1,1,10\n')
    source = tmp_path / 'root.rts'
    csv_path = '?scriptpath?\\bars.csv'
    save_path = '?scriptpath?\\bars.rtd'
    source.write_text(f'''#ifdef scan
Import:
    CSVFile: ?datapath?/inactive.csv
#endif
Import:
    DataSource: CSV
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    CSVFile: {csv_path}
    SaveAs: {save_path}
''' + STRATEGY.replace('signal > 0', 'C > 0'))
    script = parse_rts_file(source)
    assert script.source_model.import_settings.csv_file == str(csv)
    cfg, _ = import_rts(source)
    assert cfg['data_source'] == str(csv)
    metadata = cfg['realtest_source']
    assert metadata['import_settings']['csv_file'] == csv_path
    assert metadata['import_settings']['save_as'] == save_path
    assert metadata['import_sources'][0]['CSVFile'] == csv_path
    assert metadata['import_sources'][0]['SaveAs'] == save_path
    assert 'inactive.csv' not in str(metadata)


def test_authored_import_paths_follow_repeated_controls_and_source_boundaries(tmp_path):
    source = tmp_path / 'root.rts'
    source.write_text('''Import:
    DataSource: CSV
    CSVFile: ?scriptpath?\\old.csv
    CSVFile: ?scriptpath?\\first.csv
    SaveAs: ?scriptpath?\\first.rtd
    DataSource: CSV
    CSVFile: ?scriptpath?/second.csv
    SaveAs: ?scriptpath?/second.rtd
Import:
    DataSource: CSV
    CSVFile: ?scriptpath?\\third.csv
    SaveAs: ?scriptpath?\\third.rtd
''' + STRATEGY.replace('signal > 0', 'C > 0'))
    cfg, _ = import_rts(source)
    metadata = cfg['realtest_source']
    assert metadata['import_settings']['csv_file'] == '?scriptpath?\\third.csv'
    assert metadata['import_settings']['save_as'] == '?scriptpath?\\third.rtd'
    assert [(item['CSVFile'], item['SaveAs']) for item in metadata['import_sources']] == [
        ('?scriptpath?\\first.csv', '?scriptpath?\\first.rtd'),
        ('?scriptpath?/second.csv', '?scriptpath?/second.rtd'),
        ('?scriptpath?\\third.csv', '?scriptpath?\\third.rtd'),
    ]


@pytest.mark.parametrize('save_as', ['plain.rtd', '?scriptpath?\\native.rtd'])
@pytest.mark.parametrize('expanded_binding', [False, True], ids=['authored-key', 'expanded-key'])
def test_bound_import_path_keeps_scalar_provenance_and_recipe_target(tmp_path, save_as, expanded_binding):
    csv = tmp_path / 'bars.csv'
    csv.write_text('Date,Symbol,Open,High,Low,Close,Volume\n2020-01-01,AAA,1,1,1,1,10\n')
    source = tmp_path / 'root.rts'
    csv_path = '?scriptpath?/native.csv' if expanded_binding else '?datapath?/native.csv'
    binding_key = str(tmp_path / 'native.csv') if expanded_binding else csv_path
    source.write_text(f'''Import:
    DataSource: CSV
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    CSVFile: {csv_path}
    SaveAs: {save_as}
''' + STRATEGY.replace('signal > 0', 'C > 0'))
    cfg, _ = import_rts(source, file_bindings={binding_key: csv})
    assert cfg['data_source'] == str(csv)
    metadata = cfg['realtest_source']
    assert metadata['import_settings']['csv_file'] == csv_path
    assert metadata['import_sources'][0]['CSVFile'] == str(csv)
    assert metadata['import_settings']['save_as'] == save_as
    assert metadata['import_sources'][0]['SaveAs'] == save_as


@pytest.mark.parametrize('selector', ['"SPY"', "'$IDX'"])
def test_quoted_extern_selector_keeps_symbol_broadcast_note(selector):
    from photontest.rts_import import _detect_pattern_notes
    notes = _detect_pattern_notes(f'Extern({selector}, C)', strategy='Demo', field='entry_setup')
    assert any(note.level == 'info' and 'public library symbol-broadcast' in note.message for note in notes)


def test_group_extern_detector_keeps_distinct_note():
    from photontest.rts_import import _detect_pattern_notes
    notes = _detect_pattern_notes('Extern(@group, C)', strategy='Demo', field='entry_setup')
    assert any('cross-strategy gating' in note.message for note in notes)
    assert not any('symbol-broadcast' in note.message for note in notes)


@pytest.mark.parametrize('expression', [
    'Combined((PositionSum(side < 0, symbol) + OrderSum(side < 0, symbol)))',
    'Combined( ( ( PositionSum(side < 0, symbol) + OrderSum(side < 0, symbol))))',
])
def test_grouped_order_sum_keeps_creation_time_warning(expression):
    from photontest.rts_import import _detect_pattern_notes
    notes = _detect_pattern_notes(expression, strategy='Demo', field='setup_skip')
    assert any(note.level == 'warning' and 'working orders counted from creation' in note.message for note in notes)
